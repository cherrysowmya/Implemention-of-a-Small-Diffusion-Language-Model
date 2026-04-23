"""
LLaDA Pre-training Trainer
===========================
Trains the masked diffusion model from scratch on raw text.

Training procedure (paper §2.2):
  1. For each batch: sample t ~ U[0,1], mask tokens, predict them
  2. Loss = cross-entropy at masked positions, weighted by 1/t
  3. 1% of sequences use random length ~ U[1, max_seq_len]
  4. Warmup-Stable-Decay learning rate schedule

Hardware targets:
  - Small (120M):  1× GPU, ~hours on toy data
  - 1B:            1-4× A100, ~days on real data
  - 8B:            4-8× A100 with FSDP, ~weeks
"""

import os
import math
import time
import json
import logging
from dataclasses import dataclass, asdict
from typing import Optional

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset, IterableDataset

from model.llada_model import LLaDAModel, LLaDAConfig, LLADA_CONFIGS
from model.diffusion_process import compute_masked_diffusion_loss

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────
# Training Config
# ─────────────────────────────────────────────────────────────

@dataclass
class PretrainConfig:
    # Model
    model_size: str = "small"         # "small" | "1b" | "8b"

    # Data
    data_path: str = "data/pretrain"
    max_seq_len: int = 2048
    random_length_prob: float = 0.01  # paper: 1% random-length sequences

    # Optimization
    lr: float = 4e-4
    lr_min: float = 1e-5
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    batch_size: int = 32              # global batch (paper uses 1280, scale accordingly)
    total_tokens: int = int(2.3e12)   # 2.3T tokens (paper); reduce for experiments

    # LR schedule: Warmup → Stable → Decay  (paper §2.2)
    warmup_steps: int = 2000
    decay_start_frac: float = 0.87   # start decay at 87% of training

    # Logging / checkpointing
    log_every: int = 100
    save_every: int = 5000
    output_dir: str = "checkpoints/pretrain"
    resume_from: Optional[str] = None

    # Hardware
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    compile_model: bool = False       # torch.compile for speedup (PyTorch 2.0+)
    dtype: str = "bfloat16"          # "float32" | "bfloat16" | "float16"


# ─────────────────────────────────────────────────────────────
# Toy Dataset (for testing without real data)
# ─────────────────────────────────────────────────────────────

class ToyTextDataset(Dataset):
    """
    Minimal synthetic dataset for testing the training loop.
    Replace with your real tokenized dataset for actual training.
    """
    def __init__(self, vocab_size: int = 32_000, seq_len: int = 512, n_samples: int = 1000):
        self.vocab_size = vocab_size
        self.seq_len    = seq_len
        self.n_samples  = n_samples

    def __len__(self):
        return self.n_samples

    def __getitem__(self, idx):
        # Random token ids in [1, vocab_size-1] (avoid pad=0)
        ids = torch.randint(1, self.vocab_size, (self.seq_len,))
        return {"input_ids": ids, "attention_mask": torch.ones(self.seq_len, dtype=torch.bool)}


def collate_fn(batch):
    """Pad a batch of variable-length sequences."""
    input_ids      = torch.stack([b["input_ids"]      for b in batch])
    attention_mask = torch.stack([b["attention_mask"] for b in batch])
    return {"input_ids": input_ids, "attention_mask": attention_mask}


# ─────────────────────────────────────────────────────────────
# Learning Rate Schedule: Warmup-Stable-Decay
# ─────────────────────────────────────────────────────────────

def get_lr(step: int, config: PretrainConfig, total_steps: int) -> float:
    """
    Warmup-Stable-Decay schedule (paper §2.2):
      0            → warmup_steps   : linear warmup  0 → lr
      warmup_steps → decay_start    : constant       lr
      decay_start  → total_steps    : linear decay   lr → lr_min
    """
    decay_start = int(config.decay_start_frac * total_steps)

    if step < config.warmup_steps:
        # Linear warmup
        return config.lr * step / max(1, config.warmup_steps)
    elif step < decay_start:
        # Stable phase
        return config.lr
    else:
        # Linear decay to lr_min
        progress = (step - decay_start) / max(1, total_steps - decay_start)
        return config.lr_min + (config.lr - config.lr_min) * (1.0 - progress)


# ─────────────────────────────────────────────────────────────
# Pre-training Loop
# ─────────────────────────────────────────────────────────────

class PretrainTrainer:
    def __init__(self, config: PretrainConfig):
        self.config = config
        self.device = torch.device(config.device)
        self.dtype  = getattr(torch, config.dtype)

        # Build model
        model_cfg = LLADA_CONFIGS[config.model_size]
        model_cfg.max_seq_len = config.max_seq_len
        self.model = LLaDAModel(model_cfg).to(self.device)

        if config.compile_model and hasattr(torch, "compile"):
            self.model = torch.compile(self.model)

        n_params = self.model.count_parameters()
        logger.info(f"Model parameters: {n_params/1e6:.1f}M")

        # Optimizer
        # Separate weight decay: apply to matrices, not biases/norms
        decay_params    = [p for n, p in self.model.named_parameters()
                           if p.requires_grad and p.dim() >= 2]
        no_decay_params = [p for n, p in self.model.named_parameters()
                           if p.requires_grad and p.dim() < 2]
        self.optimizer = AdamW(
            [
                {"params": decay_params,    "weight_decay": config.weight_decay},
                {"params": no_decay_params, "weight_decay": 0.0},
            ],
            lr=config.lr, betas=(config.beta1, config.beta2),
        )

        self.step       = 0
        self.tokens_seen = 0

        # Resume from checkpoint
        if config.resume_from:
            self._load_checkpoint(config.resume_from)

        os.makedirs(config.output_dir, exist_ok=True)

    def train(self, dataset: Dataset, total_steps: Optional[int] = None):
        """Main training loop."""
        loader = DataLoader(
            dataset,
            batch_size=self.config.batch_size,
            shuffle=True,
            collate_fn=collate_fn,
            num_workers=4,
            pin_memory=True,
        )

        # Estimate total steps if not provided
        if total_steps is None:
            tokens_per_step = self.config.batch_size * self.config.max_seq_len
            total_steps = max(1, self.config.total_tokens // tokens_per_step)

        self.model.train()
        t0 = time.time()

        for epoch in range(9999):          # run until total_steps reached
            for batch in loader:
                if self.step >= total_steps:
                    logger.info("Training complete.")
                    self._save_checkpoint("final")
                    return

                # Move to device
                input_ids      = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)

                # 1% random-length sequences (paper §2.2)
                if torch.rand(1).item() < self.config.random_length_prob:
                    rand_len   = torch.randint(1, self.config.max_seq_len + 1, (1,)).item()
                    input_ids  = input_ids[:, :rand_len]
                    attention_mask = attention_mask[:, :rand_len]

                # Update learning rate
                lr = get_lr(self.step, self.config, total_steps)
                for pg in self.optimizer.param_groups:
                    pg["lr"] = lr

                # Forward + loss
                with torch.autocast(device_type=self.device.type, dtype=self.dtype):
                    loss = compute_masked_diffusion_loss(
                        self.model, input_ids, attention_mask
                    )

                # Backward
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip)
                self.optimizer.step()

                self.step        += 1
                self.tokens_seen += input_ids.numel()

                # Logging
                if self.step % self.config.log_every == 0:
                    elapsed = time.time() - t0
                    tok_per_sec = self.tokens_seen / elapsed if elapsed > 0 else 0
                    logger.info(
                        f"step={self.step:6d}  loss={loss.item():.4f}  "
                        f"lr={lr:.2e}  tokens={self.tokens_seen/1e9:.2f}B  "
                        f"tok/s={tok_per_sec:.0f}"
                    )

                # Save checkpoint
                if self.step % self.config.save_every == 0:
                    self._save_checkpoint(f"step_{self.step}")

    def _save_checkpoint(self, name: str):
        path = os.path.join(self.config.output_dir, f"ckpt_{name}.pt")
        torch.save({
            "step":         self.step,
            "tokens_seen":  self.tokens_seen,
            "model_state":  self.model.state_dict(),
            "optimizer":    self.optimizer.state_dict(),
            "config":       asdict(self.config),
        }, path)
        logger.info(f"Checkpoint saved: {path}")

    def _load_checkpoint(self, path: str):
        ckpt = torch.load(path, map_location=self.device)
        self.model.load_state_dict(ckpt["model_state"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        self.step        = ckpt["step"]
        self.tokens_seen = ckpt["tokens_seen"]
        logger.info(f"Resumed from step {self.step} ({path})")


# ─────────────────────────────────────────────────────────────
# SFT Trainer
# ─────────────────────────────────────────────────────────────

class SFTDataset(Dataset):
    """
    Supervised Fine-Tuning dataset.
    Each sample is a (prompt, response) pair.
    """
    def __init__(self, pairs, tokenizer, max_seq_len: int = 2048):
        """
        pairs : list of {"prompt": str, "response": str}
        """
        self.data       = []
        self.tokenizer  = tokenizer
        self.max_seq_len = max_seq_len

        for item in pairs:
            p_ids = tokenizer.encode(item["prompt"])
            r_ids = tokenizer.encode(item["response"])
            self.data.append({
                "prompt_ids":   p_ids,
                "response_ids": r_ids,
            })

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        p_ids = torch.tensor(item["prompt_ids"],   dtype=torch.long)
        r_ids = torch.tensor(item["response_ids"], dtype=torch.long)

        # Truncate to max_seq_len
        total_len = len(p_ids) + len(r_ids)
        if total_len > self.max_seq_len:
            r_ids = r_ids[:self.max_seq_len - len(p_ids)]

        return {
            "prompt_ids":    p_ids,
            "response_ids":  r_ids,
            "prompt_length": len(p_ids),
        }


def sft_collate_fn(batch, pad_token_id: int = 0, mask_token_id: int = 32_000):
    """Pad and concatenate prompt+response for SFT batch."""
    max_p = max(b["prompt_length"] for b in batch)
    max_r = max(len(b["response_ids"]) for b in batch)
    B = len(batch)

    prompt_ids   = torch.full((B, max_p), pad_token_id, dtype=torch.long)
    response_ids = torch.full((B, max_r), pad_token_id, dtype=torch.long)
    prompt_lens  = torch.zeros(B, dtype=torch.long)

    for i, b in enumerate(batch):
        p_len = b["prompt_length"]
        r_len = len(b["response_ids"])
        prompt_ids[i, :p_len]   = b["prompt_ids"]
        response_ids[i, :r_len] = b["response_ids"]
        prompt_lens[i]          = p_len

    return {
        "prompt_ids":      prompt_ids,
        "response_ids":    response_ids,
        "prompt_lengths":  prompt_lens,
    }


class SFTTrainer:
    """
    Supervised Fine-Tuning for LLaDA.

    Key difference from pre-training:
      - Prompt tokens are NEVER masked
      - Only response tokens are masked and predicted
      - This trains the model to condition on the prompt (Eq. 5)
    """
    def __init__(self, model: LLaDAModel, config: dict):
        self.model  = model
        self.config = config
        self.device = next(model.parameters()).device

        self.optimizer = AdamW(
            model.parameters(),
            lr=config.get("lr", 2.5e-5),
            weight_decay=config.get("weight_decay", 0.1),
        )

    def train(self, dataset: SFTDataset, n_epochs: int = 3):
        loader = DataLoader(
            dataset,
            batch_size=self.config.get("batch_size", 8),
            shuffle=True,
            collate_fn=lambda b: sft_collate_fn(
                b, mask_token_id=self.model.config.mask_token_id
            ),
        )

        self.model.train()
        for epoch in range(n_epochs):
            epoch_loss = 0.0
            for step, batch in enumerate(loader):
                prompt_ids     = batch["prompt_ids"].to(self.device)
                response_ids   = batch["response_ids"].to(self.device)
                prompt_lengths = batch["prompt_lengths"].to(self.device)

                # Concatenate for input (response will be masked inside the loss fn)
                input_ids = torch.cat([prompt_ids, response_ids], dim=1)

                loss = compute_masked_diffusion_loss(
                    self.model,
                    input_ids,
                    attention_mask=None,
                    is_sft=True,
                    prompt_lengths=prompt_lengths,
                )

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.optimizer.step()

                epoch_loss += loss.item()

                if step % 100 == 0:
                    logger.info(
                        f"SFT epoch={epoch+1} step={step} loss={loss.item():.4f}"
                    )

            logger.info(f"SFT epoch {epoch+1} avg loss: {epoch_loss/len(loader):.4f}")
