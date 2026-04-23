"""
VRPO Alignment Trainer
=======================
Full training loop for aligning LLaDA with human preferences
using Variance-Reduced Preference Optimization (VRPO).

Usage:
    trainer = VRPOTrainer(policy_model, ref_model, config)
    trainer.train(preference_dataset)

The reference model (π_ref) is kept frozen throughout —
it's a copy of the SFT model that acts as a KL anchor,
preventing the policy from drifting too far from the original.
"""

import os
import copy
import time
import logging
from dataclasses import dataclass, field
from typing import Optional, List, Dict

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset

from model.llada_model import LLaDAModel
from training.vrpo import vrpo_loss, naive_dpo_loss, estimate_score_variance

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────

@dataclass
class VRPOConfig:
    # VRPO hyperparameters
    beta: float = 0.2               # KL coefficient
    n_t: int = 8                    # Monte Carlo timestep samples
    # n_yt is always 1 (optimal allocation, Proposition 1)
    sft_loss_weight: float = 0.05   # SFT regularization weight

    # Optimization
    lr: float = 5e-7                # Very small LR for alignment (paper: 5×10⁻⁷)
    weight_decay: float = 0.01
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0

    # Training
    batch_size: int = 8             # Global batch size (paper: 64 with packing)
    n_epochs: int = 1               # Paper trains for 1 epoch
    warmup_steps: int = 15          # Paper: 15 warmup steps
    max_seq_len: int = 4096

    # Monitoring
    log_every: int = 10
    eval_every: int = 100
    save_every: int = 500
    output_dir: str = "checkpoints/vrpo"

    # Hardware
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    dtype: str = "bfloat16"


# ─────────────────────────────────────────────────────────────
# Preference Dataset
# ─────────────────────────────────────────────────────────────

class PreferenceDataset(Dataset):
    """
    Dataset of (prompt, chosen_response, rejected_response) triples.

    In the paper, 350K pairs were used covering:
      ~35% creative writing, 18% knowledge QA, 16% NLP, 14% math,
       7% recommendations, 5% code, 3% reasoning, small safety portion.

    For your own data, create a list of dicts:
        [
          {
            "prompt":   "Write a poem about autumn.",
            "chosen":   "Golden leaves drift slowly...",
            "rejected": "Autumn is a season...",
          },
          ...
        ]
    """
    def __init__(self, data: List[Dict], tokenizer, max_seq_len: int = 4096):
        self.tokenizer   = tokenizer
        self.max_seq_len = max_seq_len
        self.data        = self._process(data)

    def _process(self, raw):
        processed = []
        for item in raw:
            try:
                p_ids = self.tokenizer.encode(item["prompt"])
                w_ids = self.tokenizer.encode(item["chosen"])
                l_ids = self.tokenizer.encode(item["rejected"])

                # Truncate so prompt + response fits in max_seq_len
                max_r = self.max_seq_len - len(p_ids)
                if max_r < 10:
                    continue   # prompt too long, skip

                processed.append({
                    "prompt_ids":   p_ids,
                    "chosen_ids":   w_ids[:max_r],
                    "rejected_ids": l_ids[:max_r],
                })
            except Exception:
                continue
        return processed

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        return {k: torch.tensor(v, dtype=torch.long) for k, v in item.items()}


def preference_collate_fn(batch, pad_id: int = 0):
    """Pad a batch of preference triples."""
    def pad_seq(seqs, pad_id):
        max_len = max(s.shape[0] for s in seqs)
        out  = torch.full((len(seqs), max_len), pad_id, dtype=torch.long)
        mask = torch.zeros(len(seqs), max_len, dtype=torch.bool)
        for i, s in enumerate(seqs):
            out[i, :s.shape[0]]  = s
            mask[i, :s.shape[0]] = True
        return out, mask

    prompt_ids,   _           = pad_seq([b["prompt_ids"]   for b in batch], pad_id)
    chosen_ids,   chosen_mask = pad_seq([b["chosen_ids"]   for b in batch], pad_id)
    rejected_ids, rej_mask    = pad_seq([b["rejected_ids"] for b in batch], pad_id)

    return {
        "prompt_ids":        prompt_ids,
        "chosen_ids":        chosen_ids,
        "rejected_ids":      rejected_ids,
        "chosen_mask":       chosen_mask,   # True = real token (not padding)
        "rejected_mask":     rej_mask,
    }


# ─────────────────────────────────────────────────────────────
# Toy Preference Dataset (for testing without real data)
# ─────────────────────────────────────────────────────────────

class ToyPreferenceDataset(Dataset):
    """
    Synthetic preference data for unit-testing the training loop.
    Replace with real preference data for actual training.
    """
    def __init__(self, vocab_size=32_000, n_samples=200,
                 prompt_len=32, response_len=64):
        self.vocab_size   = vocab_size
        self.n_samples    = n_samples
        self.prompt_len   = prompt_len
        self.response_len = response_len

    def __len__(self):
        return self.n_samples

    def __getitem__(self, idx):
        return {
            "prompt_ids":   torch.randint(1, self.vocab_size, (self.prompt_len,)),
            "chosen_ids":   torch.randint(1, self.vocab_size, (self.response_len,)),
            "rejected_ids": torch.randint(1, self.vocab_size, (self.response_len,)),
        }


# ─────────────────────────────────────────────────────────────
# VRPO Trainer
# ─────────────────────────────────────────────────────────────

class VRPOTrainer:
    """
    Full VRPO training loop.

    Key design decisions matching the paper:
      1. Reference model is frozen (copy of SFT model)
      2. Uses antithetic sampling (shared MC samples for policy and ref)
      3. Optimal allocation: n_t=n, n_yt=1
      4. Small SFT regularization term (weight=0.05)
      5. Cosine decay LR with short warmup
    """
    def __init__(
        self,
        policy_model: LLaDAModel,
        config: VRPOConfig,
        ref_model: Optional[LLaDAModel] = None,
    ):
        self.config = config
        self.device = torch.device(config.device)
        self.dtype  = getattr(torch, config.dtype)

        self.policy = policy_model.to(self.device)

        # Reference model = frozen copy of SFT model
        if ref_model is not None:
            self.ref = ref_model.to(self.device)
        else:
            # Deep copy and freeze all parameters
            self.ref = copy.deepcopy(policy_model).to(self.device)

        for p in self.ref.parameters():
            p.requires_grad = False
        self.ref.eval()

        # Optimizer (paper: AdamW, weight_decay=0.01, lr=5e-7)
        self.optimizer = AdamW(
            self.policy.parameters(),
            lr=config.lr,
            weight_decay=config.weight_decay,
            betas=(config.beta1, config.beta2),
        )

        self.step = 0
        os.makedirs(config.output_dir, exist_ok=True)

        n_params = self.policy.count_parameters()
        logger.info(f"Policy parameters: {n_params/1e6:.1f}M")
        logger.info(f"VRPO config: n_t={config.n_t}, beta={config.beta}, "
                    f"sft_weight={config.sft_loss_weight}")

    def _get_lr(self, total_steps: int) -> float:
        """Cosine decay with linear warmup."""
        step = self.step
        if step < self.config.warmup_steps:
            return self.config.lr * step / max(1, self.config.warmup_steps)
        progress = (step - self.config.warmup_steps) / max(
            1, total_steps - self.config.warmup_steps
        )
        # Cosine decay
        return self.config.lr * 0.5 * (1.0 + torch.cos(torch.tensor(progress * 3.14159)).item())

    def train(self, dataset: Dataset):
        """Main VRPO training loop."""
        loader = DataLoader(
            dataset,
            batch_size=self.config.batch_size,
            shuffle=True,
            collate_fn=lambda b: preference_collate_fn(
                b, pad_id=self.policy.config.pad_token_id
            ),
            num_workers=2,
            pin_memory=True,
        )

        total_steps = len(loader) * self.config.n_epochs
        logger.info(f"VRPO training: {total_steps} steps ({self.config.n_epochs} epoch(s))")

        self.policy.train()
        t0 = time.time()
        running_metrics: Dict[str, float] = {}

        for epoch in range(self.config.n_epochs):
            for batch in loader:
                # Move to device
                prompt_ids    = batch["prompt_ids"].to(self.device)
                chosen_ids    = batch["chosen_ids"].to(self.device)
                rejected_ids  = batch["rejected_ids"].to(self.device)
                chosen_mask   = batch.get("chosen_mask")
                rejected_mask = batch.get("rejected_mask")

                if chosen_mask is not None:
                    chosen_mask   = chosen_mask.to(self.device)
                    rejected_mask = rejected_mask.to(self.device)

                # Build attention masks including prompt
                B = prompt_ids.shape[0]
                L_p = prompt_ids.shape[1]

                def build_full_mask(resp_mask):
                    if resp_mask is None:
                        return None
                    prompt_part = torch.ones(B, L_p, dtype=torch.bool, device=self.device)
                    return torch.cat([prompt_part, resp_mask], dim=1)

                # Update LR
                lr = self._get_lr(total_steps)
                for pg in self.optimizer.param_groups:
                    pg["lr"] = lr

                # VRPO forward
                with torch.autocast(device_type=self.device.type, dtype=self.dtype):
                    loss, metrics = vrpo_loss(
                        policy_model=self.policy,
                        ref_model=self.ref,
                        prompt_ids=prompt_ids,
                        chosen_ids=chosen_ids,
                        rejected_ids=rejected_ids,
                        beta=self.config.beta,
                        n_t=self.config.n_t,
                        sft_loss_weight=self.config.sft_loss_weight,
                        attention_mask_chosen=build_full_mask(chosen_mask),
                        attention_mask_rejected=build_full_mask(rejected_mask),
                    )

                # Backward
                self.optimizer.zero_grad()
                loss.backward()
                grad_norm = nn.utils.clip_grad_norm_(
                    self.policy.parameters(), self.config.grad_clip
                )
                self.optimizer.step()
                self.step += 1

                # Accumulate metrics
                for k, v in metrics.items():
                    running_metrics[k] = running_metrics.get(k, 0.0) + v

                # Logging
                if self.step % self.config.log_every == 0:
                    elapsed = time.time() - t0
                    avg = {k: v / self.config.log_every
                           for k, v in running_metrics.items()}
                    logger.info(
                        f"step={self.step:5d}  "
                        f"loss={avg['loss/total']:.4f}  "
                        f"margin={avg['reward/margin']:+.3f}  "
                        f"score_std={avg['score/std']:.3f}  "
                        f"lr={lr:.2e}  "
                        f"grad={grad_norm:.3f}  "
                        f"t={elapsed:.0f}s"
                    )
                    running_metrics = {}

                # Save checkpoint
                if self.step % self.config.save_every == 0:
                    self._save_checkpoint(f"step_{self.step}")

        # Final save
        self._save_checkpoint("final")
        logger.info("VRPO training complete.")

    def _save_checkpoint(self, name: str):
        path = os.path.join(self.config.output_dir, f"vrpo_{name}.pt")
        torch.save({
            "step":       self.step,
            "model":      self.policy.state_dict(),
            "optimizer":  self.optimizer.state_dict(),
        }, path)
        logger.info(f"Saved: {path}")

    def evaluate_variance(self, batch: Dict[str, torch.Tensor]) -> float:
        """
        Measure current score estimator variance (for ablation / monitoring).
        Lower is better. Table 2 shows VRPO achieves Var≈1.0 vs naive Var=44.0.
        """
        self.policy.eval()
        with torch.no_grad():
            var = estimate_score_variance(
                self.policy, self.ref,
                batch["prompt_ids"].to(self.device),
                batch["chosen_ids"].to(self.device),
                batch["rejected_ids"].to(self.device),
                beta=self.config.beta,
                n_t=self.config.n_t,
            )
        self.policy.train()
        return var
