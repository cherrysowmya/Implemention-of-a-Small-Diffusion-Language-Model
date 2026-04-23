"""
run_llada.py  –  End-to-end LLaDA + LLaDA 1.5 Pipeline
=========================================================

Usage examples
--------------

# 1. Quick smoke-test with toy data (no GPU needed, ~1 min)
python run_llada.py --stage all --model_size small --toy

# 2. Pre-train small model on your own text files
python run_llada.py --stage pretrain --model_size small \
    --data_path data/pretrain --total_tokens 1e9

# 3. SFT only (starting from a pretrained checkpoint)
python run_llada.py --stage sft \
    --pretrain_ckpt checkpoints/pretrain/ckpt_final.pt \
    --sft_data data/sft_pairs.jsonl

# 4. VRPO alignment (starting from SFT checkpoint)
python run_llada.py --stage vrpo \
    --sft_ckpt checkpoints/sft/sft_final.pt \
    --pref_data data/preference_pairs.jsonl

# 5. Generate text
python run_llada.py --stage generate \
    --sft_ckpt checkpoints/sft/sft_final.pt \
    --prompt "Explain the water cycle."
"""

import argparse
import json
import logging
import os
import sys

import torch

# ── local imports ──────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(__file__))

from model.llada_model  import LLaDAModel, LLADA_CONFIGS
from model.diffusion_process import generate
from training.pretrain  import PretrainTrainer, PretrainConfig, ToyTextDataset
from training.pretrain  import SFTTrainer, SFTDataset
from training.vrpo_trainer import VRPOTrainer, VRPOConfig
from training.vrpo_trainer import ToyPreferenceDataset, PreferenceDataset

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────

def load_model(ckpt_path: str, model_size: str = "small") -> LLaDAModel:
    """Load a LLaDA model from a checkpoint file."""
    cfg   = LLADA_CONFIGS[model_size]
    model = LLaDAModel(cfg)
    ckpt  = torch.load(ckpt_path, map_location="cpu")

    # Handle checkpoints that store state_dict under different keys
    state = ckpt.get("model_state") or ckpt.get("model") or ckpt
    model.load_state_dict(state)
    logger.info(f"Loaded model from {ckpt_path}  "
                f"({model.count_parameters()/1e6:.1f}M params)")
    return model


def load_jsonl(path: str):
    """Load a .jsonl file into a list of dicts."""
    items = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


class DummyTokenizer:
    """
    Minimal tokenizer for smoke-tests (character-level).
    Replace with a real tokenizer (e.g. HuggingFace AutoTokenizer)
    for actual training.
    """
    def __init__(self, vocab_size: int = 32_000):
        self.vocab_size = vocab_size

    def encode(self, text: str):
        # Map each character to a token id (mod vocab_size to stay in bounds)
        return [(ord(c) % (self.vocab_size - 2)) + 1 for c in text]

    def decode(self, ids):
        return "".join(chr((i - 1) % 94 + 33) for i in ids)   # printable ASCII


# ─────────────────────────────────────────────────────────────
# Stage 1: Pre-training
# ─────────────────────────────────────────────────────────────

def run_pretrain(args):
    logger.info("=" * 60)
    logger.info("STAGE 1: PRE-TRAINING")
    logger.info("=" * 60)

    config = PretrainConfig(
        model_size   = args.model_size,
        total_tokens = int(float(args.total_tokens)),
        output_dir   = os.path.join(args.output_dir, "pretrain"),
        resume_from  = args.pretrain_ckpt,
    )

    if args.toy:
        logger.info("Using TOY dataset (synthetic random tokens)")
        cfg     = LLADA_CONFIGS[args.model_size]
        dataset = ToyTextDataset(
            vocab_size = cfg.vocab_size,
            seq_len    = min(512, config.max_seq_len),
            n_samples  = 500,
        )
    else:
        raise NotImplementedError(
            "Implement your own Dataset class for real data.\n"
            "Tip: Use HuggingFace `datasets` library to load "
            "The Pile, RedPajama, or any other pre-training corpus.\n"
            "Pass --toy to run a quick smoke-test first."
        )

    trainer = PretrainTrainer(config)
    trainer.train(dataset, total_steps=args.max_steps)

    return os.path.join(config.output_dir, "ckpt_final.pt")


# ─────────────────────────────────────────────────────────────
# Stage 2: Supervised Fine-Tuning
# ─────────────────────────────────────────────────────────────

def run_sft(args, pretrain_ckpt: str = None):
    logger.info("=" * 60)
    logger.info("STAGE 2: SUPERVISED FINE-TUNING")
    logger.info("=" * 60)

    ckpt_path  = pretrain_ckpt or args.pretrain_ckpt
    model_size = args.model_size

    if ckpt_path:
        model = load_model(ckpt_path, model_size)
    else:
        logger.warning("No pre-trained checkpoint provided — initialising from scratch.")
        cfg   = LLADA_CONFIGS[model_size]
        model = LLaDAModel(cfg)

    tokenizer = DummyTokenizer(model.config.vocab_size)

    if args.toy:
        # Toy SFT data: simple Q&A pairs
        pairs = [
            {"prompt": "Q: What is 2+2?",   "response": "A: 4"},
            {"prompt": "Q: What is the capital of France?", "response": "A: Paris"},
            {"prompt": "Q: Who wrote Hamlet?", "response": "A: Shakespeare"},
        ] * 50
    elif args.sft_data:
        pairs = load_jsonl(args.sft_data)
        # Expected format: {"prompt": "...", "response": "..."}
    else:
        raise ValueError("Provide --sft_data or --toy")

    dataset = SFTDataset(pairs, tokenizer, max_seq_len=1024)
    sft_config = {
        "lr": 2.5e-5,
        "weight_decay": 0.1,
        "batch_size": args.batch_size,
    }

    trainer = SFTTrainer(model, sft_config)
    trainer.train(dataset, n_epochs=3)

    sft_out = os.path.join(args.output_dir, "sft", "sft_final.pt")
    os.makedirs(os.path.dirname(sft_out), exist_ok=True)
    torch.save({"model": model.state_dict()}, sft_out)
    logger.info(f"SFT model saved: {sft_out}")

    return sft_out, model


# ─────────────────────────────────────────────────────────────
# Stage 3: VRPO Alignment
# ─────────────────────────────────────────────────────────────

def run_vrpo(args, sft_ckpt: str = None, sft_model: LLaDAModel = None):
    logger.info("=" * 60)
    logger.info("STAGE 3: VRPO ALIGNMENT (LLaDA 1.5)")
    logger.info("=" * 60)

    ckpt_path = sft_ckpt or args.sft_ckpt

    if sft_model is None:
        sft_model = load_model(ckpt_path, args.model_size)

    tokenizer = DummyTokenizer(sft_model.config.vocab_size)

    if args.toy:
        logger.info("Using TOY preference dataset")
        dataset = ToyPreferenceDataset(
            vocab_size   = sft_model.config.vocab_size,
            n_samples    = 100,
            prompt_len   = 16,
            response_len = 32,
        )
    elif args.pref_data:
        raw = load_jsonl(args.pref_data)
        # Expected format: {"prompt": "...", "chosen": "...", "rejected": "..."}
        dataset = PreferenceDataset(raw, tokenizer, max_seq_len=1024)
    else:
        raise ValueError("Provide --pref_data or --toy")

    config = VRPOConfig(
        beta             = 0.2,
        n_t              = args.n_t,
        sft_loss_weight  = 0.05,
        lr               = 5e-7,
        batch_size       = args.batch_size,
        n_epochs         = 1,
        output_dir       = os.path.join(args.output_dir, "vrpo"),
    )

    trainer = VRPOTrainer(
        policy_model = sft_model,
        config       = config,
        ref_model    = None,   # auto-creates frozen copy of sft_model
    )
    trainer.train(dataset)

    logger.info("VRPO alignment complete → LLaDA 1.5")


# ─────────────────────────────────────────────────────────────
# Stage 4: Generation
# ─────────────────────────────────────────────────────────────

def run_generate(args):
    logger.info("=" * 60)
    logger.info("GENERATION")
    logger.info("=" * 60)

    ckpt_path = args.sft_ckpt or args.pretrain_ckpt
    if not ckpt_path:
        raise ValueError("Provide --sft_ckpt or --pretrain_ckpt for generation")

    model = load_model(ckpt_path, args.model_size)
    model.eval()

    tokenizer = DummyTokenizer(model.config.vocab_size)

    prompt    = args.prompt or "The meaning of life is"
    prompt_ids = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long)

    logger.info(f"Prompt: {prompt}")
    logger.info(f"Generating {args.gen_length} tokens with {args.n_steps} steps "
                f"using '{args.strategy}' strategy...")

    with torch.no_grad():
        output_ids = generate(
            model       = model,
            prompt_ids  = prompt_ids,
            gen_length  = args.gen_length,
            n_steps     = args.n_steps,
            strategy    = args.strategy,
        )

    response = tokenizer.decode(output_ids[0].tolist())
    logger.info(f"Response: {response}")
    return response


# ─────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="LLaDA + LLaDA 1.5 Training Pipeline")

    # Pipeline
    p.add_argument("--stage", choices=["pretrain", "sft", "vrpo", "generate", "all"],
                   default="all", help="Which stage to run")

    # Model
    p.add_argument("--model_size", choices=["small", "1b", "8b"], default="small",
                   help="Model size (small≈120M, 1b≈1.5B, 8b≈8B)")

    # Data
    p.add_argument("--toy",        action="store_true", help="Use synthetic toy data")
    p.add_argument("--data_path",  default="data/pretrain", help="Path to pretrain data")
    p.add_argument("--sft_data",   default=None, help="Path to SFT .jsonl file")
    p.add_argument("--pref_data",  default=None, help="Path to preference .jsonl file")

    # Checkpoints
    p.add_argument("--pretrain_ckpt", default=None, help="Path to pretrain checkpoint")
    p.add_argument("--sft_ckpt",      default=None, help="Path to SFT checkpoint")
    p.add_argument("--output_dir",    default="checkpoints", help="Output directory")

    # Training
    p.add_argument("--total_tokens", default="1e8",   help="Total training tokens for pretrain")
    p.add_argument("--max_steps",    type=int, default=500, help="Max training steps")
    p.add_argument("--batch_size",   type=int, default=4)
    p.add_argument("--n_t",          type=int, default=8, help="VRPO Monte Carlo samples")

    # Generation
    p.add_argument("--prompt",     default=None, help="Text prompt for generation")
    p.add_argument("--gen_length", type=int, default=128, help="Tokens to generate")
    p.add_argument("--n_steps",    type=int, default=64,  help="Diffusion sampling steps")
    p.add_argument("--strategy",   choices=["low_confidence", "random"],
                   default="low_confidence")

    return p.parse_args()


def main():
    args = parse_args()

    pretrain_ckpt = args.pretrain_ckpt
    sft_ckpt      = args.sft_ckpt
    sft_model     = None

    if args.stage in ("pretrain", "all"):
        pretrain_ckpt = run_pretrain(args)

    if args.stage in ("sft", "all"):
        sft_ckpt, sft_model = run_sft(args, pretrain_ckpt)

    if args.stage in ("vrpo", "all"):
        run_vrpo(args, sft_ckpt, sft_model)

    if args.stage == "generate":
        run_generate(args)


if __name__ == "__main__":
    main()
