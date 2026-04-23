# Implementation of the small version of LLaDA + LLaDA 1.5

A clean, well-commented implementation of:
- **LLaDA** (NeurIPS 2025): Large Language Diffusion with mAsking
- **LLaDA 1.5**: Variance-Reduced Preference Optimization (VRPO)

---

## Project Structure

```
llada_impl/
├── model/
│   ├── llada_model.py        # Bidirectional transformer (mask predictor)
│   └── diffusion_process.py  # Forward masking, ELBO, reverse generation
├── training/
│   ├── pretrain.py           # Pre-training + SFT trainers
│   ├── vrpo.py               # VRPO loss (antithetic, optimal allocation)
│   └── vrpo_trainer.py       # Full VRPO training loop
├── run_llada.py              # End-to-end pipeline entry point
└── requirements.txt
```

---

## Quick Start

```bash
pip install -r requirements.txt

# Smoke test (no GPU needed, ~1 min, toy data)
python run_llada.py --stage all --model_size small --toy --max_steps 20
```

---

## Full Pipeline

### Stage 1: Pre-training

```bash
python run_llada.py --stage pretrain \
    --model_size small \          # or 1b, 8b
    --data_path data/pretrain \   # folder of .txt / tokenized .pt files
    --total_tokens 1e9 \          # 1B tokens for small; 2.3T for paper
    --output_dir checkpoints
```

**Your data format**: implement a PyTorch Dataset that returns
`{"input_ids": LongTensor(L), "attention_mask": BoolTensor(L)}`.
Use HuggingFace `datasets` to load The Pile, RedPajama, etc.

### Stage 2: SFT

```bash
# sft_pairs.jsonl: one JSON per line: {"prompt": "...", "response": "..."}
python run_llada.py --stage sft \
    --pretrain_ckpt checkpoints/pretrain/ckpt_final.pt \
    --sft_data data/sft_pairs.jsonl \
    --model_size small
```

### Stage 3: VRPO (LLaDA 1.5)

```bash
# pref_pairs.jsonl: {"prompt": "...", "chosen": "...", "rejected": "..."}
python run_llada.py --stage vrpo \
    --sft_ckpt checkpoints/sft/sft_final.pt \
    --pref_data data/pref_pairs.jsonl \
    --n_t 8 \          # VRPO Monte Carlo samples (paper default)
    --model_size small
```

### Generation

```bash
python run_llada.py --stage generate \
    --sft_ckpt checkpoints/sft/sft_final.pt \
    --prompt "Explain quantum entanglement simply." \
    --gen_length 200 \
    --n_steps 100 \
    --strategy low_confidence
```

---

## Training Time Estimates

These are realistic estimates for each stage on common hardware.
All assume bfloat16 precision and standard PyTorch (no FlashAttention).

### Small Model (~120M parameters)

| Stage       | Data Size      | Hardware        | Estimated Time    |
|-------------|----------------|-----------------|-------------------|
| Pre-training| 1B tokens      | 1× A100 40GB    | ~4–6 hours        |
| Pre-training| 10B tokens     | 1× A100 40GB    | ~2–3 days         |
| SFT         | 100K pairs     | 1× A100 40GB    | ~1–2 hours        |
| VRPO (n=8)  | 50K pairs      | 1× A100 40GB    | ~3–5 hours        |
| **Total**   | 1B tok + SFT   | 1× A100 40GB    | **~1 day**        |

### 1B Model

| Stage       | Data Size      | Hardware        | Estimated Time    |
|-------------|----------------|-----------------|-------------------|
| Pre-training| 100B tokens    | 4× A100 80GB    | ~5–7 days         |
| SFT         | 1M pairs       | 4× A100 80GB    | ~6–12 hours       |
| VRPO (n=8)  | 350K pairs     | 4× A100 80GB    | ~1–2 days         |
| **Total**   | 100B tok + SFT | 4× A100 80GB    | **~1 week**       |

### 8B Model (matching the paper)

| Stage       | Data Size      | Hardware           | Estimated Time    |
|-------------|----------------|--------------------|-------------------|
| Pre-training| 2.3T tokens    | 8× H800 (×160 nodes)| ~130K GPU-hours  |
| Pre-training| 2.3T tokens    | 8× A100 80GB       | ~18–24 months*    |
| SFT         | 4.5M pairs     | 8× A100 80GB       | ~3–5 days         |
| VRPO (n=8)  | 350K pairs     | 8× A100 80GB       | ~2–4 days         |
| **Total**   | paper scale    | paper scale        | **130K GPU-hours**|

*The 8B model at paper scale is not feasible on a small cluster.
 Use a pre-trained model (e.g. LLaMA 3 8B adapted to MDM) instead.

### VRPO Compute Overhead

VRPO uses n=8 Monte Carlo samples vs n=1 for naive DPO.
This is **8× more compute per step** but:
- Total alignment training = <0.5% of pre-training cost
- 8× more compute on 0.5% = 4% total overhead → completely affordable
- The variance reduction is WORTH IT: naive DPO can hurt performance

---

## Key Implementation Decisions

### Why no causal mask?
LLaDA's core innovation is **bidirectional attention** (no causal mask).
This lets every token attend to every other token, enabling the model to
predict masked tokens using context from both left AND right.
This is what breaks the reversal curse that plagues autoregressive models.

### Why is VRPO needed?
DPO needs log P(y|x). Diffusion models can't compute this exactly — only
an ELBO approximation via Monte Carlo sampling. With n=1 sample, the
estimator variance is ~44.0 (Table 2 in paper), causing bias and noisy
gradients. VRPO reduces this to ~1.0 via:

1. **Budget (n=8)**: 8 samples → variance ∝ 1/n → ~8× reduction
2. **Optimal allocation**: spread budget across timesteps (not repeated per-timestep)
3. **Antithetic sampling**: share MC samples between policy and ref model
   → positive correlation → their difference has LOWER variance
   → the most critical technique (removing it causes variance=2183!)

### Why SFT regularization in VRPO?
A small SFT loss (weight=0.05) on chosen responses prevents the model
from "gaming" the DPO objective by collapsing to degenerate outputs.
This is a common trick in DPO implementations.

---

## Scaling to Larger Models

For 8B models, you'll need:

1. **FSDP or DeepSpeed ZeRO-3** for model parallelism:
```python
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
model = FSDP(model, ...)
```

2. **FlashAttention** for memory-efficient attention:
```python
# In BidirectionalAttention.forward():
from flash_attn import flash_attn_func
out = flash_attn_func(Q, K, V, causal=False)  # causal=False for LLaDA!
```

3. **Gradient checkpointing** to reduce memory:
```python
model.gradient_checkpointing_enable()
```

4. **HuggingFace Accelerate** for multi-GPU:
```python
from accelerate import Accelerator
accelerator = Accelerator()
model, optimizer, loader = accelerator.prepare(model, optimizer, loader)
```

---

## Using a Pre-trained Backbone (Recommended for 8B)

Instead of pre-training from scratch, adapt a pre-trained LLaMA 3 8B:

```python
from transformers import AutoModelForCausalLM

# Load LLaMA weights
llama = AutoModelForCausalLM.from_pretrained("meta-llama/Meta-Llama-3-8B")

# Remove the causal mask from each attention layer
for layer in llama.model.layers:
    layer.self_attn.is_causal = False

# Continue training with the masked diffusion objective
# (This is similar to what Gong et al. 2024 explore)
```

This skips the 130K GPU-hour pre-training and lets you focus on
the SFT + VRPO alignment stages.

---

## Reproducing Paper Results

| Benchmark | LLaDA SFT | Naive DPO | VRPO (ours) |
|-----------|-----------|-----------|-------------|
| GSM8K     | 78.6      | 80.7      | **83.3**    |
| Math      | 42.2      | 41.6 ↓    | **42.6**    |
| HumanEval | 49.4      | 48.2 ↓    | **52.4**    |
| IFEval    | 62.2      | 62.0 ↓    | **66.2**    |
| Arena-Hard| 10.0      | 11.9      | **14.3**    |

Note: Naive DPO *hurts* on several benchmarks due to high variance.
VRPO consistently improves across all tasks.
