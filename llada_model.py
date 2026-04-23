"""
LLaDA Model Implementation
===========================
Implements the masked diffusion language model (MDM) from:
  "Large Language Diffusion Models" (LLaDA, NeurIPS 2025)

Key differences from a standard causal LM (e.g. LLaMA):
  - NO causal mask → bidirectional attention (like BERT, not GPT)
  - NO KV cache (incompatible with bidirectional attention)
  - Trained to predict masked tokens, not next tokens
  - Uses a special MASK token in the vocabulary

Architecture mirrors LLaMA 3 8B in most hyperparameters but
uses full multi-head attention (not grouped-query) so that the
attention layer is bidirectional.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass
from typing import Optional


# ─────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────

@dataclass
class LLaDAConfig:
    """
    Model configuration.

    Small defaults (~120M params) so you can train on a single GPU.
    Scale up vocab_size / hidden_dim / n_layers for larger models.
    """
    # --- vocabulary ---
    vocab_size: int = 32_000          # tokenizer vocab size
    mask_token_id: int = 32_000       # MASK token appended after vocab
    pad_token_id: int = 0

    # --- architecture ---
    hidden_dim: int = 768             # d_model
    n_layers: int = 12
    n_heads: int = 12
    ffn_dim: int = 3072               # 4 × hidden_dim
    max_seq_len: int = 2048
    dropout: float = 0.0

    # --- training ---
    # 1% of pre-training samples use random sequence length (paper §2.2)
    random_length_prob: float = 0.01

    def __post_init__(self):
        assert self.hidden_dim % self.n_heads == 0, \
            "hidden_dim must be divisible by n_heads"
        self.head_dim = self.hidden_dim // self.n_heads
        # MASK token is always appended at index == vocab_size
        self.mask_token_id    = self.vocab_size
        # Total vocab size includes the extra MASK token
        self.total_vocab_size = self.vocab_size + 1


# Predefined configs matching the paper's scales
LLADA_CONFIGS = {
    # ~120M  – fits on 1× A100 40GB, trains in hours
    "small": LLaDAConfig(
        vocab_size=32_000, hidden_dim=768,  n_layers=12, n_heads=12, ffn_dim=3072
    ),
    # ~1.5B  – fits on 1× A100 80GB
    "1b": LLaDAConfig(
        vocab_size=32_000, hidden_dim=2048, n_layers=22, n_heads=32, ffn_dim=5632
    ),
    # ~8B    – needs 4× A100 80GB with FSDP / DeepSpeed
    "8b": LLaDAConfig(
        vocab_size=126_464, hidden_dim=4096, n_layers=32, n_heads=32, ffn_dim=12288
    ),
}


# ─────────────────────────────────────────────────────────────
# Building blocks
# ─────────────────────────────────────────────────────────────

class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (Zhang & Sennrich, 2019)."""
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return x * norm * self.weight


class RotaryEmbedding(nn.Module):
    """
    Rotary Position Embedding (RoPE) – Su et al. 2024.
    Applied to every Q and K before the attention dot-product.
    """
    def __init__(self, head_dim: int, max_seq_len: int = 4096, base: int = 10_000):
        super().__init__()
        self.head_dim = head_dim
        # Precompute the inverse frequencies
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
        self.register_buffer("inv_freq", inv_freq)
        self._build_cache(max_seq_len)

    def _build_cache(self, seq_len: int):
        t = torch.arange(seq_len, device=self.inv_freq.device).float()
        freqs = torch.outer(t, self.inv_freq)          # (seq_len, head_dim/2)
        emb   = torch.cat([freqs, freqs], dim=-1)      # (seq_len, head_dim)
        self.register_buffer("cos_cache", emb.cos()[None, None])  # (1,1,L,D)
        self.register_buffer("sin_cache", emb.sin()[None, None])

    def _rotate_half(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat([-x2, x1], dim=-1)

    def forward(self, x: torch.Tensor, seq_len: int) -> torch.Tensor:
        """x: (B, n_heads, L, head_dim)"""
        if seq_len > self.cos_cache.shape[2]:
            self._build_cache(seq_len)
        cos = self.cos_cache[:, :, :seq_len]
        sin = self.sin_cache[:, :, :seq_len]
        return x * cos + self._rotate_half(x) * sin


class SwiGLU(nn.Module):
    """
    SwiGLU activation (Shazeer 2020).
    FFN: SwiGLU(x) = Swish(xW1) ⊙ (xW2), then project with W3.
    """
    def __init__(self, hidden_dim: int, ffn_dim: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_dim, ffn_dim, bias=False)
        self.up_proj   = nn.Linear(hidden_dim, ffn_dim, bias=False)
        self.down_proj = nn.Linear(ffn_dim, hidden_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = F.silu(self.gate_proj(x))
        up   = self.up_proj(x)
        return self.down_proj(gate * up)


class BidirectionalAttention(nn.Module):
    """
    Full (non-causal) multi-head self-attention.

    Critical difference from GPT-style models:
      - No causal mask → every token attends to every other token
      - This gives LLaDA bidirectional context needed for mask prediction

    Note: incompatible with KV-cache because cached keys/values from
    previous steps would break the full-context attention.
    """
    def __init__(self, config: LLaDAConfig):
        super().__init__()
        self.n_heads  = config.n_heads
        self.head_dim = config.head_dim

        self.q_proj = nn.Linear(config.hidden_dim, config.hidden_dim, bias=False)
        self.k_proj = nn.Linear(config.hidden_dim, config.hidden_dim, bias=False)
        self.v_proj = nn.Linear(config.hidden_dim, config.hidden_dim, bias=False)
        self.o_proj = nn.Linear(config.hidden_dim, config.hidden_dim, bias=False)

        self.rope = RotaryEmbedding(config.head_dim, config.max_seq_len)
        self.dropout = nn.Dropout(config.dropout)
        self.scale = math.sqrt(self.head_dim)

    def forward(
        self,
        x: torch.Tensor,                        # (B, L, D)
        attention_mask: Optional[torch.Tensor] = None  # (B, L) bool, True = keep
    ) -> torch.Tensor:

        B, L, D = x.shape

        # Project and reshape → (B, n_heads, L, head_dim)
        def _split_heads(t):
            return t.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)

        Q = _split_heads(self.q_proj(x))
        K = _split_heads(self.k_proj(x))
        V = _split_heads(self.v_proj(x))

        # Apply RoPE to Q and K
        Q = self.rope(Q, L)
        K = self.rope(K, L)

        # Scaled dot-product attention — NO causal mask
        attn = torch.matmul(Q, K.transpose(-2, -1)) / self.scale  # (B, H, L, L)

        # Padding mask: mask out pad tokens so they don't contaminate attention
        if attention_mask is not None:
            # attention_mask: (B, L) → (B, 1, 1, L)
            mask = attention_mask[:, None, None, :]          # broadcast over H and Q
            attn = attn.masked_fill(~mask, float("-inf"))

        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)

        # Weighted sum of values → (B, H, L, head_dim) → (B, L, D)
        out = torch.matmul(attn, V)
        out = out.transpose(1, 2).contiguous().view(B, L, D)
        return self.o_proj(out)


class LLaDABlock(nn.Module):
    """Single transformer block: pre-norm attention + pre-norm FFN."""
    def __init__(self, config: LLaDAConfig):
        super().__init__()
        self.attn_norm = RMSNorm(config.hidden_dim)
        self.attn      = BidirectionalAttention(config)
        self.ffn_norm  = RMSNorm(config.hidden_dim)
        self.ffn       = SwiGLU(config.hidden_dim, config.ffn_dim)

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        # Pre-norm residual for attention
        x = x + self.attn(self.attn_norm(x), attention_mask)
        # Pre-norm residual for FFN
        x = x + self.ffn(self.ffn_norm(x))
        return x


# ─────────────────────────────────────────────────────────────
# Full LLaDA Model
# ─────────────────────────────────────────────────────────────

class LLaDAModel(nn.Module):
    """
    The LLaDA Mask Predictor.

    During training:
      - Input  x_t: partially masked token sequence
      - Output: logits over vocabulary for ALL positions
      - Loss computed ONLY at masked positions (see training code)

    During inference (generation):
      - Start from fully masked sequence
      - Iteratively predict and selectively unmask tokens
    """

    def __init__(self, config: LLaDAConfig):
        super().__init__()
        self.config = config

        # +1 for MASK token appended at the end of the vocabulary
        self.embed = nn.Embedding(config.total_vocab_size, config.hidden_dim)
        self.layers = nn.ModuleList([LLaDABlock(config) for _ in range(config.n_layers)])
        self.norm   = RMSNorm(config.hidden_dim)

        # Predict over the REAL vocabulary only (not the mask token itself)
        self.lm_head = nn.Linear(config.hidden_dim, config.vocab_size, bias=False)

        # Weight tying: embed weights shared with lm_head (standard practice)
        # Only tie over the vocab_size slice (not the mask token row)
        self.lm_head.weight = nn.Parameter(self.embed.weight[:config.vocab_size])

        self._init_weights()

    def _init_weights(self):
        """Standard transformer weight initialization."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, std=0.02)

    def forward(
        self,
        input_ids: torch.Tensor,               # (B, L) — may contain MASK tokens
        attention_mask: Optional[torch.Tensor] = None  # (B, L) bool
    ) -> torch.Tensor:
        """
        Returns logits of shape (B, L, vocab_size).
        Loss is computed externally over the masked positions only.
        """
        x = self.embed(input_ids)              # (B, L, D)

        for layer in self.layers:
            x = layer(x, attention_mask)

        x = self.norm(x)
        logits = self.lm_head(x)               # (B, L, vocab_size)
        return logits

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
