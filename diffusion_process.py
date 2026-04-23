"""
Diffusion Process Utilities
============================
Implements the forward (masking) and reverse (unmasking) processes
described in LLaDA §2.1 and Appendix A.

Forward process:
  q(x_t | x_0): mask each token independently with probability t ∈ [0,1]
  At t=1  → all tokens masked
  At t=0  → original sequence (no masks)

Reverse process (inference):
  Start from fully masked sequence at t=1
  Iteratively predict all masked tokens, then remask the low-confidence ones
  Repeat for N steps until t=0

Two remasking strategies:
  1. Random remasking  — remask a random subset of predicted tokens
  2. Low-confidence   — remask the s/t fraction with lowest prediction confidence
     (default; analogous to temperature/top-p in ARMs)
"""

import torch
import torch.nn.functional as F
from typing import Tuple, Optional
from model.llada_model import LLaDAModel, LLaDAConfig


# ─────────────────────────────────────────────────────────────
# Forward Process
# ─────────────────────────────────────────────────────────────

def apply_masking(
    input_ids: torch.Tensor,      # (B, L)  original clean tokens
    t: torch.Tensor,              # (B,)    masking ratio per sample ∈ [0,1]
    mask_token_id: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Forward diffusion: mask each token independently with probability t.

    Paper Eq. (7)/(8):
        q(x^i_t | x^i_0) = (1-t) · δ(x^i_t = x^i_0) + t · δ(x^i_t = M)

    Returns
    -------
    x_t       : masked version of input_ids  (B, L)
    mask_bool : boolean mask, True at masked positions  (B, L)
    """
    B, L = input_ids.shape
    # t has shape (B,) → broadcast to (B, L)
    t_expanded = t.unsqueeze(1).expand(B, L)

    # Sample a Bernoulli mask: True (masked) with prob t
    mask_bool = torch.bernoulli(t_expanded).bool()

    # Replace masked positions with MASK token
    x_t = input_ids.clone()
    x_t[mask_bool] = mask_token_id

    return x_t, mask_bool


def apply_masking_fixed_count(
    input_ids: torch.Tensor,    # (B, L)
    l: torch.Tensor,            # (B,)  exact number of tokens to mask (integer)
    mask_token_id: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Alternative masking used for LIKELIHOOD EVALUATION (Appendix A.2, Eq. 14).

    Instead of masking each token with prob t (which has variance), we mask
    EXACTLY l tokens uniformly at random. This has lower variance for the
    ELBO estimate and is used during DPO / VRPO.

    Paper shows these two approaches are equivalent in expectation.
    """
    B, L = input_ids.shape
    x_t = input_ids.clone()
    mask_bool = torch.zeros_like(input_ids, dtype=torch.bool)

    for b in range(B):
        # Randomly select exactly l[b] positions to mask
        perm = torch.randperm(L, device=input_ids.device)
        chosen = perm[:l[b].item()]
        mask_bool[b, chosen] = True
        x_t[b, chosen] = mask_token_id

    return x_t, mask_bool


# ─────────────────────────────────────────────────────────────
# Training Loss  (Pre-training and SFT)
# ─────────────────────────────────────────────────────────────

def compute_masked_diffusion_loss(
    model: LLaDAModel,
    input_ids: torch.Tensor,               # (B, L)   clean tokens
    attention_mask: Optional[torch.Tensor] = None,  # (B, L)   padding mask
    t_min: float = 1e-4,
    is_sft: bool = False,
    prompt_lengths: Optional[torch.Tensor] = None,  # (B,) lengths of prompts for SFT
) -> torch.Tensor:
    """
    Compute the masked diffusion pre-training / SFT loss.

    Pre-training  (Eq. 3, paper):
        L(θ) = -E_{t,x0,xt} [ (1/t) × Σ_i 1[x^i_t = M] × log p_θ(x^i_0 | x_t) ]

    SFT  (Eq. 5, paper):
        Same but masking applied ONLY to response tokens, not prompt tokens.
        The prompt is always visible (unmasked) as conditioning.

    Parameters
    ----------
    is_sft          : if True, only mask response tokens
    prompt_lengths  : (B,) number of prompt tokens per sample (required if is_sft=True)
    """
    B, L = input_ids.shape
    device = input_ids.device

    # Sample masking ratio t ~ U(0, 1] per sample
    # Small t_min avoids t=0 (division by zero in loss weight)
    t = torch.rand(B, device=device) * (1 - t_min) + t_min  # (B,)

    # Apply masking
    if is_sft:
        # Only mask response tokens; prompt always visible
        assert prompt_lengths is not None, "prompt_lengths required for SFT"
        x_t = input_ids.clone()
        mask_bool = torch.zeros(B, L, dtype=torch.bool, device=device)

        for b in range(B):
            plen = prompt_lengths[b].item()
            # Only consider response positions
            response_len = L - plen
            if response_len > 0:
                # t[b] fraction of response tokens are masked
                num_to_mask = max(1, int(t[b].item() * response_len))
                perm = torch.randperm(response_len, device=device) + plen
                chosen = perm[:num_to_mask]
                mask_bool[b, chosen] = True
                x_t[b, chosen] = model.config.mask_token_id
    else:
        # Pre-training: mask all positions uniformly
        x_t, mask_bool = apply_masking(input_ids, t, model.config.mask_token_id)

    # Forward pass — bidirectional attention sees full x_t
    logits = model(x_t, attention_mask)  # (B, L, vocab_size)

    # Cross-entropy loss at masked positions only
    # target: original token id at each masked position
    targets = input_ids[mask_bool]            # (num_masked,)
    preds   = logits[mask_bool]               # (num_masked, vocab_size)

    if targets.numel() == 0:
        return torch.tensor(0.0, requires_grad=True, device=device)

    ce_loss = F.cross_entropy(preds, targets, reduction="none")  # (num_masked,)

    # Weight by 1/t for the corresponding samples
    # Each masked token belongs to a sample with its own t value
    t_weights = (1.0 / t).unsqueeze(1).expand(B, L)     # (B, L)
    weights   = t_weights[mask_bool]                      # (num_masked,)

    loss = (ce_loss * weights).mean()
    return loss


# ─────────────────────────────────────────────────────────────
# ELBO Estimation for Likelihood  (used in VRPO / DPO)
# ─────────────────────────────────────────────────────────────

def estimate_elbo(
    model: LLaDAModel,
    prompt_ids: torch.Tensor,     # (B, L_p)   prompt tokens
    response_ids: torch.Tensor,   # (B, L_r)   clean response tokens
    n_t: int = 8,                 # number of distinct timesteps to sample
    n_yt: int = 1,                # masked samples per timestep (paper: set to 1)
    attention_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Estimate the ELBO for p_θ(response | prompt).

    Uses the fixed-count masking variant (Eq. 14, Appendix A.2) which
    has lower variance than the random Bernoulli masking.

    VRPO optimal allocation (Proposition 1):
        Set n_t = n (all budget to timestep diversity), n_yt = 1
        This minimizes variance of the ELBO estimator.

    Returns
    -------
    elbo : (B,)  estimated ELBO per sample (negative log-likelihood upper bound)
    """
    B, L_r = response_ids.shape
    _, L_p = prompt_ids.shape
    device = response_ids.device
    L_total = L_p + L_r

    elbo_acc = torch.zeros(B, device=device)

    for _ in range(n_t):
        for _ in range(n_yt):
            # Sample l ~ Uniform{1, ..., L_r} for each item in batch
            l = torch.randint(1, L_r + 1, (B,), device=device)  # (B,)

            # Create the masked response using fixed-count masking
            # This deterministically masks exactly l tokens
            x_t, mask_bool = apply_masking_fixed_count(
                response_ids, l, model.config.mask_token_id
            )

            # Concatenate prompt (always unmasked) + masked response
            full_input = torch.cat([prompt_ids, x_t], dim=1)         # (B, L_total)
            full_target = torch.cat([
                torch.full((B, L_p), -100, device=device, dtype=torch.long),
                response_ids
            ], dim=1)  # (B, L_total); -100 = ignore prompt positions

            # Full attention mask (if provided, prepend ones for prompt)
            if attention_mask is not None:
                full_attn = attention_mask
            else:
                full_attn = torch.ones(B, L_total, dtype=torch.bool, device=device)

            # Forward pass
            logits = model(full_input, full_attn)   # (B, L_total, vocab_size)

            # Compute per-token log-probs at the MASKED RESPONSE positions only
            response_logits = logits[:, L_p:]       # (B, L_r, vocab_size)
            log_probs = F.log_softmax(response_logits, dim=-1)  # (B, L_r, vocab_size)

            # Gather log prob of the CORRECT (original) response token
            correct_log_p = log_probs.gather(
                2, response_ids.unsqueeze(-1)
            ).squeeze(-1)  # (B, L_r)

            # Only sum over masked positions
            mask_float = mask_bool.float()  # (B, L_r)

            # ELBO contribution for this sample (Eq. 15):
            # (L_r / l) * sum_{masked} log p_θ(y^i | y_t)
            # Weight = L_r / l  (inverse of masking fraction)
            weight = (L_r / l.float()).unsqueeze(1)           # (B, 1)
            contribution = (weight * correct_log_p * mask_float).sum(dim=1)  # (B,)

            elbo_acc += contribution

    elbo = elbo_acc / (n_t * n_yt)
    return elbo


# ─────────────────────────────────────────────────────────────
# Reverse Process (Generation / Inference)
# ─────────────────────────────────────────────────────────────

@torch.no_grad()
def generate(
    model: LLaDAModel,
    prompt_ids: torch.Tensor,         # (1, L_p) or (B, L_p)
    gen_length: int = 256,            # length of response to generate
    n_steps: int = 100,               # number of reverse diffusion steps
    strategy: str = "low_confidence", # "low_confidence" | "random"
    temperature: float = 1.0,
    eos_token_id: Optional[int] = None,
) -> torch.Tensor:
    """
    Generate text via the reverse diffusion process.

    Algorithm (paper §2.4, Algorithms 4 & 5):
    1. Start: fully masked response [M, M, ..., M]
    2. For each step from t=1 to t=1/N:
       a. Feed prompt + masked_response into mask predictor
       b. Get predictions for all masked positions simultaneously
       c. Decide which tokens to "commit" (unmask) and which to remask
       d. Low-confidence strategy: commit the most confident tokens
    3. Return final unmasked sequence

    Parameters
    ----------
    strategy : "low_confidence" (default, better quality)
                "random" (faster, simpler)
    """
    B = prompt_ids.shape[0]
    device = prompt_ids.device
    L_p = prompt_ids.shape[1]

    # Step 1: start with fully masked response
    response = torch.full(
        (B, gen_length), model.config.mask_token_id, dtype=torch.long, device=device
    )

    # Uniform timesteps from t=1 down to t=1/N
    timesteps = torch.linspace(1.0, 1.0 / n_steps, n_steps, device=device)

    for i, t in enumerate(timesteps):
        s = t - (1.0 / n_steps)  # next (smaller) timestep
        s = max(s.item(), 0.0)

        # Concatenate prompt (always visible) + current (partially masked) response
        full_input = torch.cat([prompt_ids, response], dim=1)  # (B, L_p + gen_length)
        attn_mask  = torch.ones(B, L_p + gen_length, dtype=torch.bool, device=device)

        # Forward pass — predict all positions
        logits = model(full_input, attn_mask)              # (B, L_total, vocab_size)
        response_logits = logits[:, L_p:]                  # (B, gen_length, vocab_size)

        if temperature != 1.0:
            response_logits = response_logits / temperature

        probs = F.softmax(response_logits, dim=-1)         # (B, gen_length, vocab_size)

        # Greedy prediction for each position
        pred_tokens = probs.argmax(dim=-1)                 # (B, gen_length)
        confidence  = probs.max(dim=-1).values             # (B, gen_length)

        # Identify which positions are currently masked
        is_masked = (response == model.config.mask_token_id)  # (B, gen_length)

        # Decide how many tokens to keep unmasked at timestep s
        # Target: fraction (1-s) of tokens should be unmasked
        n_to_unmask = int((1.0 - s) * gen_length)

        # Start from existing unmasked tokens + new predictions
        new_response = response.clone()
        # Predict all masked positions first
        new_response[is_masked] = pred_tokens[is_masked]

        if s > 0:  # Not the final step — need to remask some tokens
            if strategy == "low_confidence":
                # Remask the (gen_length - n_to_unmask) positions with lowest confidence
                # Only remask tokens that were masked in this step (not already committed)
                conf_for_remask = confidence.clone()
                # Tokens that were already unmasked → give them infinite confidence
                conf_for_remask[~is_masked] = float("inf")

                n_to_remask = gen_length - n_to_unmask
                if n_to_remask > 0:
                    # Find the n_to_remask tokens with lowest confidence
                    _, low_conf_indices = conf_for_remask.topk(
                        n_to_remask, dim=1, largest=False
                    )
                    # Remask them
                    new_response.scatter_(1, low_conf_indices,
                                         model.config.mask_token_id)

            elif strategy == "random":
                # Randomly remask s/t fraction of the newly predicted tokens
                remask_prob = s / t.item() if t.item() > 0 else 0.0
                remask_mask = (
                    torch.rand(B, gen_length, device=device) < remask_prob
                ) & is_masked
                new_response[remask_mask] = model.config.mask_token_id

        response = new_response

        # Early stopping: if no more masks remain, we're done
        if (response == model.config.mask_token_id).sum() == 0:
            break

    # Trim at EOS token if provided
    if eos_token_id is not None:
        for b in range(B):
            eos_pos = (response[b] == eos_token_id).nonzero(as_tuple=True)
            if len(eos_pos[0]) > 0:
                response[b, eos_pos[0][0] + 1:] = 0  # pad rest

    return response  # (B, gen_length)
