"""
VRPO: Variance-Reduced Preference Optimization
================================================
Implements the alignment method from LLaDA 1.5:
  "LLaDA 1.5: Variance-Reduced Preference Optimization for
   Large Language Diffusion Models"

The Problem
-----------
Standard DPO requires exact log-likelihoods log π(y|x).
In diffusion models these are INTRACTABLE — we can only compute
an ELBO approximation via Monte Carlo sampling.

Naively substituting ELBOs into DPO introduces:
  1. Bias:     E[log σ(X̂)] ≠ log σ(E[X̂]) due to sigmoid nonlinearity
  2. Variance: noisy ELBO estimates → noisy gradients → unstable training

Theorem 1 (paper): Both bias and variance of the loss are bounded by
  √Var(preference_score_estimator)

So reducing this variance fixes BOTH problems simultaneously.

VRPO Solution — 3 techniques (all provably unbiased):
  1. Sampling budget  : use n=8 samples instead of n=1
  2. Optimal allocation: set n_t=n, n_yt=1 (budget across timesteps, not per-timestep)
  3. Antithetic sampling: share Monte Carlo samples between π_θ and π_ref
     → induces positive correlation → variance of their DIFFERENCE decreases
"""

import torch
import torch.nn.functional as F
from typing import Tuple, Optional
from model.llada_model import LLaDAModel
from model.diffusion_process import estimate_elbo


# ─────────────────────────────────────────────────────────────
# ELBO-based DPO Loss (naive baseline, without variance reduction)
# ─────────────────────────────────────────────────────────────

def naive_dpo_loss(
    policy_model: LLaDAModel,
    ref_model: LLaDAModel,
    prompt_ids: torch.Tensor,      # (B, L_p)
    chosen_ids: torch.Tensor,      # (B, L_w)  preferred responses
    rejected_ids: torch.Tensor,    # (B, L_l)  rejected responses
    beta: float = 0.2,
    n_t: int = 1,                  # naive: just 1 timestep sample
    n_yt: int = 1,
) -> Tuple[torch.Tensor, dict]:
    """
    Naive DPO with ELBO substitution.

    This is the BASELINE that performs poorly (shown in Table 1 of paper).
    The variance of ELBO with n=1 is extremely high (Var=44.0 in ablation).
    """
    # Estimate ELBOs independently for each of the 4 terms
    elbo_policy_w  = estimate_elbo(policy_model, prompt_ids, chosen_ids,   n_t, n_yt)
    elbo_ref_w     = estimate_elbo(ref_model,    prompt_ids, chosen_ids,   n_t, n_yt)
    elbo_policy_l  = estimate_elbo(policy_model, prompt_ids, rejected_ids, n_t, n_yt)
    elbo_ref_l     = estimate_elbo(ref_model,    prompt_ids, rejected_ids, n_t, n_yt)

    # Preference score (Eq. 7): β × [(ELBO_θ(yw) - ELBO_ref(yw)) - (ELBO_θ(yl) - ELBO_ref(yl))]
    score = beta * ((elbo_policy_w - elbo_ref_w) - (elbo_policy_l - elbo_ref_l))

    loss = -F.logsigmoid(score).mean()

    metrics = {
        "score_mean": score.mean().item(),
        "chosen_elbo": elbo_policy_w.mean().item(),
        "rejected_elbo": elbo_policy_l.mean().item(),
    }
    return loss, metrics


# ─────────────────────────────────────────────────────────────
# VRPO Core: Shared-Sample ELBO Estimation
# ─────────────────────────────────────────────────────────────

def estimate_elbo_antithetic(
    policy_model: LLaDAModel,
    ref_model: LLaDAModel,
    prompt_ids: torch.Tensor,      # (B, L_p)
    response_ids: torch.Tensor,    # (B, L_r)
    n_t: int = 8,
    attention_mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute ELBO for BOTH policy and reference model using the SAME
    Monte Carlo samples (antithetic / coupled sampling).

    This is Proposition 2 from the paper:
        Corr(ELBO_θ(y), ELBO_ref(y)) > 0 when samples are shared
        → Var[ELBO_θ - ELBO_ref] = Var[ELBO_θ] + Var[ELBO_ref] - 2·Cov(...)
        → The covariance term REDUCES total variance

    Why does this work?
    Both π_θ and π_ref started from the same SFT checkpoint.
    Given the same masked input, their predictions are correlated.
    This positive correlation means their errors partially cancel
    when we subtract one ELBO from the other — exactly what DPO needs.

    Returns
    -------
    elbo_policy : (B,)  ELBO under policy model
    elbo_ref    : (B,)  ELBO under reference model
    """
    B, L_r = response_ids.shape
    _, L_p = prompt_ids.shape
    L_total = L_p + L_r
    device  = response_ids.device

    policy_acc = torch.zeros(B, device=device)
    ref_acc    = torch.zeros(B, device=device)

    # Optimal allocation: n_t=n, n_yt=1
    # → all budget spent on DIFFERENT timesteps, one mask per timestep
    for _ in range(n_t):
        # Sample the SAME l for both policy and reference (antithetic coupling)
        l = torch.randint(1, L_r + 1, (B,), device=device)  # (B,)

        # Build masked response — SHARED between policy and ref
        masked_response = response_ids.clone()
        mask_positions  = torch.zeros(B, L_r, dtype=torch.bool, device=device)

        for b in range(B):
            perm = torch.randperm(L_r, device=device)
            chosen_pos = perm[:l[b].item()]
            mask_positions[b, chosen_pos] = True
            masked_response[b, chosen_pos] = policy_model.config.mask_token_id

        # Build full input: prompt (always visible) + masked response
        full_input = torch.cat([prompt_ids, masked_response], dim=1)  # (B, L_total)
        if attention_mask is None:
            attn_mask = torch.ones(B, L_total, dtype=torch.bool, device=device)
        else:
            attn_mask = attention_mask

        # ── Policy model forward ──
        with torch.enable_grad():
            policy_logits = policy_model(full_input, attn_mask)   # (B, L_total, V)

        # ── Reference model forward (no grad needed) ──
        with torch.no_grad():
            ref_logits = ref_model(full_input, attn_mask)

        # Extract response logits only (positions L_p : L_total)
        p_resp_logits   = policy_logits[:, L_p:]    # (B, L_r, V)
        ref_resp_logits = ref_logits[:, L_p:]

        p_log_probs   = F.log_softmax(p_resp_logits,   dim=-1)  # (B, L_r, V)
        ref_log_probs = F.log_softmax(ref_resp_logits, dim=-1)

        # Gather log prob of the TRUE response token at each position
        p_correct   = p_log_probs.gather(2, response_ids.unsqueeze(-1)).squeeze(-1)   # (B, L_r)
        ref_correct = ref_log_probs.gather(2, response_ids.unsqueeze(-1)).squeeze(-1)

        # ELBO contribution: (L_r / l) × sum_{masked} log p(y^i | y_t)
        weight = (L_r / l.float()).unsqueeze(1)               # (B, 1)
        mask_f = mask_positions.float()                        # (B, L_r)

        policy_acc += (weight * p_correct   * mask_f).sum(dim=1)
        ref_acc    += (weight * ref_correct * mask_f).sum(dim=1)

    return policy_acc / n_t, ref_acc / n_t


# ─────────────────────────────────────────────────────────────
# Full VRPO Loss
# ─────────────────────────────────────────────────────────────

def vrpo_loss(
    policy_model: LLaDAModel,
    ref_model: LLaDAModel,
    prompt_ids: torch.Tensor,       # (B, L_p)
    chosen_ids: torch.Tensor,       # (B, L_w)   preferred responses
    rejected_ids: torch.Tensor,     # (B, L_l)   rejected responses
    beta: float = 0.2,
    n_t: int = 8,                   # VRPO default: n=8, all to timesteps
    sft_loss_weight: float = 0.05,  # SFT regularization (paper: 0.05)
    attention_mask_chosen: Optional[torch.Tensor] = None,
    attention_mask_rejected: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, dict]:
    """
    Full VRPO loss = DPO-ELBO loss (with variance reduction) + SFT regularization.

    All three VRPO techniques active:
      ✓ Sampling budget   : n_t=8 samples
      ✓ Optimal allocation: n_yt=1 (all budget to timestep diversity)
      ✓ Antithetic sampling: shared Monte Carlo samples between policy and ref

    SFT regularization (paper §D.3):
        Adding a small SFT loss on the chosen responses improves stability
        and prevents the model from collapsing during alignment.

    Parameters
    ----------
    beta            : KL penalty coefficient (DPO β)
    n_t             : number of Monte Carlo timestep samples (n in paper)
    sft_loss_weight : weight of SFT regularization term

    Returns
    -------
    total_loss : scalar loss to backprop
    metrics    : dict with useful scalars for logging
    """
    # ── Step 1: Antithetic ELBO estimation for CHOSEN responses ──
    # Same Monte Carlo samples used for policy and reference
    elbo_policy_w, elbo_ref_w = estimate_elbo_antithetic(
        policy_model, ref_model,
        prompt_ids, chosen_ids,
        n_t=n_t,
        attention_mask=attention_mask_chosen,
    )

    # ── Step 2: Antithetic ELBO estimation for REJECTED responses ──
    elbo_policy_l, elbo_ref_l = estimate_elbo_antithetic(
        policy_model, ref_model,
        prompt_ids, rejected_ids,
        n_t=n_t,
        attention_mask=attention_mask_rejected,
    )

    # ── Step 3: Preference score (Eq. 7 / 8) ──
    # score = β × [(ELBO_θ(yw) - ELBO_ref(yw)) - (ELBO_θ(yl) - ELBO_ref(yl))]
    score = beta * (
        (elbo_policy_w - elbo_ref_w) - (elbo_policy_l - elbo_ref_l)
    )  # (B,)

    # ── Step 4: DPO-ELBO loss ──
    dpo_loss = -F.logsigmoid(score).mean()

    # ── Step 5: SFT regularization on chosen responses ──
    # Encourages the model to still assign high likelihood to preferred responses
    # This prevents mode collapse and improves training stability
    sft_loss = -elbo_policy_w.mean()

    # ── Step 6: Total loss ──
    total_loss = dpo_loss + sft_loss_weight * sft_loss

    # ── Logging metrics ──
    chosen_reward   = (elbo_policy_w - elbo_ref_w).mean().item()
    rejected_reward = (elbo_policy_l - elbo_ref_l).mean().item()
    reward_margin   = chosen_reward - rejected_reward  # should be positive and growing

    metrics = {
        "loss/total":            total_loss.item(),
        "loss/dpo":              dpo_loss.item(),
        "loss/sft_reg":          sft_loss.item(),
        "reward/chosen":         chosen_reward,
        "reward/rejected":       rejected_reward,
        "reward/margin":         reward_margin,
        "score/mean":            score.mean().item(),
        "score/std":             score.std().item(),
        "elbo/policy_chosen":    elbo_policy_w.mean().item(),
        "elbo/ref_chosen":       elbo_ref_w.mean().item(),
        "elbo/policy_rejected":  elbo_policy_l.mean().item(),
        "elbo/ref_rejected":     elbo_ref_l.mean().item(),
    }

    return total_loss, metrics


# ─────────────────────────────────────────────────────────────
# Score Estimator Variance (for monitoring / ablation)
# ─────────────────────────────────────────────────────────────

@torch.no_grad()
def estimate_score_variance(
    policy_model: LLaDAModel,
    ref_model: LLaDAModel,
    prompt_ids: torch.Tensor,
    chosen_ids: torch.Tensor,
    rejected_ids: torch.Tensor,
    beta: float = 0.2,
    n_t: int = 8,
    n_estimates: int = 16,
) -> float:
    """
    Empirically estimate the variance of the preference score estimator.

    Used for monitoring training stability and reproducing Table 2 ablations.
    Lower variance → better optimization (Theorem 1).

    Computes n_estimates independent estimates of the score, then measures
    their variance across estimates.
    """
    scores = []
    for _ in range(n_estimates):
        ep_w, er_w = estimate_elbo_antithetic(
            policy_model, ref_model, prompt_ids, chosen_ids, n_t=n_t
        )
        ep_l, er_l = estimate_elbo_antithetic(
            policy_model, ref_model, prompt_ids, rejected_ids, n_t=n_t
        )
        score = beta * ((ep_w - er_w) - (ep_l - er_l))
        scores.append(score.mean().item())

    scores_t = torch.tensor(scores)
    return scores_t.var().item()
