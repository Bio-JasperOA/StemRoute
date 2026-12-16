"""
Dual-Subspace Spectral-Equivariant Conservation Router (StemRoute-DSR).

Decomposes the G-gene transcriptional perturbation space strictly into two
orthogonal subspaces defined solely from training perturbations:
  1. Shared Principal Program Subspace S = span(V_tr), modulated by a smooth
     3-parameter monotonic Spectral Wiener-Precision Calibration filter gamma(k)
     and per-gene conservation routing gate alpha_g in (0, 1).
  2. Orthogonal Target-Specific Nullspace S_perp = span(V_tr)^perp, modeled by
     a full-rank gene-equivariant translator with exact orthogonal projection
     Pi_{S_perp} and Out-of-Fold Orthogonal Nullspace Supervision (OOF-ONS).
"""
from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class DualSubspaceConservationRouter(nn.Module):
    """End-to-end differentiable Dual-Subspace Conservation Router (StemRoute-DSR)."""

    def __init__(
        self,
        n_genes: int = 2500,
        n_spec: int = 149,
        n_conserved_branches: int = 4,
        d_target_ctx: int = 14,
        d_null_feat: int = 6,
        use_nullspace: bool = True,
        use_swpc: bool = True,
        use_selfcons: bool = True,
        use_cons_gate: bool = True,
    ) -> None:
        super().__init__()
        self.n_genes = int(n_genes)
        self.n_spec = int(n_spec)
        self.n_conserved_branches = int(n_conserved_branches)
        self.use_nullspace = bool(use_nullspace)
        self.use_swpc = bool(use_swpc)
        self.use_selfcons = bool(use_selfcons)
        self.use_cons_gate = bool(use_cons_gate)

        # Conserved-branch synthesis logits
        self.cons_logits = nn.Parameter(torch.zeros(self.n_conserved_branches))

        # Interpretable Per-Gene Conservation Routing Gate alpha_g in (0, 1)
        self.cg_scale = nn.Parameter(torch.tensor(2.0))
        self.cg_bias = nn.Parameter(torch.tensor(0.5))
        self.cg_res = nn.Parameter(torch.zeros(self.n_genes))

        # Target-conditioned zero-target-leakage cross-atlas self-consistency modulator
        self.sc_net = nn.Sequential(
            nn.Linear(d_target_ctx, 24),
            nn.SiLU(),
            nn.Linear(24, 2),
        )
        nn.init.zeros_(self.sc_net[-1].weight)
        nn.init.zeros_(self.sc_net[-1].bias)

        # Smooth monotonic Spectral Wiener-Precision Calibration (SWPC)
        self.swpc_a0 = nn.Parameter(torch.tensor(0.54))
        self.swpc_a1 = nn.Parameter(torch.tensor(-2.4))
        self.swpc_tau = nn.Parameter(torch.tensor(0.10))
        self.swpc_hub = nn.Parameter(torch.tensor(0.0))

        # Branch 2: Full-Rank Gene-Equivariant Orthogonal Nullspace Translator
        self.null_mlp = nn.Sequential(
            nn.Linear(d_null_feat, 24),
            nn.LayerNorm(24),
            nn.SiLU(),
            nn.Linear(24, 1),
        )
        self.null_skip = nn.Linear(d_null_feat, 1, bias=False)
        nn.init.zeros_(self.null_skip.weight)
        self.null_gain = nn.Sequential(
            nn.Linear(d_target_ctx, 24),
            nn.SiLU(),
            nn.Linear(24, 1),
        )
        nn.init.zeros_(self.null_gain[-1].weight)
        nn.init.constant_(self.null_gain[-1].bias, -0.2)

    def get_swpc_gain(self, s_norm: torch.Tensor) -> torch.Tensor:
        """Compute smooth monotonic Spectral Wiener-Precision gain gamma(k)."""
        if not self.use_swpc:
            return torch.ones_like(s_norm)
        a0 = F.softplus(self.swpc_a0).clamp(0.80, 1.30)
        a1 = F.softplus(self.swpc_a1) + 0.03
        tau = self.swpc_tau.clamp(-0.10, 0.35)
        raw = torch.pow(s_norm + a1, -tau)
        anchor_idx = min(8, s_norm.shape[0] - 1)
        raw = raw / (raw[anchor_idx] + 1e-6)
        hub_mask = torch.ones_like(raw)
        n_hub = min(4, s_norm.shape[0])
        hub_mask[:n_hub] = 1.0 - 0.14 * torch.tanh(self.swpc_hub)
        return a0 * raw * hub_mask

    def forward(
        self,
        cons_branches: torch.Tensor,
        native_branch: torch.Tensor,
        target_ctx: torch.Tensor,
        null_feat: torch.Tensor,
        vt_full: torch.Tensor,
        vt_proj: torch.Tensor,
        s_norm: torch.Tensor,
        lam_prior: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            cons_branches: (B, K_cons, G) conserved multi-atlas / graph predictions.
            native_branch: (B, G) target-lineage native chromatin/GRN prediction.
            target_ctx: (B, d_target_ctx) zero-label cross-atlas self-consistency context.
            null_feat: (B, G, d_null_feat) full-rank per-(target, gene) nullspace features.
            vt_full: (R, G) orthonormal principal training perturbation basis.
            vt_proj: (R_proj, G) orthonormal basis for orthogonal projection (full or OOF fold).
            s_norm: (R,) normalized training singular values S_k / S_0.
            lam_prior: optional (G,) empirical conservation prior in [0, 1].
        Returns:
            y_hat: (B, G) orthogonal sum y_S + y_P
            y_S: (B, G) shared principal-subspace component strictly inside span(vt_full)
            y_P: (B, G) target-specific nullspace component strictly orthogonal to span(vt_proj)
            alpha_g: (G,) interpretable per-gene conservation routing gate in (0, 1)
            gamma_k: (R,) spectral Wiener-precision calibration gains
        """
        w_c = F.softmax(self.cons_logits, dim=0)
        y_cons = torch.einsum("k,bkg->bg", w_c, cons_branches)

        if lam_prior is None:
            lam_prior = torch.full((self.n_genes,), 0.5, device=y_cons.device, dtype=y_cons.dtype)

        if self.use_cons_gate:
            base_logit = self.cg_scale * (lam_prior - 0.5) + self.cg_bias + 0.30 * torch.tanh(self.cg_res)
            alpha_g = torch.sigmoid(base_logit)
        else:
            base_logit = torch.full((self.n_genes,), 1.4, device=y_cons.device, dtype=y_cons.dtype)
            alpha_g = torch.sigmoid(base_logit)

        if self.use_selfcons:
            tm = 0.25 * torch.tanh(self.sc_net(target_ctx))
            gate_pg = torch.sigmoid(base_logit.unsqueeze(0) + tm[:, 0:1])
            amp_p = 1.0 + 0.10 * tm[:, 1:2]
        else:
            gate_pg = alpha_g.unsqueeze(0).expand(y_cons.shape[0], -1)
            amp_p = torch.ones((y_cons.shape[0], 1), device=y_cons.device, dtype=y_cons.dtype)

        y_routed = (gate_pg * y_cons + (1.0 - gate_pg) * native_branch) * amp_p

        # Branch 1: Shared Program Subspace S with SWPC
        c_s = y_routed @ vt_full.T
        gamma_k = self.get_swpc_gain(s_norm)
        y_s = (c_s * gamma_k.unsqueeze(0)) @ vt_full

        # Branch 2: Full-Rank Gene-Equivariant Orthogonal Nullspace S_perp
        if self.use_nullspace:
            y_base_p = y_routed - (y_routed @ vt_proj.T) @ vt_proj
            y_eq = (self.null_mlp(null_feat).squeeze(-1) + self.null_skip(null_feat).squeeze(-1)) * alpha_g.unsqueeze(0)
            y_eq_orth = y_eq - (y_eq @ vt_proj.T) @ vt_proj
            beta_p = F.softplus(self.null_gain(target_ctx))
            y_p = y_base_p + beta_p * y_eq_orth
        else:
            y_p = torch.zeros_like(y_s)

        return y_s + y_p, y_s, y_p, alpha_g, gamma_k


def oof_orthogonal_nullspace_loss(
    y_null_pred: torch.Tensor,
    y_true: torch.Tensor,
    vt_oof: torch.Tensor,
    cos_weight: float = 0.0004,
) -> torch.Tensor:
    """Out-of-Fold Orthogonal Nullspace Supervision (OOF-ONS) loss."""
    y_true_null = y_true - (y_true @ vt_oof.T) @ vt_oof
    y_pred_null = y_null_pred - (y_null_pred @ vt_oof.T) @ vt_oof
    l_mse = F.mse_loss(y_pred_null, y_true_null)
    l_cos = (1.0 - F.cosine_similarity(y_pred_null, y_true_null, dim=-1, eps=1e-6)).mean()
    return l_mse + float(cos_weight) * l_cos


class OrthogonalGradientDecoupledDSR(DualSubspaceConservationRouter):
    """Dual-Subspace Conservation Router with Orthogonal Gradient Decoupling (StemRoute-DSR-OGD).

    Eliminates destructive MSE-vs-contrastive gradient interference by decoupling
    backpropagation across the strictly orthogonal training-defined subspaces
    ``S = span(V_tr)`` and ``S_perp = span(V_proj)^perp``:
      - ``y_S`` is optimized strictly with L2/MAE + biological program fidelity in ``S``.
      - ``y_P`` is projected via ``Pi_{S_perp}`` and optimized against ``y_S.detach() + y_P``
        with OOF-ONS + symmetric retrieval InfoNCE so target-specific discrimination
        resolves residual ambiguity in ``S_perp`` without corrupting ``y_S``.
    """

    def forward_decoupled(
        self,
        cons_branches: torch.Tensor,
        native_branch: torch.Tensor,
        target_ctx: torch.Tensor,
        null_feat: torch.Tensor,
        vt_full: torch.Tensor,
        vt_proj: torch.Tensor,
        s_norm: torch.Tensor,
        lam_prior: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(y_hat, y_hat_ogd, y_s, y_p, alpha_g, gamma_k)`` where ``y_hat_ogd = y_s.detach() + y_p``."""
        y_hat, y_s, y_p, alpha_g, gamma_k = self.forward(
            cons_branches=cons_branches,
            native_branch=native_branch,
            target_ctx=target_ctx,
            null_feat=null_feat,
            vt_full=vt_full,
            vt_proj=vt_proj,
            s_norm=s_norm,
            lam_prior=lam_prior,
        )
        y_hat_ogd = y_s.detach() + y_p
        return y_hat, y_hat_ogd, y_s, y_p, alpha_g, gamma_k


def orthogonal_gradient_decoupled_loss(
    y_s: torch.Tensor,
    y_p: torch.Tensor,
    y_true: torch.Tensor,
    vt_oof: torch.Tensor,
    ret_mask: Optional[torch.Tensor] = None,
    tau: float = 0.045,
    oof_weight: float = 1.0,
    nce_weight: float = 0.02,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute decoupled shared-subspace (L_S) and orthogonal-nullspace (L_P) objectives.

    Returns ``(loss_shared, loss_nullspace)`` where ``loss_nullspace`` depends on
    ``y_s.detach() + y_p`` so contrastive gradients never propagate into ``y_s``.
    """
    y_true_s = (y_true @ vt_oof.T) @ vt_oof
    y_s_proj = (y_s @ vt_oof.T) @ vt_oof
    loss_s = F.mse_loss(y_s_proj, y_true_s)

    loss_oof = oof_orthogonal_nullspace_loss(y_p, y_true, vt_oof)
    y_comb = y_s.detach() + y_p
    if ret_mask is not None:
        pred_r = y_comb[:, ret_mask]
        true_r = y_true[:, ret_mask]
    else:
        pred_r = y_comb
        true_r = y_true
    pn = F.normalize(pred_r, dim=-1, eps=1e-6)
    yn = F.normalize(true_r, dim=-1, eps=1e-6)
    logits = (pn @ yn.T) / float(tau)
    labels = torch.arange(y_true.shape[0], device=y_true.device)
    l_nce = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
    loss_p = float(oof_weight) * loss_oof + float(nce_weight) * l_nce
    return loss_s, loss_p
