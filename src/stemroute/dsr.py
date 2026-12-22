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


class BasalDecoupledTriBandRouter(nn.Module):
    """Basal-Axis Decoupled Tri-Band Spectral + Full-Rank Nullspace Router.

    Decomposes centered perturbation transcriptional responses into four strictly
    mutually orthogonal subspaces constructed solely from training perturbations:
      1. ``u_b = b_train / ||b_train||`` — basal mean-effect axis with strength-adaptive
         negative-shrinkage decoupling (prevents weak-perturbation collapse onto ``-u_b``).
      2. ``S_hub`` (top ``r_hub`` singular modes orthogonal to ``u_b``) — global stress/hub
         modes protected by pure-L2/program supervision (detached from contrastive losses).
      3. ``S_prog`` (remaining training singular modes orthogonal to ``u_b``) — biological
         program modes modulated by 3-knot Spectral Wiener-Precision Calibration (SWPC).
      4. ``S_perp`` (orthogonal complement) — full-rank gene-equivariant translator
         projected via ``Pi_{S_perp}``.

    Also modulates the interpretable per-gene conservation routing gate ``alpha_g in (0, 1)``
    with optional resting target-lineage chromatin features (e.g., H1/H9 ESC Roadmap).
    """

    def __init__(
        self,
        n_genes: int = 2500,
        n_cons_branches: int = 6,
        n_nat_branches: int = 2,
        d_target_ctx: int = 34,
        d_null_feat: int = 12,
        h1_chrom_g: Optional[torch.Tensor] = None,
        r_hub: int = 4,
        use_basal_decouple: bool = True,
        use_h1_chrom: bool = True,
    ) -> None:
        super().__init__()
        self.n_genes = int(n_genes)
        self.r_hub = int(r_hub)
        self.use_basal_decouple = bool(use_basal_decouple)
        self.use_h1_chrom = bool(use_h1_chrom)

        if h1_chrom_g is None:
            chrom_buf = torch.zeros((self.n_genes, 4), dtype=torch.float32)
        else:
            chrom_buf = h1_chrom_g.detach().clone().float()
        self.register_buffer("h1_chrom_g", chrom_buf)

        self.cons_logits = nn.Parameter(torch.zeros(int(n_cons_branches)))
        self.nat_logits = nn.Parameter(torch.zeros(int(n_nat_branches)))
        self.branch_attn = nn.Sequential(
            nn.Linear(int(d_target_ctx), 32),
            nn.LayerNorm(32),
            nn.SiLU(),
            nn.Linear(32, int(n_cons_branches)),
        )
        nn.init.zeros_(self.branch_attn[-1].weight)
        nn.init.zeros_(self.branch_attn[-1].bias)

        self.cg_scale = nn.Parameter(torch.tensor(2.0))
        self.cg_bias = nn.Parameter(torch.tensor(0.65))
        self.cg_res = nn.Parameter(torch.zeros(self.n_genes))
        self.chrom_gate = nn.Sequential(
            nn.Linear(int(chrom_buf.shape[1]), 16),
            nn.SiLU(),
            nn.Linear(16, 1),
        )
        nn.init.zeros_(self.chrom_gate[-1].weight)
        nn.init.zeros_(self.chrom_gate[-1].bias)

        self.sc_net = nn.Sequential(
            nn.Linear(int(d_target_ctx), 32),
            nn.LayerNorm(32),
            nn.SiLU(),
            nn.Linear(32, 3),
        )
        nn.init.zeros_(self.sc_net[-1].weight)
        nn.init.zeros_(self.sc_net[-1].bias)

        self.b_neg_base = nn.Parameter(torch.tensor(0.95))
        self.b_neg_net = nn.Sequential(
            nn.Linear(int(d_target_ctx) + 4, 32),
            nn.LayerNorm(32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )
        nn.init.zeros_(self.b_neg_net[-1].weight)
        nn.init.zeros_(self.b_neg_net[-1].bias)

        self.hub_gain = nn.Parameter(torch.zeros(self.r_hub))
        self.swpc_a0 = nn.Parameter(torch.tensor(0.5413))
        self.swpc_a1 = nn.Parameter(torch.tensor(-2.4))
        self.swpc_tau = nn.Parameter(torch.tensor(0.08))
        self.spec_knots = nn.Parameter(torch.zeros(3))

        self.null_mlp = nn.Sequential(
            nn.Linear(int(d_null_feat), 28),
            nn.LayerNorm(28),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(28, 14),
            nn.LayerNorm(14),
            nn.GELU(),
            nn.Linear(14, 1),
        )
        nn.init.zeros_(self.null_mlp[-1].weight)
        nn.init.zeros_(self.null_mlp[-1].bias)
        self.null_skip = nn.Linear(int(d_null_feat), 1, bias=False)
        nn.init.zeros_(self.null_skip.weight)
        self.null_gain = nn.Sequential(
            nn.Linear(int(d_target_ctx) + 4, 32),
            nn.LayerNorm(32),
            nn.SiLU(),
            nn.Linear(32, 2),
        )
        nn.init.zeros_(self.null_gain[-1].weight)
        nn.init.zeros_(self.null_gain[-1].bias)

    def get_swpc_gain(self, s_norm: torch.Tensor) -> torch.Tensor:
        """Compute 3-knot smooth Spectral Wiener-Precision Calibration gain."""
        r = s_norm.shape[0]
        a0 = F.softplus(self.swpc_a0).clamp(0.80, 1.38)
        a1 = F.softplus(self.swpc_a1) + 0.03
        tau = self.swpc_tau.clamp(-0.10, 0.42)
        raw = torch.pow(s_norm + a1, -tau)
        raw = raw / (raw[min(8, r - 1)] + 1e-6)
        u = torch.linspace(0.0, 1.0, r, device=s_norm.device, dtype=s_norm.dtype)
        centers = torch.tensor([0.12, 0.45, 0.85], device=s_norm.device, dtype=s_norm.dtype)
        bumps = torch.exp(-((u.unsqueeze(1) - centers.unsqueeze(0)) ** 2) / (2.0 * 0.22 ** 2))
        gain = a0 * raw * torch.exp(0.30 * torch.tanh(bumps @ self.spec_knots))
        rh = min(self.r_hub, r)
        out = gain.clone()
        out[:rh] = 0.60 + 0.55 * torch.sigmoid(self.hub_gain[:rh] + 0.9808)
        return out

    def forward(
        self,
        cons_b: torch.Tensor,
        nat_b: torch.Tensor,
        ctx: torch.Tensor,
        ngf: torch.Tensor,
        u_b: torch.Tensor,
        vt_orth: torch.Tensor,
        s_norm: torch.Tensor,
        lam_prior: Optional[torch.Tensor] = None,
        b_neg_floor: float = 0.72,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(y_centered, y_b, y_hub, y_prog, y_null, alpha_g)``."""
        w_c = F.softmax(self.cons_logits.unsqueeze(0) + 0.50 * torch.tanh(self.branch_attn(ctx)), dim=-1)
        y_cons = torch.einsum("bk,bkg->bg", w_c, cons_b)
        w_n = F.softmax(self.nat_logits, dim=0)
        y_nat = torch.einsum("k,bkg->bg", w_n, nat_b)

        if lam_prior is None:
            lam_prior = torch.full((self.n_genes,), 0.5, device=y_cons.device, dtype=y_cons.dtype)

        chr_shift = 0.28 * torch.tanh(self.chrom_gate(self.h1_chrom_g).squeeze(-1)) if self.use_h1_chrom else 0.0
        base_logit = self.cg_scale * (lam_prior - 0.5) + self.cg_bias + 0.28 * torch.tanh(self.cg_res) + chr_shift
        alpha_g = torch.sigmoid(base_logit)

        tm = 0.25 * torch.tanh(self.sc_net(ctx))
        gate_pg = torch.sigmoid(base_logit.unsqueeze(0) + tm[:, 0:1])
        amp_prog = 1.0 + 0.12 * tm[:, 1:2]
        amp_hub = 1.0 + 0.10 * tm[:, 2:3]
        yc_routed = gate_pg * y_cons + (1.0 - gate_pg) * y_nat

        if not self.use_basal_decouple:
            z0 = torch.zeros_like(yc_routed)
            return yc_routed, z0, z0, yc_routed, z0, alpha_g

        u_unit = F.normalize(u_b, dim=0, eps=1e-12)
        cb = yc_routed @ u_unit
        yo = yc_routed - cb.unsqueeze(1) * u_unit.unsqueeze(0)
        rh = min(self.r_hub, vt_orth.shape[0])
        c_all = yo @ vt_orth.T
        yo_hub = c_all[:, :rh] @ vt_orth[:rh]
        yo_prog = c_all[:, rh:] @ vt_orth[rh:]
        yo_null = yo - c_all @ vt_orth

        e_ctx = torch.cat([
            ctx,
            torch.stack([cb, torch.norm(yo_hub, dim=-1), torch.norm(yo_prog, dim=-1), torch.norm(yo_null, dim=-1)], dim=-1),
        ], dim=-1)
        b_logit = self.b_neg_base + 0.65 * torch.tanh(self.b_neg_net(e_ctx).squeeze(-1))
        g_bneg = float(b_neg_floor) + (1.05 - float(b_neg_floor)) * torch.sigmoid(b_logit)
        cb_cal = torch.where(cb < 0.0, g_bneg * cb, cb)
        y_b = cb_cal.unsqueeze(1) * u_unit.unsqueeze(0)

        gamma_k = self.get_swpc_gain(s_norm)
        y_hub = ((c_all[:, :rh] * gamma_k[:rh].unsqueeze(0)) * amp_hub) @ vt_orth[:rh]
        y_prog = ((c_all[:, rh:] * gamma_k[rh:].unsqueeze(0)) * amp_prog) @ vt_orth[rh:]

        ng = self.null_gain(e_ctx)
        g_nbase = 0.72 + 0.60 * torch.sigmoid(ng[:, 0:1])
        g_neq = 1.15 * torch.sigmoid(ng[:, 1:2])
        y_eq = (self.null_mlp(ngf).squeeze(-1) + self.null_skip(ngf).squeeze(-1)) * (0.45 + 0.55 * alpha_g.unsqueeze(0))
        y_eq = y_eq - (y_eq @ u_unit).unsqueeze(1) * u_unit.unsqueeze(0)
        y_eq_orth = y_eq - (y_eq @ vt_orth.T) @ vt_orth
        y_null = g_nbase * yo_null + g_neq * y_eq_orth

        return y_b + y_hub + y_prog + y_null, y_b, y_hub, y_prog, y_null, alpha_g


def basal_decoupled_triband_loss(
    y_b: torch.Tensor,
    y_hub: torch.Tensor,
    y_prog: torch.Tensor,
    y_null: torch.Tensor,
    y_true: torch.Tensor,
    u_b: torch.Tensor,
    vt_orth: torch.Tensor,
    ret_mask: Optional[torch.Tensor] = None,
    r_hub: int = 4,
    nce_weight: float = 0.004,
    iso_weight: float = 0.015,
    tau: float = 0.065,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute decoupled subspace MSE, Hub-Detached InfoNCE, and Pairwise Gram Anisotropy losses.

    ``y_hub`` is detached in both ``l_nce`` and ``l_iso`` so contrastive/anisotropy gradients
    never corrupt the global hub modes ``S_hub``.
    """
    u_unit = F.normalize(u_b, dim=0, eps=1e-12)
    cbt = y_true @ u_unit
    yt_b = cbt.unsqueeze(1) * u_unit.unsqueeze(0)
    yt_o = y_true - yt_b
    ct = yt_o @ vt_orth.T
    rh = min(int(r_hub), vt_orth.shape[0])
    yt_h = ct[:, :rh] @ vt_orth[:rh]
    yt_p = ct[:, rh:] @ vt_orth[rh:]
    yt_n = yt_o - ct @ vt_orth
    l_sub = (
        F.mse_loss(y_b, yt_b)
        + F.mse_loss(y_hub, yt_h)
        + F.mse_loss(y_prog, yt_p)
        + 1.35 * F.mse_loss(y_null, yt_n)
    )

    y_spec = y_b + y_hub.detach() + y_prog + y_null
    B = y_true.shape[0]
    labels = torch.arange(B, device=y_true.device)
    pr = F.normalize(y_spec[:, ret_mask] if ret_mask is not None else y_spec, dim=-1, eps=1e-6)
    yr = F.normalize(y_true[:, ret_mask] if ret_mask is not None else y_true, dim=-1, eps=1e-6)
    lg = (pr @ yr.T) / float(tau)
    l_nce = 0.5 * (F.cross_entropy(lg, labels) + F.cross_entropy(lg.T, labels))

    pf = F.normalize(y_spec, dim=-1, eps=1e-6)
    yf = F.normalize(y_true, dim=-1, eps=1e-6)
    Gp, Gt = pf @ pf.T, yf @ yf.T
    off = ~torch.eye(B, dtype=torch.bool, device=y_true.device)
    l_iso = (
        F.mse_loss(Gp[off], Gt[off])
        + 1.5 * (Gp[off].mean() - Gt[off].mean()) ** 2
        + 2.0 * ((pf @ (-u_unit)).mean() - (yf @ (-u_unit)).mean()) ** 2
    )
    return l_sub, float(nce_weight) * l_nce, float(iso_weight) * l_iso
