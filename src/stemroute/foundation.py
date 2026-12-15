"""Multi-Atlas Pluripotent & Cross-Lineage Perturbation Foundation Modules (StemRoute-Foundation).

Implements clean, version-free PyTorch and NumPy building blocks for scaling StemRoute
across multi-atlas human pluripotent (hiPSC) and somatic perturbation repositories:
  - pluripotent_svd_impute_unitz         : Empirical human pluripotent SVD manifold
                                           denoising and missing-gene imputation for
                                           partial-gene Perturb-seq screens.
  - PanCellFoundationTranslator          : Two-tier pluripotent/somatic cross-channel
                                           perturbation translator with target-adaptive
                                           channel attention, cross-donor pluripotent
                                           SNR gating, and train-fold `train_gene_scale`
                                           variance-unified projection into H1 hESC space.
  - CrossLineageGeneProgramTransformer   : Pre-LN multi-head Transformer over pluripotent
                                           SVD gene-program tokens across perturbation
                                           channels with dual conserved/native skip attention.
  - conservation_routed_foundation_fuse  : Gene-wise conservation-routed, abstention-aware
                                           norm-preserving fusion across orthogonal
                                           StemRoute-Foundation branches.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def pluripotent_svd_impute_unitz(
    z_raw: np.ndarray,
    cov: np.ndarray,
    meas: np.ndarray,
    v_plur: np.ndarray,
    alpha: float = 0.55,
    reg: float = 1e-2,
) -> tuple[np.ndarray, np.ndarray]:
    """Project a partial-gene perturbation matrix onto an empirical pluripotent SVD basis.

    For measured genes, blends the raw Unit-Z perturbation signal with its low-rank
    pluripotent manifold reconstruction (denoising shallow screens). For unmeasured genes
    in partial-gene screens, imputes missing coordinates via ridge regression onto the
    measured subset of ``v_plur``.

    Args:
        z_raw: Perturbation matrix of shape ``(n_targets, n_genes)`` in Unit-Z units.
        cov: Binary target coverage vector of shape ``(n_targets,)``.
        meas: Binary gene-measurement mask of shape ``(n_genes,)``.
        v_plur: Orthonormal pluripotent gene-program basis of shape ``(n_genes, k_prog)``.
        alpha: Blending weight on the manifold reconstruction for measured genes.
        reg: Ridge penalty for solving the partial-gene SVD projection.

    Returns:
        Tuple ``(z_imputed, full_meas_mask)`` where ``z_imputed`` has shape
        ``(n_targets, n_genes)`` and ``full_meas_mask`` is all-ones ``(n_genes,)``
        whenever the screen covers at least ``k_prog`` measured genes.
    """
    z_out = np.asarray(z_raw, dtype=np.float32).copy()
    meas_b = np.asarray(meas, dtype=np.float32) > 0.5
    cov_b = np.asarray(cov, dtype=np.float32) > 0.5
    k_prog = v_plur.shape[1]

    if int(meas_b.sum()) < max(k_prog, 16) or not np.any(cov_b):
        return z_out, meas_b.astype(np.float32)

    v_full = np.asarray(v_plur, dtype=np.float64)
    v_obs = v_full[meas_b]
    gram = v_obs.T @ v_obs + reg * np.eye(k_prog, dtype=np.float64)
    proj = np.linalg.solve(gram, v_obs.T)  # (k_prog, n_obs)

    obs_vals = z_out[cov_b][:, meas_b].astype(np.float64)
    recon = ((obs_vals @ proj.T) @ v_full.T).astype(np.float32)

    z_merged = np.zeros_like(z_out)
    z_sub = z_out[cov_b].copy()
    z_sub[:, meas_b] = (1.0 - alpha) * z_sub[:, meas_b] + alpha * recon[:, meas_b]
    z_sub[:, ~meas_b] = recon[:, ~meas_b]
    z_merged[cov_b] = z_sub

    # Re-normalize non-zero rows to Unit-Z scale to match full-gene screens.
    std = np.std(z_merged[cov_b], axis=0, keepdims=True)
    ok = std[0] > 1e-6
    z_merged[np.ix_(cov_b, ok)] /= std[:, ok]
    return z_merged, np.ones(z_out.shape[1], dtype=np.float32)


class PanCellFoundationTranslator(nn.Module):
    """Two-tier pluripotent and somatic cross-channel perturbation translator.

    Integrates ``n_plur`` human pluripotent (hiPSC) channels and ``n_ch - n_plur``
    somatic Perturb-seq channels in variance-unified Unit-Z space via target-adaptive
    cross-channel reliability attention, per-gene cross-donor pluripotent SNR gating,
    observability-grounded conservation routing, and H1 ChIP-seq 1-hop residual decoding.
    """

    def __init__(
        self,
        n_genes: int,
        n_ch: int,
        n_plur: int,
        d_stat: int,
        d_pot: int,
        d_lat: int = 320,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        if not (1 <= n_plur < n_ch):
            raise ValueError(f"Expected 1 <= n_plur < n_ch, got n_plur={n_plur}, n_ch={n_ch}")

        self.n_genes = n_genes
        self.n_ch = n_ch
        self.n_plur = n_plur
        self.n_som = n_ch - n_plur

        self.plur_w_cons = nn.Parameter(torch.full((n_plur,), 0.85))
        self.plur_w_nat = nn.Parameter(torch.full((n_plur,), 1.00))
        self.som_w_cons = nn.Parameter(torch.full((self.n_som,), 0.55))
        self.som_w_nat = nn.Parameter(torch.full((self.n_som,), 0.30))

        self.plur_dir_s = nn.Parameter(torch.full((n_plur,), 0.28))
        self.som_dir_s = nn.Parameter(torch.full((self.n_som,), 0.15))
        self.plur_nbr_s = nn.Parameter(torch.full((n_plur,), 0.05))
        self.som_nbr_s = nn.Parameter(torch.full((self.n_som,), 0.025))
        self.h1_chip_s = nn.Parameter(torch.tensor(0.06))

        self.ch_attn_net = nn.Sequential(
            nn.Linear(d_pot + n_ch * 2, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Dropout(0.20),
            nn.Linear(128, n_ch),
        )
        nn.init.zeros_(self.ch_attn_net[-1].weight)
        nn.init.zeros_(self.ch_attn_net[-1].bias)

        self.plur_enc = nn.Sequential(
            nn.Linear(n_genes, d_lat), nn.LayerNorm(d_lat), nn.SiLU(), nn.Dropout(dropout)
        )
        self.som_enc = nn.Sequential(
            nn.Linear(n_genes, d_lat), nn.LayerNorm(d_lat), nn.SiLU(), nn.Dropout(dropout)
        )
        self.nbr_enc = nn.Sequential(
            nn.Linear(n_genes, d_lat // 2), nn.LayerNorm(d_lat // 2), nn.SiLU(), nn.Dropout(dropout)
        )
        self.stat_enc = nn.Sequential(
            nn.Linear(d_stat, d_lat), nn.LayerNorm(d_lat), nn.SiLU(), nn.Dropout(dropout)
        )
        self.cell_emb = nn.Embedding(n_ch + 1, d_lat // 2)

        self.fusion = nn.Sequential(
            nn.Linear(d_lat * 4, d_lat * 2),
            nn.LayerNorm(d_lat * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_lat * 2, d_lat),
            nn.LayerNorm(d_lat),
            nn.SiLU(),
        )
        self.gene_dec_z = nn.Linear(d_lat, n_genes)
        self.plur_gate_head = nn.Linear(d_lat, n_genes)
        self.cons_gate_head = nn.Linear(d_lat, n_genes)
        self.h1_log_scale_res = nn.Parameter(torch.zeros(n_genes))

        self.mag_head = nn.Sequential(
            nn.Linear(d_lat + d_pot + n_ch * 2, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Dropout(0.20),
            nn.Linear(128, 1),
        )
        nn.init.zeros_(self.mag_head[-1].weight)
        nn.init.zeros_(self.mag_head[-1].bias)

    def forward_z(
        self,
        z_dir: torch.Tensor,
        z_nbr: torch.Tensor,
        cov: torch.Tensor,
        meas: torch.Tensor,
        x_stat: torch.Tensor,
        x_pot: torch.Tensor,
        cell_id: torch.Tensor,
        chip_1hop: torch.Tensor,
        lam_prior: torch.Tensor,
        snr_prior: torch.Tensor,
    ) -> torch.Tensor:
        """Predict target perturbation response in variance-unified Unit-Z space."""
        zd = 6.5 * torch.tanh(z_dir / 6.5)
        zn = 6.5 * torch.tanh(z_nbr / 6.5)
        avail = cov.unsqueeze(-1) * meas.unsqueeze(0)

        k_top = min(30, zd.shape[-1])
        ch_rms = torch.sqrt(((zd * avail) ** 2).sum(dim=-1) / avail.sum(dim=-1).clamp_min(1.0) + 1e-8)
        ch_top = torch.topk((zd * avail).abs(), k=k_top, dim=-1).values.mean(dim=-1)
        pot_in = torch.cat([x_pot, ch_rms, ch_top], dim=-1)

        # Target-adaptive cross-channel reliability multiplier in [0.45, 1.85].
        ch_gate = 0.45 + 1.40 * torch.sigmoid(self.ch_attn_net(pot_in))
        gp_ch = ch_gate[:, : self.n_plur].unsqueeze(-1)
        gs_ch = ch_gate[:, self.n_plur :].unsqueeze(-1)

        av_p, av_s = avail[:, : self.n_plur], avail[:, self.n_plur :]
        ms_p, ms_s = meas[: self.n_plur].unsqueeze(0), meas[self.n_plur :].unsqueeze(0)
        zd_p, zd_s = zd[:, : self.n_plur], zd[:, self.n_plur :]
        zn_p, zn_s = zn[:, : self.n_plur], zn[:, self.n_plur :]

        lam_u = lam_prior.view(1, 1, -1)
        wp_c = (
            F.softplus(self.plur_w_cons).view(1, self.n_plur, 1) * lam_u
            + F.softplus(self.plur_w_nat).view(1, self.n_plur, 1) * (1.0 - lam_u)
        ) * gp_ch
        ws_c = (
            F.softplus(self.som_w_cons).view(1, self.n_som, 1) * lam_u
            + F.softplus(self.som_w_nat).view(1, self.n_som, 1) * (1.0 - lam_u)
        ) * gs_ch

        wp, ws = wp_c * av_p, ws_c * av_s
        plur_agg = (zd_p * wp).sum(dim=1) / wp.sum(dim=1).clamp_min(0.25)
        som_agg = (zd_s * ws).sum(dim=1) / ws.sum(dim=1).clamp_min(0.25)
        wpn, wsn = wp_c * ms_p, ws_c * ms_s
        nbr_agg = (
            0.65 * ((zn_p * wpn).sum(dim=1) / wpn.sum(dim=1).clamp_min(0.25))
            + 0.35 * ((zn_s * wsn).sum(dim=1) / wsn.sum(dim=1).clamp_min(0.25))
        )

        den_p = av_p.sum(dim=1).clamp_min(1.0).pow(0.82)
        den_s = av_s.sum(dim=1).clamp_min(1.0).pow(0.82)
        skip_plur = (
            zd_p * (F.softplus(self.plur_dir_s).view(1, self.n_plur, 1) * gp_ch * av_p)
        ).sum(dim=1) / den_p
        skip_som = (
            zd_s * (F.softplus(self.som_dir_s).view(1, self.n_som, 1) * gs_ch * av_s)
        ).sum(dim=1) / den_s
        skip_nbr = (
            (zn_p * (F.softplus(self.plur_nbr_s).view(1, self.n_plur, 1) * ms_p)).sum(dim=1)
            / ms_p.sum(dim=1).clamp_min(1.0)
            + (zn_s * (F.softplus(self.som_nbr_s).view(1, self.n_som, 1) * ms_s)).sum(dim=1)
            / ms_s.sum(dim=1).clamp_min(1.0)
        )

        h = self.fusion(
            torch.cat(
                [
                    self.plur_enc(plur_agg),
                    self.som_enc(som_agg),
                    self.nbr_enc(nbr_agg),
                    self.stat_enc(x_stat),
                    self.cell_emb(cell_id),
                ],
                dim=-1,
            )
        )
        d_trans_z = self.gene_dec_z(h)
        has_p = (av_p.sum(dim=1) > 0.25).float()
        has_s = (av_s.sum(dim=1) > 0.25).float()
        has_any = ((av_p.sum(dim=1) + av_s.sum(dim=1)) > 0.25).float()

        g_plur = torch.sigmoid(0.95 + 0.60 * snr_prior.unsqueeze(0) + 0.50 * self.plur_gate_head(h)) * has_p
        g_cons = torch.sigmoid(
            torch.logit(lam_prior.clamp(0.05, 0.95)).unsqueeze(0) + 0.50 * self.cons_gate_head(h)
        )
        dir_skip = g_plur * skip_plur + (1.0 - 0.35 * g_plur) * (g_cons * has_s) * skip_som

        is_h1 = (cell_id == self.n_ch).float().unsqueeze(-1)
        d_chip = is_h1 * (1.0 - g_cons) * (self.h1_chip_s * chip_1hop)

        m_scale = 0.48 + 1.65 * torch.sigmoid(self.mag_head(torch.cat([h, pot_in], dim=-1)))
        return m_scale * (
            dir_skip
            + (1.0 - 0.40 * has_any) * d_trans_z
            + (0.50 + 0.50 * (1.0 - has_any)) * skip_nbr
            + d_chip
        )

    def forward_h1(
        self,
        z_dir: torch.Tensor,
        z_nbr: torch.Tensor,
        cov: torch.Tensor,
        meas: torch.Tensor,
        x_stat: torch.Tensor,
        x_pot: torch.Tensor,
        chip_1hop: torch.Tensor,
        lam_prior: torch.Tensor,
        snr_prior: torch.Tensor,
        train_gene_scale: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict H1 hESC log1p perturbation delta and underlying Unit-Z shift."""
        cid = torch.full((len(z_dir),), self.n_ch, dtype=torch.long, device=z_dir.device)
        z_out = self.forward_z(
            z_dir, z_nbr, cov, meas, x_stat, x_pot, cid, chip_1hop, lam_prior, snr_prior
        )
        g_scale = train_gene_scale.unsqueeze(0) * torch.exp(
            self.h1_log_scale_res.clamp(-0.30, 0.30)
        ).unsqueeze(0)
        return z_out * g_scale, z_out


class CrossLineageGeneProgramTransformer(nn.Module):
    """Pre-LN multi-head cross-lineage Transformer over pluripotent gene-program tokens.

    Each perturbation channel is tokenized by projecting its direct and neighbor Unit-Z
    response profiles onto an empirical pluripotent SVD basis ``v_plur`` alongside channel
    coverage and amplitude summaries. Self-attention exchanges cross-atlas consistency
    information between a target CLS token and all perturbation channels, outputting both
    per-channel conserved/native attention weights and low-rank + residual gene deltas.
    """

    def __init__(
        self,
        n_genes: int,
        n_ch: int,
        d_stat: int,
        d_pot: int,
        v_plur: torch.Tensor,
        d_model: int = 256,
        n_heads: int = 8,
        n_layers: int = 4,
        dropout: float = 0.28,
    ) -> None:
        super().__init__()
        if v_plur.shape[0] != n_genes:
            raise ValueError(f"Expected v_plur first dim == n_genes ({n_genes}), got {tuple(v_plur.shape)}")

        self.n_genes = n_genes
        self.n_ch = n_ch
        self.n_prog = v_plur.shape[1]
        self.register_buffer("v_plur", v_plur.detach().clone().float())

        self.ch_emb = nn.Embedding(n_ch + 2, d_model)
        self.tgt_cell_emb = nn.Embedding(n_ch + 1, d_model)
        self.prog_proj = nn.Sequential(
            nn.Linear(self.n_prog * 2 + 3, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.stat_proj = nn.Sequential(
            nn.Linear(d_stat + d_pot, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            enc_layer, num_layers=n_layers, enable_nested_tensor=False
        )
        self.norm_out = nn.LayerNorm(d_model)

        self.prog_dec = nn.Linear(d_model, self.n_prog)
        self.res_gene_dec = nn.Linear(d_model, n_genes)
        self.ch_attn_out = nn.Linear(d_model, 2)
        self.nbr_attn_out = nn.Linear(d_model, 1)
        self.mag_head = nn.Sequential(
            nn.Linear(d_model + d_pot, 96),
            nn.LayerNorm(96),
            nn.SiLU(),
            nn.Linear(96, 1),
        )
        nn.init.zeros_(self.mag_head[-1].weight)
        nn.init.zeros_(self.mag_head[-1].bias)

        self.h1_log_scale_res = nn.Parameter(torch.zeros(n_genes))
        self.skip_scale = nn.Parameter(torch.tensor(0.55))
        self.prog_scale = nn.Parameter(torch.tensor(0.45))
        self.nbr_scale = nn.Parameter(torch.tensor(0.15))
        self.h1_chip_s = nn.Parameter(torch.tensor(0.06))

    def forward_z(
        self,
        z_dir: torch.Tensor,
        z_nbr: torch.Tensor,
        cov: torch.Tensor,
        meas: torch.Tensor,
        x_stat: torch.Tensor,
        x_pot: torch.Tensor,
        cell_id: torch.Tensor,
        chip_1hop: torch.Tensor,
        lam_prior: torch.Tensor,
    ) -> torch.Tensor:
        """Predict target perturbation response in Unit-Z space via cross-channel attention."""
        bsz = len(z_dir)
        zd = 6.5 * torch.tanh(z_dir / 6.5)
        zn = 6.5 * torch.tanh(z_nbr / 6.5)
        avail = cov.unsqueeze(-1) * meas.unsqueeze(0)

        p_dir = torch.matmul(zd * avail, self.v_plur)
        p_nbr = torch.matmul(zn * meas.unsqueeze(0), self.v_plur)
        k_top = min(30, zd.shape[-1])
        ch_rms = torch.sqrt(((zd * avail) ** 2).sum(dim=-1) / avail.sum(dim=-1).clamp_min(1.0) + 1e-8)
        ch_top = torch.topk((zd * avail).abs(), k=k_top, dim=-1).values.mean(dim=-1)
        tok_in = torch.cat(
            [p_dir, p_nbr, cov.unsqueeze(-1), ch_rms.unsqueeze(-1), ch_top.unsqueeze(-1)],
            dim=-1,
        )

        ch_ids = torch.arange(self.n_ch, device=z_dir.device).unsqueeze(0).expand(bsz, -1)
        ch_toks = self.prog_proj(tok_in) + self.ch_emb(ch_ids)
        cls_tok = (
            self.stat_proj(torch.cat([x_stat, x_pot], dim=-1)) + self.tgt_cell_emb(cell_id)
        ).unsqueeze(1)
        out = self.norm_out(self.transformer(torch.cat([cls_tok, ch_toks], dim=1)))
        h_cls, h_chs = out[:, 0, :], out[:, 1:, :]

        w_l = self.ch_attn_out(h_chs)
        w_c = F.softplus(w_l[:, :, 0]).unsqueeze(-1) * avail
        w_n = F.softplus(w_l[:, :, 1]).unsqueeze(-1) * avail
        lam = lam_prior.unsqueeze(0)
        z_skip = (
            lam * ((zd * w_c).sum(dim=1) / (w_c.sum(dim=1) + 0.6))
            + (1.0 - lam) * ((zd * w_n).sum(dim=1) / (w_n.sum(dim=1) + 0.6))
        )

        wn = F.softplus(self.nbr_attn_out(h_chs)) * meas.unsqueeze(0)
        z_nb = (zn * wn).sum(dim=1) / wn.sum(dim=1).clamp_min(0.3)

        z_prog = torch.matmul(self.prog_dec(h_cls), self.v_plur.T)
        z_res = self.res_gene_dec(h_cls)
        is_h1 = (cell_id == self.n_ch).float().unsqueeze(-1)
        d_chip = is_h1 * (1.0 - lam) * (self.h1_chip_s * chip_1hop)

        m_sc = 0.55 + 1.35 * torch.sigmoid(self.mag_head(torch.cat([h_cls, x_pot], dim=-1)))
        return m_sc * (
            F.softplus(self.skip_scale) * z_skip
            + F.softplus(self.prog_scale) * z_prog
            + F.softplus(self.nbr_scale) * z_nb
            + 0.35 * z_res
            + d_chip
        )

    def forward_h1(
        self,
        z_dir: torch.Tensor,
        z_nbr: torch.Tensor,
        cov: torch.Tensor,
        meas: torch.Tensor,
        x_stat: torch.Tensor,
        x_pot: torch.Tensor,
        chip_1hop: torch.Tensor,
        lam_prior: torch.Tensor,
        train_gene_scale: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict H1 hESC log1p perturbation delta and underlying Unit-Z shift."""
        cid = torch.full((len(z_dir),), self.n_ch, dtype=torch.long, device=z_dir.device)
        z_out = self.forward_z(
            z_dir, z_nbr, cov, meas, x_stat, x_pot, cid, chip_1hop, lam_prior
        )
        g_scale = train_gene_scale.unsqueeze(0) * torch.exp(
            self.h1_log_scale_res.clamp(-0.30, 0.30)
        ).unsqueeze(0)
        return z_out * g_scale, z_out


def conservation_routed_foundation_fuse(
    delta_translator: np.ndarray,
    delta_gpt: np.ndarray,
    delta_cgt: np.ndarray,
    delta_core: np.ndarray,
    delta_metric: np.ndarray,
    lambda_g: np.ndarray,
    cons_weights: tuple[float, float, float, float] = (0.40, 0.35, 0.10, 0.15),
    nat_weights: tuple[float, float, float, float] = (0.30, 0.45, 0.10, 0.15),
    metric_weight: float = 0.14,
) -> np.ndarray:
    """Gene-wise conservation-routed, abstention-aware fusion for StemRoute-Foundation.

    Combines four orthogonal model families (``PanCellFoundationTranslator``,
    64-program and 128-program ``CrossLineageGeneProgramTransformer``, and multi-atlas
    ``StemRoute-Core``) using per-gene conservation weights ``lambda_g``, then applies
    abstention-aware norm-preserving residual blending with the pairwise metric branch.
    """
    lam_w = np.clip((np.asarray(lambda_g, dtype=np.float64) - 0.15) / 0.70, 0.0, 1.0)[None, :]
    wc0, wc1, wc2, wc3 = cons_weights
    wn0, wn1, wn2, wn3 = nat_weights
    d_base = (
        (lam_w * wc0 + (1.0 - lam_w) * wn0) * delta_translator
        + (lam_w * wc1 + (1.0 - lam_w) * wn1) * delta_gpt
        + (lam_w * wc2 + (1.0 - lam_w) * wn2) * delta_cgt
        + (lam_w * wc3 + (1.0 - lam_w) * wn3) * delta_core
    )
    d_dir = d_base + metric_weight * delta_metric
    n_base = np.linalg.norm(d_base, axis=1, keepdims=True)
    n_dir = np.maximum(np.linalg.norm(d_dir, axis=1, keepdims=True), 1e-8)
    return d_dir * (np.maximum(n_base, n_dir * 0.96) / n_dir)
