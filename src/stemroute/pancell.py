"""Pan-Cell Variance-Unified Cross-Lineage Translator & Dual-Subspace Pairwise Metric Attention.

Implements the clean, version-free PyTorch modules for:
  - PanCellUnitZTranslator : Five-lineage perturbation translator operating in exact
    per-gene Unit-Z space with exact per-gene measured-column availability masking,
    leave-self-out cross-lineage neighbor denoising, and train-fold `train_gene_scale`
    variance mapping back into H1 hESC log1p expression space.
  - PairwiseMetricNet : Residual nonlinear pairwise biological similarity learner
    pretrained on cross-lineage somatic pairs and fine-tuned separately on conserved
    and H1-native gene subspaces.
  - abstention_aware_conservation_fuse : Conservation-routed norm-preserving fusion
    that prevents an abstaining metric-attention branch from shrinking strong conserved
    perturbation amplitudes.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class PanCellUnitZTranslator(nn.Module):
    """Variance-unified five-lineage cross-cell perturbation translator.

    Operates strictly in per-gene Unit-Z space across somatic lineages
    (K562, RPE1, Jurkat, HepG2) and maps into H1 hESC log1p expression deltas via
    train-fold `train_gene_scale` (eliminating cross-platform per-gene variance mismatch).
    """

    def __init__(
        self,
        n_genes: int,
        static_dim: int,
        d_lat: int = 192,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.n_genes = n_genes
        self.line_gene_w = nn.Parameter(torch.full((4, n_genes), 0.25))
        self.nbr_gene_w = nn.Parameter(torch.full((4, n_genes), 0.25))
        self.dir_scale_z = nn.Parameter(torch.tensor([0.14, 0.18, 0.22, 0.25]))
        self.nbr_scale_z = nn.Parameter(torch.tensor([0.05, 0.05, 0.04, 0.04]))
        self.h1_chip_scale_z = nn.Parameter(torch.tensor(0.08))

        self.som_enc = nn.Sequential(
            nn.Linear(n_genes, d_lat),
            nn.LayerNorm(d_lat),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.nbr_enc = nn.Sequential(
            nn.Linear(n_genes, d_lat // 2),
            nn.LayerNorm(d_lat // 2),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.stat_enc = nn.Sequential(
            nn.Linear(static_dim, d_lat),
            nn.LayerNorm(d_lat),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.cell_emb = nn.Embedding(5, d_lat // 2)
        in_f = d_lat + d_lat // 2 + d_lat + d_lat // 2
        self.fusion = nn.Sequential(
            nn.Linear(in_f, d_lat * 2),
            nn.LayerNorm(d_lat * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_lat * 2, d_lat),
            nn.LayerNorm(d_lat),
            nn.SiLU(),
        )
        self.gene_dec_z = nn.Linear(d_lat, n_genes)
        self.cons_gate_head = nn.Linear(d_lat, n_genes)
        self.h1_log_scale_res = nn.Parameter(torch.zeros(n_genes))
        self.mag_head = nn.Sequential(
            nn.Linear(d_lat + 12, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )
        nn.init.zeros_(self.mag_head[-1].weight)
        nn.init.zeros_(self.mag_head[-1].bias)

    def forward_z(
        self,
        som_z_8: torch.Tensor,
        cov_4: torch.Tensor,
        meas_4: torch.Tensor,
        x_stat: torch.Tensor,
        cell_id: torch.Tensor,
        chip_1hop: torch.Tensor,
        lam_prior: torch.Tensor,
    ) -> torch.Tensor:
        """Predict perturbation shift in exact per-gene Unit-Z space."""
        sz = 6.0 * torch.tanh(som_z_8 / 6.0)
        sz_d, sz_n = sz[:, :4], sz[:, 4:]

        # Exact per-(target, gene) availability denominator prevents partial-measurement zero dilution.
        avail_d = cov_4.unsqueeze(-1) * meas_4.unsqueeze(0)
        denom_d = avail_d.sum(dim=1).clamp_min(1.0)
        denom_n = meas_4.sum(dim=0, keepdim=True).clamp_min(1.0)

        w_d = F.softplus(self.line_gene_w).unsqueeze(0) * avail_d
        som_dir_agg = (sz_d * w_d).sum(dim=1) / w_d.sum(dim=1).clamp_min(0.25)
        w_n = F.softplus(self.nbr_gene_w).unsqueeze(0) * meas_4.unsqueeze(0)
        som_nbr_agg = (sz_n * w_n).sum(dim=1) / w_n.sum(dim=1).clamp_min(0.25)

        dir_vec_z = (sz_d * (self.dir_scale_z.view(1, 4, 1) * avail_d)).sum(dim=1) / denom_d
        nbr_vec_z = (sz_n * (self.nbr_scale_z.view(1, 4, 1) * meas_4.unsqueeze(0))).sum(dim=1) / denom_n
        skip_z = dir_vec_z + nbr_vec_z

        h = self.fusion(
            torch.cat(
                [
                    self.som_enc(som_dir_agg),
                    self.nbr_enc(som_nbr_agg),
                    self.stat_enc(x_stat),
                    self.cell_emb(cell_id),
                ],
                dim=-1,
            )
        )
        d_trans_z = self.gene_dec_z(h)
        g_cons = torch.sigmoid(
            torch.logit(lam_prior.clamp(0.05, 0.95)).unsqueeze(0) + 0.60 * self.cons_gate_head(h)
        )
        is_h1 = (cell_id == 4).float().unsqueeze(-1)
        d_chip_z = is_h1 * (1.0 - g_cons) * (self.h1_chip_scale_z * chip_1hop)

        k_top = min(30, sz_d.shape[-1])
        l_rms = torch.sqrt(((sz_d * avail_d) ** 2).sum(dim=-1) / avail_d.sum(dim=-1).clamp_min(1.0) + 1e-8)
        l_top = torch.topk((sz_d * avail_d).abs(), k=k_top, dim=-1).values.mean(dim=-1)
        n_rms = torch.sqrt((sz_n ** 2).mean(dim=-1) + 1e-8)
        m_scale = 0.50 + 1.55 * torch.sigmoid(self.mag_head(torch.cat([h, l_rms, l_top, n_rms], dim=-1)))

        has_dir = (avail_d.sum(dim=1) > 0.5).float()
        eff_g = g_cons * has_dir
        return m_scale * (
            eff_g * skip_z
            + (1.0 - 0.45 * eff_g) * d_trans_z
            + (1.0 - has_dir) * 0.5 * nbr_vec_z
            + d_chip_z
        )

    def forward_h1(
        self,
        som_z_8: torch.Tensor,
        cov_4: torch.Tensor,
        meas_4: torch.Tensor,
        x_stat: torch.Tensor,
        chip_1hop: torch.Tensor,
        lam_prior: torch.Tensor,
        train_gene_scale: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict H1 hESC log1p delta and underlying Unit-Z shift."""
        cid = torch.full((len(som_z_8),), 4, dtype=torch.long, device=som_z_8.device)
        z_out = self.forward_z(som_z_8, cov_4, meas_4, x_stat, cid, chip_1hop, lam_prior)
        g_scale = train_gene_scale.unsqueeze(0) * torch.exp(self.h1_log_scale_res.clamp(-0.35, 0.35)).unsqueeze(0)
        return z_out * g_scale, z_out


class PairwiseMetricNet(nn.Module):
    """Residual nonlinear pairwise biological similarity learner."""

    def __init__(self, in_dim: int, hidden: int = 128, dropout: float = 0.25) -> None:
        super().__init__()
        self.lin_skip = nn.Linear(in_dim, 1)
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.LayerNorm(hidden // 2),
            nn.SiLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(hidden // 2, 1),
        )
        nn.init.normal_(self.net[-1].weight, std=1e-3)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (self.lin_skip(x) + self.net(x)).squeeze(-1)


def abstention_aware_conservation_fuse(
    delta_core_orig: np.ndarray,
    delta_core_unitz: np.ndarray,
    delta_pancell: np.ndarray,
    delta_metric: np.ndarray,
    lambda_g: np.ndarray,
    cons_weights: tuple[float, float, float] = (0.46, 0.28, 0.26),
    stem_weights: tuple[float, float, float] = (0.70, 0.16, 0.14),
    metric_weight: float = 0.14,
) -> np.ndarray:
    """Conservation-routed, abstention-aware norm-preserving fusion of StemRoute branches."""
    lam_w = np.clip((lambda_g.astype(np.float64) - 0.20) / 0.65, 0.0, 1.0)[None, :]
    wc_o, wc_u, wc_p = cons_weights
    ws_o, ws_u, ws_p = stem_weights
    d_base = (
        (lam_w * wc_o + (1.0 - lam_w) * ws_o) * delta_core_orig
        + (lam_w * wc_u + (1.0 - lam_w) * ws_u) * delta_core_unitz
        + (lam_w * wc_p + (1.0 - lam_w) * ws_p) * delta_pancell
    )
    d_dir = d_base + metric_weight * delta_metric
    n_base = np.linalg.norm(d_base, axis=1, keepdims=True)
    n_dir = np.maximum(np.linalg.norm(d_dir, axis=1, keepdims=True), 1e-8)
    return d_dir * (np.maximum(n_base, n_dir * 0.96) / n_dir)
