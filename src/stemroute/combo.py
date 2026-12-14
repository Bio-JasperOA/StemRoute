"""Combinatorial Perturbation Set-Attention (StemRoute-Combo) & Full-Genome Decoder.

Implements:
  1. StemRouteComboNet : Permutation-invariant set-attention encoder for single and
     multi-gene combinatorial perturbations {p_1, p_2, ...} with explicit symmetric
     nonlinear epistasis interaction head (zero interaction residual for singlets!).
  2. FullGenomeDecoder : Low-rank + sparse-residual decoder projecting 2,500-gene core
     perturbation shifts to the full 18,080-gene human H1 transcriptome with fast inference.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class StemRouteComboNet(nn.Module):
    """Permutation-invariant combinatorial perturbation predictor with explicit epistasis head.

    For single perturbation {p1}:
        y_hat = b + f_single(h_p1)
    For double perturbation {p1, p2}:
        y_hat = b + f_single(h_p1) + f_single(h_p2) + f_epistasis(SetAttn(h_p1, h_p2), h_p1 * h_p2)
    """

    def __init__(
        self,
        gene_feat_dim: int,
        n_genes: int,
        d_model: int = 192,
        n_heads: int = 4,
        dropout: float = 0.16,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_genes = n_genes
        self.gene_enc = nn.Sequential(
            nn.Linear(gene_feat_dim, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
        )
        # Single-perturbation response decoder
        self.single_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, n_genes),
        )
        # Permutation-invariant cross-perturbation self-attention for epistasis
        self.set_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.set_norm = nn.LayerNorm(d_model)
        # Symmetric interaction combiner: [mean(attn_toks), h1 * h2, |h1 - h2|] -> epistasis delta
        self.epi_head = nn.Sequential(
            nn.Linear(d_model * 3, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, n_genes),
        )
        nn.init.zeros_(self.epi_head[-1].weight)
        nn.init.zeros_(self.epi_head[-1].bias)
        self.epi_scale = nn.Parameter(torch.tensor(0.35, dtype=torch.float32))

    def forward(
        self,
        x_p1: torch.Tensor,
        x_p2: Optional[torch.Tensor] = None,
        is_combo: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass supporting mixed batches of singlets (is_combo=0) and doubles (is_combo=1)."""
        h1 = self.gene_enc(x_p1)
        d1 = self.single_head(h1)

        if x_p2 is None:
            zero_epi = torch.zeros_like(d1)
            return d1, d1, zero_epi

        h2 = self.gene_enc(x_p2)
        d2 = self.single_head(h2)
        if is_combo is None:
            is_combo = torch.ones(x_p1.shape[0], device=x_p1.device, dtype=x_p1.dtype)
        m = is_combo.unsqueeze(-1)  # (B, 1)

        d_add = d1 + m * d2

        # Strictly permutation-invariant symmetric epistasis features
        pair_toks = torch.stack([h1, h2], dim=1)  # (B, 2, D)
        att_out, _ = self.set_attn(pair_toks, pair_toks, pair_toks, need_weights=False)
        att_sym = self.set_norm(pair_toks + att_out).mean(dim=1)  # symmetric mean
        prod_sym = h1 * h2  # symmetric Hadamard product
        diff_sym = torch.abs(h1 - h2)  # symmetric L1 distance
        epi_raw = self.epi_head(torch.cat([att_sym, prod_sym, diff_sym], dim=-1))
        d_epi = m * self.epi_scale.clamp(-1.5, 1.5) * epi_raw
        return d_add + d_epi, d_add, d_epi


class FullGenomeDecoder(nn.Module):
    """Scalable low-rank + nonlinear bottleneck decoder: 2,500 core genes -> 18,080 full genome."""

    def __init__(self, n_core: int = 2500, n_full: int = 18080, rank: int = 128, dropout: float = 0.10):
        super().__init__()
        self.n_core = n_core
        self.n_full = n_full
        self.rank = rank
        self.enc = nn.Linear(n_core, rank, bias=False)
        self.dec = nn.Linear(rank, n_full, bias=True)
        self.nl = nn.Sequential(
            nn.LayerNorm(rank),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(rank, rank),
            nn.SiLU(),
        )
        self.nl_scale = nn.Parameter(torch.tensor(0.15, dtype=torch.float32))

    def forward(self, delta_core: torch.Tensor) -> torch.Tensor:
        z = self.enc(delta_core)
        z_ref = z + self.nl_scale * self.nl(z)
        return self.dec(z_ref)
