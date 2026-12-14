"""Unit tests verifying core mathematical invariants of StemRoute & StemRoute-Flow."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from stemroute import (
    FullGenomeDecoder,
    StemRouteComboNet,
    StemRouteE2E,
    StemRouteFlowOT,
    compute_train_vcyc_basis,
    sinkhorn_ot_match,
)


def test_train_vcyc_basis_orthonormal():
    rng = np.random.default_rng(7)
    y_tr = rng.normal(0, 0.1, size=(40, 200)).astype(np.float32)
    t_idx = np.arange(40, dtype=np.int64)
    b_tr, v_cyc = compute_train_vcyc_basis(y_tr, t_idx, k_start=2, k_end=6)
    assert b_tr.shape == (200,)
    assert v_cyc.shape == (200, 4)
    gram = v_cyc.T @ v_cyc
    assert np.allclose(gram, np.eye(4), atol=1e-4)


def test_stemroute_e2e_forward_and_uncertainty():
    torch.manual_seed(0)
    n_g = 128
    b_tr = torch.zeros(n_g)
    v_cyc = torch.linalg.qr(torch.randn(n_g, 4))[0]
    cold_dims = {"esm2": 16, "alphagenome": 16, "depmap": 12}
    net = StemRouteE2E(
        cons_feat_dim=32, cold_mod_dims=cold_dims, gene_cons_dim=8,
        n_genes=n_g, b_train=b_tr, v_cyc=v_cyc, d_model=64, n_heads=4,
    )
    B = 6
    out = net(
        x_cons=torch.randn(B, 32),
        cold_mods={k: torch.randn(B, d) for k, d in cold_dims.items()},
        anchor_cons=torch.randn(B, n_g) * 0.05,
        anchor_nat=torch.randn(B, n_g) * 0.05,
        cov_flag=torch.tensor([1., 1., 0., 0., 1., 0.]),
        gene_cons_feats=torch.randn(n_g, 8),
        prior_logit=torch.zeros(n_g),
    )
    assert out["pred"].shape == (B, n_g)
    assert out["u_epistemic"].shape == (B,)
    assert out["u_aleatoric"].shape == (B,)
    assert torch.all(out["u_epistemic"] >= 0)
    assert torch.all((out["lambda_g"] > 0) & (out["lambda_g"] < 1))


def test_stemroute_flow_ot_and_sinkhorn():
    torch.manual_seed(0)
    u_plur = torch.randn(64)
    flow = StemRouteFlowOT(u_plur_hat=u_plur, z_dim=64, state_dim=4, cond_dim=192)
    z0 = torch.randn(32, 64)
    z1 = torch.randn(32, 64) + 0.5
    perm = sinkhorn_ot_match(z0, z1, eps=0.25, n_iters=10)
    assert perm.shape == (32,)
    s0 = torch.randn(32, 4)
    zp = flow.integrate(z0, s0, torch.randn(64) * 0.1, torch.randn(192), n_steps=4)
    assert zp.shape == (32, 64)
    assert torch.isfinite(zp).all()


def test_stemroute_combo_strict_permutation_invariance():
    torch.manual_seed(0)
    net = StemRouteComboNet(gene_feat_dim=32, n_genes=100, d_model=64, n_heads=4)
    net.eval()
    x1 = torch.randn(8, 32)
    x2 = torch.randn(8, 32)
    ic = torch.ones(8)
    y_ab, add_ab, epi_ab = net(x1, x2, ic)
    y_ba, add_ba, epi_ba = net(x2, x1, ic)
    assert torch.allclose(y_ab, y_ba, atol=1e-5)
    assert torch.allclose(epi_ab, epi_ba, atol=1e-5)
    # Singlet check: zero epistasis residual when is_combo == 0
    _, _, epi_s = net(x1, x2, torch.zeros(8))
    assert torch.allclose(epi_s, torch.zeros_like(epi_s), atol=1e-7)


def test_full_genome_decoder_shape():
    dec = FullGenomeDecoder(n_core=2500, n_full=18080, rank=64)
    out = dec(torch.randn(4, 2500))
    assert out.shape == (4, 18080)
