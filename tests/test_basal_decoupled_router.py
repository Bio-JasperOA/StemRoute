"""Unit tests for BasalDecoupledTriBandRouter (4-way orthogonality & hub gradient isolation)."""
from __future__ import annotations

import torch

from stemroute import BasalDecoupledTriBandRouter, basal_decoupled_triband_loss


def _make_orthogonal_basis(n_genes: int, rank: int, seed: int = 42):
    g = torch.Generator().manual_seed(seed)
    b = torch.randn(n_genes, generator=g)
    u_b = b / b.norm()
    raw = torch.randn(rank, n_genes, generator=g)
    raw = raw - (raw @ u_b).unsqueeze(1) * u_b.unsqueeze(0)
    q, _ = torch.linalg.qr(raw.T, mode="reduced")
    vt_orth = q.T.contiguous()  # (rank, n_genes), orthonormal & orthogonal to u_b
    s_norm = torch.linspace(1.0, 0.05, rank)
    return u_b, vt_orth, s_norm


def test_basal_decoupled_4way_orthogonality():
    torch.manual_seed(7)
    B, G, R = 16, 128, 24
    u_b, vt_orth, s_norm = _make_orthogonal_basis(G, R)
    chrom = torch.randn(G, 8)
    router = BasalDecoupledTriBandRouter(
        n_genes=G, n_cons_branches=4, n_nat_branches=2,
        d_target_ctx=12, d_null_feat=6, h1_chrom_g=chrom, r_hub=4,
    )
    cons_b = torch.randn(B, 4, G) * 0.05
    nat_b = torch.randn(B, 2, G) * 0.05
    ctx = torch.randn(B, 12)
    ngf = torch.randn(B, G, 6) * 0.05
    lam = torch.linspace(0.1, 0.9, G)

    yc, yb, yh, yp, yn, alpha = router(cons_b, nat_b, ctx, ngf, u_b, vt_orth, s_norm, lam, b_neg_floor=0.72)
    assert yc.shape == (B, G)
    assert alpha.shape == (G,)
    assert torch.all((alpha > 0.0) & (alpha < 1.0))
    assert torch.allclose(yc, yb + yh + yp + yn, atol=1e-5)

    # All 6 pairwise inner products across (u_b, S_hub, S_prog, S_perp) must be ~0
    comps = [yb, yh, yp, yn]
    for i in range(4):
        for j in range(i + 1, 4):
            ip = (comps[i] * comps[j]).sum(dim=-1).abs().max().item()
            assert ip < 1e-5, f"Non-orthogonal pair ({i}, {j}): max |<c_i, c_j>| = {ip}"


def test_hub_gradient_isolation_in_triband_loss():
    torch.manual_seed(11)
    B, G, R = 12, 96, 18
    u_b, vt_orth, _ = _make_orthogonal_basis(G, R)
    yb = torch.randn(B, G, requires_grad=True)
    yh = torch.randn(B, G, requires_grad=True)
    yp = torch.randn(B, G, requires_grad=True)
    yn = torch.randn(B, G, requires_grad=True)
    yt = torch.randn(B, G)
    ret_mask = torch.ones(G, dtype=torch.bool)

    _, l_nce, l_iso = basal_decoupled_triband_loss(yb, yh, yp, yn, yt, u_b, vt_orth, ret_mask=ret_mask)
    (l_nce + l_iso).backward()
    assert yh.grad is None or float(yh.grad.abs().max().item()) == 0.0
    assert yp.grad is not None and float(yp.grad.abs().max().item()) > 0.0
    assert yn.grad is not None and float(yn.grad.abs().max().item()) > 0.0


def test_basal_decoupled_ablation_toggles():
    torch.manual_seed(3)
    B, G, R = 8, 64, 12
    u_b, vt_orth, s_norm = _make_orthogonal_basis(G, R)
    cons_b = torch.randn(B, 3, G) * 0.05
    nat_b = torch.randn(B, 2, G) * 0.05
    ctx = torch.randn(B, 8)
    ngf = torch.randn(B, G, 4)

    r_nobd = BasalDecoupledTriBandRouter(G, 3, 2, 8, 4, use_basal_decouple=False, use_h1_chrom=False)
    yc, yb, yh, yp, yn, _ = r_nobd(cons_b, nat_b, ctx, ngf, u_b, vt_orth, s_norm)
    assert float(yb.abs().max()) == 0.0 and float(yn.abs().max()) == 0.0
    assert torch.allclose(yc, yp)
