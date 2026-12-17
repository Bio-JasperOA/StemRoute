"""Unit tests verifying core mathematical invariants, CLI, and checkpoint inference of StemRoute."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from stemroute import (
    CrossLineageGeneProgramTransformer,
    DualSubspaceConservationRouter,
    OrthogonalGradientDecoupledDSR,
    DualTempMetricNet,
    FullGenomeDecoder,
    NullspaceGeneTranslator,
    PairwiseMetricNet,
    PanCellFoundationTranslator,
    PanCellUnitZTranslator,
    PerGeneChannelMixerFiLM,
    PluripotentDenoisingAutoencoder,
    StemRouteComboNet,
    StemRouteE2E,
    StemRouteFlowOT,
    StemRouteFlowSampler,
    StemRoutePredictor,
    abstention_aware_conservation_fuse,
    bayes_projected_directional_route,
    compute_cross_atlas_self_consistency,
    compute_train_vcyc_basis,
    conservation_routed_foundation_fuse,
    oof_orthogonal_nullspace_loss,
    orthogonal_gradient_decoupled_loss,
    pluripotent_svd_impute_unitz,
    sinkhorn_ot_match,
    three_band_spectral_equalize,
)

ROOT = Path(__file__).resolve().parents[1]


def test_train_vcyc_basis_orthonormal():
    rng = np.random.default_rng(7)
    y_tr = rng.normal(0, 0.1, size=(40, 200)).astype(np.float32)
    t_idx = np.arange(40, dtype=np.int64)
    b_tr, v_cyc = compute_train_vcyc_basis(y_tr, t_idx, k_start=2, k_end=6)
    assert b_tr.shape == (200,)
    assert v_cyc.shape == (200, 4)
    assert np.allclose(v_cyc.T @ v_cyc, np.eye(4), atol=1e-4)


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
    y_ab, _, epi_ab = net(x1, x2, ic)
    y_ba, _, epi_ba = net(x2, x1, ic)
    assert torch.allclose(y_ab, y_ba, atol=1e-5)
    assert torch.allclose(epi_ab, epi_ba, atol=1e-5)
    _, _, epi_s = net(x1, x2, torch.zeros(8))
    assert torch.allclose(epi_s, torch.zeros_like(epi_s), atol=1e-7)


def test_full_genome_decoder_shape():
    dec = FullGenomeDecoder(n_core=2500, n_full=18080, rank=64)
    out = dec(torch.randn(4, 2500))
    assert out.shape == (4, 18080)


def test_predictor_and_cli_end_to_end():
    bundle = ROOT / "results" / "submission" / "stemroute_h1_predictions.npz"
    if not bundle.exists():
        pytest.skip("Submission prediction bundle not exported yet.")
    pred_api = StemRoutePredictor(bundle)
    res_med19 = pred_api.predict_target("MED19", top_k=5)
    assert res_med19["target"] == "MED19"
    assert len(res_med19["top_upregulated"]) == 5
    res_rest = pred_api.predict_target("REST", top_k=5)
    assert res_rest["source"] == "prospective_unscreened_h1_tf_virtual_screen"

    proc = subprocess.run(
        [sys.executable, "-m", "stemroute.cli", "--version"],
        capture_output=True, text=True, check=True,
    )
    assert "stemroute" in proc.stdout.lower()


def test_flow_checkpoint_sampling():
    ckpt = ROOT / "checkpoints" / "stemroute_flow_ot_unified.pt"
    mani = ROOT / "data" / "processed" / "v4_singlecell_manifold.npz"
    bundle = ROOT / "results" / "submission" / "stemroute_h1_predictions.npz"
    if not (ckpt.exists() and mani.exists() and bundle.exists()):
        pytest.skip("Flow checkpoint or manifold bundle not present.")
    sampler = StemRouteFlowSampler(ckpt, mani, bundle, device="cpu")
    res = sampler.sample_target("MED19", n_cells=64, n_steps=4, seed=42)
    assert res["n_cells"] == 64
    assert 0.0 <= res["pred_exit_fraction"] <= 1.0


def test_pancell_unitz_and_metricnet():
    torch.manual_seed(0)
    B, G, D_stat = 5, 64, 32
    mdl = PanCellUnitZTranslator(n_genes=G, static_dim=D_stat, d_lat=48, dropout=0.1)
    som_z_8 = torch.randn(B, 8, G)
    cov_4 = torch.tensor([[1, 1, 0, 1], [0, 0, 0, 0], [1, 0, 1, 0], [1, 1, 1, 1], [0, 1, 0, 0]], dtype=torch.float32)
    meas_4 = (torch.rand(4, G) > 0.3).float()
    meas_4[:, :10] = 0.0  # simulate H1-exclusive unmeasured genes
    x_stat = torch.randn(B, D_stat)
    chip = torch.randn(B, G) * 0.1
    lam = torch.linspace(0.1, 0.9, G)
    tgs = torch.linspace(0.02, 0.15, G)
    pred_h1, pred_z = mdl.forward_h1(som_z_8, cov_4, meas_4, x_stat, chip, lam, tgs)
    assert pred_h1.shape == (B, G)
    assert pred_z.shape == (B, G)
    assert torch.isfinite(pred_h1).all()

    mnet = PairwiseMetricNet(in_dim=24, hidden=32)
    s_out = mnet(torch.randn(16, 24))
    assert s_out.shape == (16,)
    assert torch.isfinite(s_out).all()


def test_abstention_aware_fusion_preserves_norm():
    rng = np.random.default_rng(0)
    B, G = 8, 100
    d1 = rng.normal(0, 0.1, size=(B, G))
    d2 = d1 + rng.normal(0, 0.02, size=(B, G))
    d3 = d1 + rng.normal(0, 0.02, size=(B, G))
    d_met_abstain = np.zeros((B, G))
    lam = np.linspace(0.0, 1.0, G)
    out = abstention_aware_conservation_fuse(d1, d2, d3, d_met_abstain, lam)
    # When MetricNet abstains (all zeros), output norm must equal base norm without shrinkage!
    lam_w = np.clip((lam - 0.20) / 0.65, 0.0, 1.0)[None, :]
    d_base = (lam_w * 0.46 + (1 - lam_w) * 0.70) * d1 + (lam_w * 0.28 + (1 - lam_w) * 0.16) * d2 + (lam_w * 0.26 + (1 - lam_w) * 0.14) * d3
    assert np.allclose(np.linalg.norm(out, axis=1), np.linalg.norm(d_base, axis=1), rtol=1e-6)


def test_foundation_translator_and_gene_program_transformer():
    torch.manual_seed(0)
    B, N_CH, N_PLUR, G, D_STAT, D_POT, K_PROG = 6, 12, 5, 80, 48, 24, 16
    v_plur = torch.linalg.qr(torch.randn(G, K_PROG))[0]
    z_dir = torch.randn(B, N_CH, G)
    z_nbr = torch.randn(B, N_CH, G) * 0.5
    cov = (torch.rand(B, N_CH) > 0.3).float()
    cov[0] = 0.0  # simulate zero-coverage target
    meas = (torch.rand(N_CH, G) > 0.2).float()
    x_stat = torch.randn(B, D_STAT)
    x_pot = torch.randn(B, D_POT)
    chip = torch.randn(B, G) * 0.1
    lam = torch.linspace(0.08, 0.92, G)
    snr = torch.randn(G) * 0.5
    tgs = torch.linspace(0.02, 0.14, G)

    trans = PanCellFoundationTranslator(
        n_genes=G, n_ch=N_CH, n_plur=N_PLUR, d_stat=D_STAT, d_pot=D_POT, d_lat=64, dropout=0.1
    )
    dh1, dz = trans.forward_h1(z_dir, z_nbr, cov, meas, x_stat, x_pot, chip, lam, snr, tgs)
    assert dh1.shape == (B, G)
    assert dz.shape == (B, G)
    assert torch.isfinite(dh1).all()

    gpt = CrossLineageGeneProgramTransformer(
        n_genes=G, n_ch=N_CH, d_stat=D_STAT, d_pot=D_POT, v_plur=v_plur, d_model=64, n_heads=4, n_layers=2, dropout=0.1
    )
    th1, tz = gpt.forward_h1(z_dir, z_nbr, cov, meas, x_stat, x_pot, chip, lam, tgs)
    assert th1.shape == (B, G)
    assert tz.shape == (B, G)
    assert torch.isfinite(th1).all()


def test_pluripotent_svd_impute_and_foundation_fuse():
    rng = np.random.default_rng(42)
    N, G, K = 30, 100, 12
    q_mat, _ = np.linalg.qr(rng.normal(size=(G, K)))
    v_plur = q_mat.astype(np.float32)
    z_raw = rng.normal(size=(N, K)).astype(np.float32) @ v_plur.T
    cov = np.ones(N, dtype=np.float32)
    cov[-3:] = 0.0
    meas = np.ones(G, dtype=np.float32)
    meas[70:] = 0.0  # 30% unmeasured genes
    z_obs = z_raw * meas[None, :] * cov[:, None]
    z_imp, meas_out = pluripotent_svd_impute_unitz(z_obs, cov, meas, v_plur, alpha=0.55)
    assert z_imp.shape == (N, G)
    assert np.all(meas_out == 1.0)
    assert np.allclose(z_imp[-3:], 0.0)
    # Imputed unmeasured genes should correlate strongly with ground-truth manifold coordinates
    r_imp = np.corrcoef(z_raw[:27, 70:].ravel(), z_imp[:27, 70:].ravel())[0, 1]
    assert r_imp > 0.90

    d0 = rng.normal(0, 0.1, size=(8, G))
    d1 = d0 + rng.normal(0, 0.02, size=(8, G))
    d2 = d0 + rng.normal(0, 0.02, size=(8, G))
    d3 = d0 + rng.normal(0, 0.02, size=(8, G))
    d_met_zero = np.zeros((8, G))
    lam = np.linspace(0.0, 1.0, G)
    fused = conservation_routed_foundation_fuse(d0, d1, d2, d3, d_met_zero, lam)
    assert fused.shape == (8, G)
    assert np.all(np.isfinite(fused))


def test_denoising_ae_film_mixer_dualtemp_and_spectral_equalization():
    torch.manual_seed(0)
    rng = np.random.default_rng(7)
    B, N_CH, G, D_STAT, D_POT, K_PROG = 6, 8, 96, 32, 16, 12

    ae = PluripotentDenoisingAutoencoder(n_genes=G, d_latent=24, dropout=0.1)
    recon, lat = ae(torch.randn(B, G))
    assert recon.shape == (B, G)
    assert lat.shape == (B, 24)

    # Cross-atlas self-consistency must isolate a dead/failed channel from concordant channels
    sig = rng.normal(size=(B, G)).astype(np.float32)
    z_ch = np.stack([sig + 0.1 * rng.normal(size=(B, G)) for _ in range(N_CH)], axis=0).astype(np.float32)
    z_ch[0] = rng.normal(size=(B, G)).astype(np.float32)  # failed knockdown in channel 0
    cov = np.ones((B, N_CH), dtype=np.float32)
    meas = np.ones((N_CH, G), dtype=np.float32)
    ag_k, ag_max = compute_cross_atlas_self_consistency(z_ch, cov, meas, [f"src_{i}" for i in range(N_CH)], top_k=3)
    assert ag_k.shape == (B, N_CH) and ag_max.shape == (B, N_CH)
    assert ag_k[:, 1:].mean() > ag_k[:, 0].mean() + 0.5

    v_plur = torch.linalg.qr(torch.randn(G, K_PROG))[0]
    mixer = PerGeneChannelMixerFiLM(G, N_CH, D_STAT, D_POT, v_plur=v_plur, d_mix=16, d_ctx=32, dropout=0.1)
    mh1, mz = mixer.forward_h1(
        torch.randn(B, N_CH, G), torch.randn(B, N_CH, G) * 0.5,
        torch.ones(B, N_CH), torch.ones(N_CH, G),
        torch.randn(B, D_STAT), torch.randn(B, D_POT),
        torch.randn(B, G) * 0.1, torch.linspace(0.1, 0.9, G),
        torch.randn(G) * 0.5, torch.linspace(0.02, 0.12, G),
    )
    assert mh1.shape == (B, G) and mz.shape == (B, G)
    assert torch.isfinite(mh1).all()

    dmn = DualTempMetricNet(in_dim=20, hidden=32, dropout=0.1)
    pred_k, s1, s2 = dmn(torch.randn(B, 10, 20), torch.randn(10, G), mask_diag=False)
    assert pred_k.shape == (B, G) and s1.shape == (B, 10) and s2.shape == (B, 10)
    assert torch.isfinite(pred_k).all()

    q_tr, _ = np.linalg.qr(rng.normal(size=(G, 30)).astype(np.float32))
    delta = rng.normal(0, 0.05, size=(B, G)).astype(np.float32)
    prot = np.array([0, 3, 7, 15], dtype=np.int64)
    eq = three_band_spectral_equalize(delta, q_tr, k_hub=3, k_sig=20, s_hub=0.94, s_sig=1.12, s_noise=0.65, protected_gene_indices=prot)
    assert eq.shape == (B, G)
    assert np.allclose(eq[:, prot], delta[:, prot], atol=1e-6)


def test_nullspace_gene_translator_and_bayes_directional_route():
    torch.manual_seed(13)
    rng = np.random.default_rng(13)
    B, N_CH, G, D_POT = 6, 8, 96, 16
    ngt = NullspaceGeneTranslator(n_genes=G, n_ch=N_CH, d_pot=D_POT, n_plur=4, d_gene_meta=6, hidden=32, dropout=0.1)
    h1_pred, z_pred = ngt.forward_h1(
        torch.randn(B, N_CH, G),
        torch.randn(B, N_CH, G),
        torch.ones(B, N_CH),
        torch.rand(B, N_CH) * 0.5,
        torch.ones(N_CH, G),
        torch.randn(B, D_POT),
        torch.randn(G, 6),
        torch.linspace(0.1, 0.9, G),
        torch.linspace(0.02, 0.12, G),
    )
    assert h1_pred.shape == (B, G) and z_pred.shape == (B, G)
    assert torch.isfinite(h1_pred).all()

    rc = rng.normal(0, 0.08, size=(B, G)).astype(np.float32)
    rd = rng.normal(0, 0.08, size=(B, G)).astype(np.float32)
    q_hub, _ = np.linalg.qr(rng.normal(size=(G, 5)).astype(np.float32))
    prot = np.array([1, 4, 9], dtype=np.int64)
    routed = bayes_projected_directional_route(
        rc, rd, v_hub=q_hub, mu_ood=np.zeros(G, dtype=np.float32),
        alpha_lo=0.0, alpha_hi=0.85, tau=0.88, q_pow=3.0, s_hub=0.94, a_ood=0.20,
        eta_shrink=-0.15, protected_gene_indices=prot,
    )
    assert routed.shape == (B, G)
    assert np.all(np.isfinite(routed))
    assert np.allclose(routed[:, prot], rc[:, prot], atol=1e-6)
    routed_pure = bayes_projected_directional_route(
        rc, rd, alpha_lo=1.0, alpha_hi=1.0, s_hub=1.0, a_ood=0.0, eta_shrink=0.0, c_floor=0.0
    )
    u_rd = rd / np.linalg.norm(rd, axis=1, keepdims=True)
    expected_norm = np.maximum(0.0, (rc * u_rd).sum(axis=1))
    assert np.allclose(np.linalg.norm(routed_pure, axis=1), expected_norm, atol=1e-5)


def test_dual_subspace_conservation_router_orthogonality_and_oof_ons():
    torch.manual_seed(17)
    B, K_cons, G, R = 8, 4, 80, 16
    q_mat, _ = torch.linalg.qr(torch.randn(G, R))
    vt = q_mat.T
    s_norm = torch.linspace(1.0, 0.1, R)
    router = DualSubspaceConservationRouter(
        n_genes=G, n_spec=R, n_conserved_branches=K_cons, d_target_ctx=10, d_null_feat=6
    )
    cons_b = torch.randn(B, K_cons, G) * 0.05
    nat_b = torch.randn(B, G) * 0.05
    t_ctx = torch.randn(B, 10)
    n_feat = torch.randn(B, G, 6) * 0.05
    lam_p = torch.linspace(0.05, 0.95, G)

    y_hat, y_s, y_p, alpha_g, gamma_k = router(cons_b, nat_b, t_ctx, n_feat, vt, vt, s_norm, lam_p)
    assert y_hat.shape == (B, G)
    assert alpha_g.shape == (G,) and (alpha_g > 0).all() and (alpha_g < 1).all()
    assert gamma_k.shape == (R,) and (gamma_k > 0).all()
    inner = (y_s * y_p).sum(dim=-1)
    assert torch.allclose(inner, torch.zeros(B), atol=1e-5)
    assert torch.allclose(y_hat, y_s + y_p, atol=1e-6)

    y_true = torch.randn(B, G) * 0.05
    loss = oof_orthogonal_nullspace_loss(y_p, y_true, vt)
    loss.backward()
    assert torch.isfinite(loss)
    assert router.null_mlp[0].weight.grad is not None and torch.isfinite(router.null_mlp[0].weight.grad).all()


def test_orthogonal_gradient_decoupled_dsr_zero_gradient_leakage():
    torch.manual_seed(23)
    B, K_cons, G, R = 8, 4, 80, 16
    q_mat, _ = torch.linalg.qr(torch.randn(G, R))
    vt = q_mat.T
    s_norm = torch.linspace(1.0, 0.1, R)
    router = OrthogonalGradientDecoupledDSR(
        n_genes=G, n_spec=R, n_conserved_branches=K_cons, d_target_ctx=10, d_null_feat=6
    )
    cons_b = torch.randn(B, K_cons, G) * 0.05
    nat_b = torch.randn(B, G) * 0.05
    t_ctx = torch.randn(B, 10)
    n_feat = torch.randn(B, G, 6) * 0.05
    lam_p = torch.linspace(0.05, 0.95, G)
    y_true = torch.randn(B, G) * 0.05

    y_hat, y_hat_ogd, y_s, y_p, _, _ = router.forward_decoupled(
        cons_b, nat_b, t_ctx, n_feat, vt, vt, s_norm, lam_p
    )
    assert torch.allclose(y_hat, y_hat_ogd, atol=1e-6)
    assert torch.allclose((y_s * y_p).sum(dim=-1), torch.zeros(B), atol=1e-5)
    # Pythagorean decomposition check: ||y_hat - y||^2 == ||y_s - y_s*||^2 + ||y_p - y_p*||^2
    y_true_s = (y_true @ vt.T) @ vt
    y_true_p = y_true - y_true_s
    lhs = ((y_hat - y_true) ** 2).sum(dim=-1)
    rhs = ((y_s - y_true_s) ** 2).sum(dim=-1) + ((y_p - y_true_p) ** 2).sum(dim=-1)
    assert torch.allclose(lhs, rhs, atol=1e-5)

    # Contrastive nullspace loss must NOT leak gradients into shared SWPC parameters!
    _, loss_p = orthogonal_gradient_decoupled_loss(y_s, y_p, y_true, vt)
    router.zero_grad()
    loss_p.backward()
    assert router.swpc_a0.grad is None
    assert router.null_mlp[0].weight.grad is not None and torch.isfinite(router.null_mlp[0].weight.grad).all()


def test_cli_quick_mode_and_modular_pipeline(tmp_path):
    from stemroute.cli import main as cli_main

    cli_main(
        [
            "quick-mode",
            "--workdir",
            str(tmp_path),
            "--project-name",
            "smoke_demo",
            "--demo",
            "--rank",
            "12",
            "--router-epochs",
            "5",
            "--flow-epochs",
            "4",
            "--n-cells",
            "32",
        ]
    )
    proj = tmp_path / "smoke_demo"
    assert (proj / "stage1_basis" / "shared_basis.npz").exists()
    assert (proj / "stage2_router" / "stemroute_dsr_ogd.pt").exists()
    assert (proj / "stage3_predictions" / "predicted_shifts.npz").exists()
    assert (proj / "stage3_predictions" / "top_predicted_responses.csv").exists()
    assert (proj / "stage4_flow_ot" / "sampled_singlecell_clouds.npz").exists()
    assert (proj / "qc_metrics.json").exists()
    assert (proj / "run_manifest.json").exists()
    import json
    qc = json.loads((proj / "qc_metrics.json").read_text())
    assert qc["stage3_predictions"]["max_orthogonality_residual"] < 1e-4
    preds = np.load(proj / "stage3_predictions" / "predicted_shifts.npz", allow_pickle=True)
    assert preds["pred_delta"].shape == (12, 128)
    assert np.all(np.isfinite(preds["pred_delta"]))
    clouds = np.load(proj / "stage4_flow_ot" / "sampled_singlecell_clouds.npz", allow_pickle=True)
    assert clouds["perturbed_pca"].shape == (12, 32, 16)
    assert np.all(np.isfinite(clouds["perturbed_pca"]))


def test_native_h5ad_streaming_and_qc_audit(tmp_path):
    import json
    import h5py
    from scipy import sparse
    from stemroute.cli import main as cli_main

    rng = np.random.default_rng(7)
    n_genes = 64
    gene_names = np.array(
        ["POU5F1", "NANOG", "MKI67", "CDKN1A"] + [f"GENE_{i:03d}" for i in range(4, n_genes)],
        dtype="S16",
    )
    target_names = ["non-targeting"] + [f"GENE_{i:03d}" for i in range(4, 18)]
    perts, batches, rows = [], [], []
    for t in target_names:
        n_c = 40 if t == "non-targeting" else 10
        base = rng.poisson(2.0, size=(n_c, n_genes)).astype(np.float32)
        if t != "non-targeting":
            gi = int(t.split("_")[1])
            base[:, gi] = 0.0
            base[:, (gi + 1) % n_genes] += 3.0
        rows.append(base)
        perts.extend([t] * n_c)
        batches.extend(["lane_A" if k % 2 == 0 else "lane_B" for k in range(n_c)])

    X_csr = sparse.csr_matrix(np.vstack(rows))
    h5_path = tmp_path / "mini_perturb.h5ad"
    with h5py.File(h5_path, "w") as fh:
        xg = fh.create_group("X")
        xg.attrs["encoding-type"] = "csr_matrix"
        xg.attrs["shape"] = np.array(X_csr.shape, dtype=np.int64)
        xg.create_dataset("data", data=X_csr.data)
        xg.create_dataset("indices", data=X_csr.indices)
        xg.create_dataset("indptr", data=X_csr.indptr)
        og = fh.create_group("obs")
        og.create_dataset("target_gene", data=np.array(perts, dtype="S32"))
        og.create_dataset("batch", data=np.array(batches, dtype="S16"))
        vg = fh.create_group("var")
        vg.attrs["_index"] = "_index"
        vg.create_dataset("_index", data=gene_names)

    cli_main(
        [
            "quick-mode",
            "--workdir",
            str(tmp_path / "work"),
            "--project-name",
            "h5ad_test",
            "--h5ad-path",
            str(h5_path),
            "--pert-key",
            "target_gene",
            "--ctrl-label",
            "non-targeting",
            "--batch-key",
            "batch",
            "--n-top-genes",
            "64",
            "--rank",
            "8",
            "--router-epochs",
            "4",
            "--flow-epochs",
            "3",
            "--n-cells",
            "20",
        ]
    )
    proj = tmp_path / "work" / "h5ad_test"
    assert (proj / "stage0_prepared" / "prepared_bundle.npz").exists()
    assert (proj / "stage3_predictions" / "predicted_shifts.npz").exists()
    assert (proj / "stage4_flow_ot" / "sampled_singlecell_clouds.npz").exists()
    qc = json.loads((proj / "qc_metrics.json").read_text())
    assert qc["stage2_router"]["split_overlap_targets"] == 0
    assert qc["stage3_predictions"]["max_orthogonality_residual"] < 1e-4


def test_high_level_stemroute_library_api(tmp_path):
    import h5py
    from scipy import sparse
    import stemroute as sr

    rng = np.random.default_rng(123)
    n_targets, n_genes = 24, 64
    gene_names = ["POU5F1", "NANOG", "SOX2", "REST"] + [f"GENE_{i:03d}" for i in range(4, n_genes)]
    target_names = [gene_names[i] for i in range(n_targets)]
    y_mat = rng.normal(0.0, 0.25, size=(n_targets, n_genes)).astype(np.float32)
    ctrl_cells = rng.normal(1.0, 0.4, size=(48, n_genes)).astype(np.float32)

    # 1. Fit from in-memory NumPy matrices + OT-CFM flow
    model = sr.StemRoute(rank=12, device="cpu", seed=7).fit_matrices(
        y_mat,
        gene_names=gene_names,
        target_names=target_names,
        ctrl_cells=ctrl_cells,
        epochs=5,
        fit_flow=True,
        flow_epochs=4,
    )
    assert model.is_fitted_
    assert "fitted" in repr(model)

    # Predict cached targets + completely unseen target gene via co-expression prior
    unseen_gene = gene_names[n_targets + 5]
    out = model.predict(targets=[target_names[0], unseen_gene], top_k=5)
    assert out["pred_delta"].shape == (2, n_genes)
    assert np.all(np.isfinite(out["pred_delta"]))
    assert out["max_orthogonality_residual"] < 1e-4
    assert len(out["summary"][unseen_gene]["top_upregulated"]) == 5

    df = model.predict_dataframe(targets=[target_names[0], unseen_gene], top_k=3)
    assert list(df.index) == [target_names[0], unseen_gene]
    assert "l2_norm" in df.columns

    dec = model.decompose(targets=[unseen_gene])
    assert dec["max_orthogonality_residual"] < 1e-4
    assert dec["shared"].shape == (1, n_genes)
    assert dec["orthogonal"].shape == (1, n_genes)

    gates = model.get_conservation_gates()
    assert len(gates) == n_genes
    assert all(0.0 < v < 1.0 for v in gates.values())

    sim = model.simulate_cells(unseen_gene, n_cells=60, n_steps=4, seed=9)
    assert sim.shape[0] == 60
    assert np.all(np.isfinite(sim))

    # 2. Save / Load roundtrip must reproduce predictions identically (including unseen gene!)
    ckpt_path = tmp_path / "stemroute_model.pt"
    model.save(ckpt_path)
    reloaded = sr.StemRoute.load(ckpt_path, device="cpu")
    out_reloaded = reloaded.predict(targets=[target_names[0], unseen_gene], top_k=5)
    assert np.allclose(out["pred_delta"], out_reloaded["pred_delta"], atol=1e-6)
    sim_reloaded = reloaded.simulate_cells(unseen_gene, n_cells=60, n_steps=4, seed=9)
    assert np.allclose(sim, sim_reloaded, atol=1e-6)

    # 3. Fit directly from sparse .h5ad file
    h5_path = tmp_path / "api_mini.h5ad"
    h5_targets = ["non-targeting"] + [f"GENE_{i:03d}" for i in range(4, 18)]
    perts, rows = [], []
    for t in h5_targets:
        n_c = 32 if t == "non-targeting" else 8
        block = rng.poisson(2.0, size=(n_c, n_genes)).astype(np.float32)
        if t != "non-targeting":
            gi = int(t.split("_")[1])
            block[:, gi] = 0.0
        rows.append(block)
        perts.extend([t] * n_c)
    x_csr = sparse.csr_matrix(np.vstack(rows))
    with h5py.File(h5_path, "w") as fh:
        xg = fh.create_group("X")
        xg.attrs["encoding-type"] = "csr_matrix"
        xg.attrs["shape"] = np.array(x_csr.shape, dtype=np.int64)
        xg.create_dataset("data", data=x_csr.data)
        xg.create_dataset("indices", data=x_csr.indices)
        xg.create_dataset("indptr", data=x_csr.indptr)
        og = fh.create_group("obs")
        og.create_dataset("target_gene", data=np.array(perts, dtype="S32"))
        vg = fh.create_group("var")
        vg.attrs["_index"] = "_index"
        vg.create_dataset("_index", data=np.array(gene_names, dtype="S16"))

    m_h5 = sr.StemRoute(rank=8, device="cpu", seed=11).fit_h5ad(
        h5_path,
        pert_key="target_gene",
        ctrl_label="non-targeting",
        n_top_genes=n_genes,
        epochs=4,
        fit_flow=True,
        flow_epochs=3,
    )
    h5_pred = m_h5.predict()
    assert h5_pred["pred_delta"].shape[1] == n_genes
    assert h5_pred["max_orthogonality_residual"] < 1e-4
    h5_cells = m_h5.simulate_cells(h5_pred["targets"][0], n_cells=25, n_steps=4)
    assert h5_cells.shape[0] == 25

    # 4. Convenience from_demo() constructor
    demo_m = sr.StemRoute.from_demo(rank=12, epochs=4, flow_epochs=3, device="cpu")
    demo_pred = demo_m.predict()
    assert demo_pred["pred_delta"].shape == (12, 128)
    assert demo_pred["max_orthogonality_residual"] < 1e-4







