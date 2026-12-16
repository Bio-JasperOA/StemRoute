"""Modular end-to-end execution pipeline for StemRoute.

Implements four composable stages mirroring modern bioinformatics CLI suites:
  1. `run_pretrain_basis` : Learn shared orthogonal basis U_S from external screens.
  2. `run_train_router`   : Fit OrthogonalGradientDecoupledDSR (S (+) S^perp) + SWPC.
  3. `run_predict`        : Predict perturbation shifts Delta_p & export CSV/NPZ.
  4. `run_flow_ot`        : Fit & sample state-conditioned Sinkhorn OT-CFM flows.
  5. `run_quick_mode`     : Execute Stages 1-4 sequentially in one command.
"""

from __future__ import annotations

import csv
import json
import logging
from pathlib import Path
from typing import Dict

import numpy as np
import torch

from .config import (
    FlowOTConfig,
    PredictConfig,
    PrepareDataConfig,
    PretrainBasisConfig,
    QuickModeConfig,
    ReportConfig,
    TrainRouterConfig,
)
from .dsr import OrthogonalGradientDecoupledDSR, orthogonal_gradient_decoupled_loss
from .e2e_model import compute_train_vcyc_basis
from .flow_ot import StemRouteFlowOT, sinkhorn_ot_match
from .io_h5ad import prepare_h5ad_to_bundle
from .report import generate_html_report

logger = logging.getLogger("stemroute")


def resolve_device(device: str = "auto") -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def create_demo_dataset(out_path: Path, seed: int = 42) -> Path:
    """Create a self-contained synthetic multi-channel perturbation dataset (.npz)
    for verifying the full 4-stage StemRoute pipeline without external downloads.
    """
    rng = np.random.default_rng(seed)
    n_pre, n_tr, n_val, n_query = 96, 48, 16, 12
    n_cons, n_genes, d_ctx, d_null = 4, 128, 10, 6
    sc_dim, state_dim, n_ctrl_cells = 16, 4, 192

    u_true, _ = np.linalg.qr(rng.normal(size=(n_genes, 16)))

    def _make_split(n_targets: int) -> dict[str, np.ndarray]:
        z = rng.normal(size=(n_targets, 16))
        y_shared = (z @ u_true.T) * 0.08
        y_orth = rng.normal(scale=0.04, size=(n_targets, n_genes))
        y_orth = y_orth - (y_orth @ u_true) @ u_true.T
        y = (y_shared + y_orth).astype(np.float32)
        cons = np.stack(
            [y_shared * (0.75 + 0.08 * c) + rng.normal(scale=0.015, size=y.shape) for c in range(n_cons)],
            axis=1,
        ).astype(np.float32)
        nat = (y_shared * 0.4 + y_orth * 0.5 + rng.normal(scale=0.02, size=y.shape)).astype(np.float32)
        t_ctx = rng.normal(scale=0.5, size=(n_targets, d_ctx)).astype(np.float32)
        n_feat = np.stack(
            [y_orth * (0.6 + 0.05 * f) + rng.normal(scale=0.02, size=y.shape) for f in range(d_null)],
            axis=-1,
        ).astype(np.float32)
        return {"cons": cons, "nat": nat, "t_ctx": t_ctx, "n_feat": n_feat, "y": y}

    pre_y = ((rng.normal(size=(n_pre, 16)) @ u_true.T) * 0.08 + rng.normal(scale=0.01, size=(n_pre, n_genes))).astype(np.float32)
    tr = _make_split(n_tr)
    va = _make_split(n_val)
    qu = _make_split(n_query)

    gene_names = np.array([f"GENE_{i:03d}" for i in range(n_genes)])
    query_targets = np.array([f"TARGET_{i:02d}" for i in range(n_query)])
    lam_prior = np.linspace(0.15, 0.90, n_genes, dtype=np.float32)

    ctrl_pca = rng.normal(scale=0.6, size=(n_ctrl_cells, sc_dim)).astype(np.float32)
    ctrl_state = rng.normal(scale=0.5, size=(n_ctrl_cells, state_dim)).astype(np.float32)
    pca_proj = rng.normal(scale=0.25, size=(sc_dim, n_genes)).astype(np.float32)
    u_plur_hat = rng.normal(size=(sc_dim,)).astype(np.float32)
    u_plur_hat /= np.linalg.norm(u_plur_hat) + 1e-8

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        pretrain_deltas=pre_y,
        cons_train=tr["cons"],
        nat_train=tr["nat"],
        ctx_train=tr["t_ctx"],
        null_train=tr["n_feat"],
        y_train=tr["y"],
        cons_val=va["cons"],
        nat_val=va["nat"],
        ctx_val=va["t_ctx"],
        null_val=va["n_feat"],
        y_val=va["y"],
        cons_query=qu["cons"],
        nat_query=qu["nat"],
        ctx_query=qu["t_ctx"],
        null_query=qu["n_feat"],
        lam_prior=lam_prior,
        gene_names=gene_names,
        query_targets=query_targets,
        ctrl_pca=ctrl_pca,
        ctrl_state=ctrl_state,
        pca_proj=pca_proj,
        u_plur_hat=u_plur_hat,
    )
    logger.info("Created self-contained demo bundle at %s", out_path)
    return out_path


def run_pretrain_basis(config: PretrainBasisConfig) -> Path:
    """Stage 1: Extract orthonormal shared-subspace basis V_T and singular spectrum."""
    set_seed(config.seed)
    if config.pretrain_matrix_path is None or not Path(config.pretrain_matrix_path).exists():
        raise FileNotFoundError(
            "Pretraining matrix (.npz with key `pretrain_deltas`) not found. "
            "Pass `--pretrain-matrix-path` or run `stemroute quick-mode --demo`."
        )

    data = np.load(config.pretrain_matrix_path, allow_pickle=True)
    key = "pretrain_deltas" if "pretrain_deltas" in data else "y_train"
    mat = np.asarray(data[key], dtype=np.float32)
    mat_c = mat - mat.mean(axis=0, keepdims=True)
    _, s_vals, vt = np.linalg.svd(mat_c, full_matrices=False)
    k = min(int(config.rank), vt.shape[0], mat.shape[1] - 1)
    vt_k = vt[:k].astype(np.float32)  # [k, G]
    s_norm = (s_vals[:k] / max(float(s_vals[0]), 1e-8)).astype(np.float32)

    config.basis_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        config.basis_path,
        vt_shared=vt_k,
        s_norm=s_norm,
    )
    logger.info("Stage 1 complete: saved orthonormal shared basis V_S %s -> %s", vt_k.shape, config.basis_path)
    return config.basis_path


def run_train_router(config: TrainRouterConfig) -> Path:
    """Stage 2: Train OrthogonalGradientDecoupledDSR (S (+) S^perp) with OGD loss."""
    set_seed(config.seed)
    dev = resolve_device(config.device)

    if config.train_data_path is None or not Path(config.train_data_path).exists():
        raise FileNotFoundError(f"Training bundle not found: {config.train_data_path}")
    basis_file = config.basis_file or config.basis_path
    if not Path(basis_file).exists():
        raise FileNotFoundError(f"Shared basis file not found: {basis_file}. Run `pretrain-basis` first.")

    raw = np.load(config.train_data_path, allow_pickle=True)
    bdata = np.load(basis_file, allow_pickle=True)
    vt_np = np.asarray(bdata["vt_shared"], dtype=np.float32)
    s_norm_np = np.asarray(bdata["s_norm"], dtype=np.float32)

    cons_tr = torch.tensor(raw["cons_train"], dtype=torch.float32, device=dev)
    nat_tr = torch.tensor(raw["nat_train"], dtype=torch.float32, device=dev)
    ctx_tr = torch.tensor(raw["ctx_train"], dtype=torch.float32, device=dev)
    null_tr = torch.tensor(raw["null_train"], dtype=torch.float32, device=dev)
    y_tr = torch.tensor(raw["y_train"], dtype=torch.float32, device=dev)
    b_mean = y_tr.mean(dim=0)
    y_tr_c = y_tr - b_mean

    n_genes = y_tr.shape[1]
    n_spec = vt_np.shape[0]
    n_cons = cons_tr.shape[1]
    d_ctx = ctx_tr.shape[1]
    d_null = null_tr.shape[2]

    vt_t = torch.tensor(vt_np, dtype=torch.float32, device=dev)
    s_norm_t = torch.tensor(s_norm_np, dtype=torch.float32, device=dev)
    lam_prior = (
        torch.tensor(raw["lam_prior"], dtype=torch.float32, device=dev)
        if "lam_prior" in raw
        else torch.full((n_genes,), 0.5, dtype=torch.float32, device=dev)
    )
    tr_idx = (
        np.asarray(raw["train_idx"], dtype=np.int64)
        if "train_idx" in raw
        else np.full((y_tr.shape[0],), -1, dtype=np.int64)
    )
    _, v_cyc = compute_train_vcyc_basis(
        y_tr.detach().cpu().numpy(),
        tr_idx,
        k_start=2,
        k_end=2 + min(config.vcyc_rank, max(1, n_genes // 8)),
    )

    model = OrthogonalGradientDecoupledDSR(
        n_genes=n_genes,
        n_spec=n_spec,
        n_conserved_branches=n_cons,
        d_target_ctx=d_ctx,
        d_null_feat=d_null,
    ).to(dev)

    opt = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    n_samples = y_tr.shape[0]
    bs = min(config.batch_size, n_samples)

    model.train()
    last_loss = 0.0
    for _ in range(config.epochs):
        perm = torch.randperm(n_samples, device=dev)
        for i in range(0, n_samples, bs):
            idx = perm[i : i + bs]
            opt.zero_grad()
            _, _, y_s, y_p, _, _ = model.forward_decoupled(
                cons_tr[idx], nat_tr[idx], ctx_tr[idx], null_tr[idx], vt_t, vt_t, s_norm_t, lam_prior
            )
            loss_s, loss_p = orthogonal_gradient_decoupled_loss(
                y_s, y_p, y_tr_c[idx], vt_t, tau=config.temperature
            )
            loss = loss_s + loss_p
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            last_loss = float(loss.item())

    val_rmse = None
    if "cons_val" in raw and "y_val" in raw:
        model.eval()
        with torch.no_grad():
            pred_va_c, _, _, _, _, _ = model.forward_decoupled(
                torch.tensor(raw["cons_val"], dtype=torch.float32, device=dev),
                torch.tensor(raw["nat_val"], dtype=torch.float32, device=dev),
                torch.tensor(raw["ctx_val"], dtype=torch.float32, device=dev),
                torch.tensor(raw["null_val"], dtype=torch.float32, device=dev),
                vt_t, vt_t, s_norm_t, lam_prior,
            )
            y_va = torch.tensor(raw["y_val"], dtype=torch.float32, device=dev)
            val_rmse = float(torch.sqrt(torch.mean((pred_va_c + b_mean - y_va) ** 2)).item())

    config.router_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "vt_shared": vt_np,
            "s_norm": s_norm_np,
            "v_cyc": v_cyc,
            "b_mean": b_mean.detach().cpu().numpy(),
            "lam_prior": lam_prior.detach().cpu().numpy(),
            "gene_names": raw["gene_names"] if "gene_names" in raw else np.array([f"G{i}" for i in range(n_genes)]),
            "model_kwargs": {
                "n_genes": n_genes,
                "n_spec": n_spec,
                "n_conserved_branches": n_cons,
                "d_target_ctx": d_ctx,
                "d_null_feat": d_null,
            },
            "train_loss": last_loss,
            "val_rmse": val_rmse,
        },
        config.router_ckpt_path,
    )
    logger.info(
        "Stage 2 complete: saved StemRoute-DSR-OGD checkpoint -> %s (train_loss=%.4f%s)",
        config.router_ckpt_path,
        last_loss,
        f", val_rmse={val_rmse:.4f}" if val_rmse is not None else "",
    )
    return config.router_ckpt_path


def run_predict(config: PredictConfig) -> Dict[str, object]:
    """Stage 3: Predict perturbation response vectors for query targets & write CSV/NPZ."""
    dev = resolve_device(config.device)
    ckpt_path = config.checkpoint_path or config.router_ckpt_path
    if not Path(ckpt_path).exists():
        raise FileNotFoundError(f"Router checkpoint not found: {ckpt_path}. Run `train-router` first.")
    if config.query_data_path is None or not Path(config.query_data_path).exists():
        raise FileNotFoundError(f"Query bundle not found: {config.query_data_path}")

    ckpt = torch.load(ckpt_path, map_location=dev, weights_only=False)
    kw = ckpt["model_kwargs"]
    vt_t = torch.tensor(ckpt["vt_shared"], dtype=torch.float32, device=dev)
    s_norm_t = torch.tensor(ckpt["s_norm"], dtype=torch.float32, device=dev)
    b_mean = torch.tensor(ckpt["b_mean"], dtype=torch.float32, device=dev)
    lam_prior = torch.tensor(ckpt["lam_prior"], dtype=torch.float32, device=dev)
    gene_names = [str(g) for g in ckpt["gene_names"]]

    model = OrthogonalGradientDecoupledDSR(**kw).to(dev)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    qraw = np.load(config.query_data_path, allow_pickle=True)
    cons_q = torch.tensor(qraw["cons_query"], dtype=torch.float32, device=dev)
    nat_q = torch.tensor(qraw["nat_query"], dtype=torch.float32, device=dev)
    ctx_q = torch.tensor(qraw["ctx_query"], dtype=torch.float32, device=dev)
    null_q = torch.tensor(qraw["null_query"], dtype=torch.float32, device=dev)
    targets = [str(t) for t in (qraw["query_targets"] if "query_targets" in qraw else [f"Q{i}" for i in range(len(cons_q))])]

    with torch.no_grad():
        pred_c, _, pred_s, pred_p, alpha_g, gamma_k = model.forward_decoupled(
            cons_q, nat_q, ctx_q, null_q, vt_t, vt_t, s_norm_t, lam_prior
        )
        pred_np = (pred_c + b_mean).detach().cpu().numpy()
        pred_s_np = pred_s.detach().cpu().numpy()
        pred_p_np = pred_p.detach().cpu().numpy()
        alpha_np = alpha_g.detach().cpu().numpy()
        gamma_np = gamma_k.detach().cpu().numpy()

    config.pred_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        config.predictions_path,
        targets=np.array(targets),
        gene_names=np.array(gene_names),
        pred_delta=pred_np.astype(np.float32),
        pred_shared=pred_s_np.astype(np.float32),
        pred_orthogonal=pred_p_np.astype(np.float32),
        conservation_gate=alpha_np.astype(np.float32),
        swpc_gain=gamma_np.astype(np.float32),
    )

    csv_path = config.pred_dir / "top_predicted_responses.csv"
    with csv_path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["target", "l2_norm", "top_upregulated", "top_downregulated"])
        for i, tgt in enumerate(targets):
            v = pred_np[i]
            up_idx = np.argsort(-v)[: config.top_k]
            dn_idx = np.argsort(v)[: config.top_k]
            w.writerow(
                [
                    tgt,
                    f"{float(np.linalg.norm(v)):.4f}",
                    ";".join(f"{gene_names[j]}:{v[j]:+.3f}" for j in up_idx),
                    ";".join(f"{gene_names[j]}:{v[j]:+.3f}" for j in dn_idx),
                ]
            )

    summary: Dict[str, object] = {
        "n_targets": len(targets),
        "n_genes": len(gene_names),
        "predictions_npz": str(config.predictions_path),
        "summary_csv": str(csv_path),
    }
    if config.target:
        if config.target not in targets:
            raise KeyError(f"Target '{config.target}' not found in query bundle ({targets[:5]}...)")
        ti = targets.index(config.target)
        v = pred_np[ti]
        summary["selected_target"] = {
            "target": config.target,
            "l2_norm": float(np.linalg.norm(v)),
            "top_upregulated": [(gene_names[j], float(v[j])) for j in np.argsort(-v)[: config.top_k]],
            "top_downregulated": [(gene_names[j], float(v[j])) for j in np.argsort(v)[: config.top_k]],
        }
    logger.info("Stage 3 complete: predicted %d targets x %d genes -> %s", len(targets), len(gene_names), config.predictions_path)
    return summary


def run_flow_ot(config: FlowOTConfig) -> Path:
    """Stage 4: Train and sample state-conditioned Sinkhorn OT-CFM single-cell distributions."""
    set_seed(config.seed)
    dev = resolve_device(config.device)

    if config.singlecell_data_path is None or not Path(config.singlecell_data_path).exists():
        raise FileNotFoundError(f"Single-cell bundle not found: {config.singlecell_data_path}")
    pred_file = config.predictions_file or config.predictions_path
    if not Path(pred_file).exists():
        raise FileNotFoundError(f"Predictions file not found: {pred_file}. Run `predict` first.")

    sc = np.load(config.singlecell_data_path, allow_pickle=True)
    pr = np.load(pred_file, allow_pickle=True)

    ctrl_pca = torch.tensor(sc["ctrl_pca"], dtype=torch.float32, device=dev)
    ctrl_state = torch.tensor(sc["ctrl_state"], dtype=torch.float32, device=dev)
    pca_proj = torch.tensor(sc["pca_proj"], dtype=torch.float32, device=dev)
    u_plur = torch.tensor(sc["u_plur_hat"], dtype=torch.float32, device=dev)
    pred_delta = torch.tensor(pr["pred_delta"], dtype=torch.float32, device=dev)
    targets = [str(t) for t in pr["targets"]]

    sc_dim = ctrl_pca.shape[1]
    state_dim = ctrl_state.shape[1]
    flow = StemRouteFlowOT(
        u_plur_hat=u_plur,
        z_dim=sc_dim,
        state_dim=state_dim,
        cond_dim=sc_dim,
        cov_rank=min(8, sc_dim),
        hidden=128,
    ).to(dev)
    opt = torch.optim.AdamW(flow.parameters(), lr=config.lr, weight_decay=1e-4)

    n_ctrl = ctrl_pca.shape[0]
    bs = min(config.batch_size, n_ctrl)
    deltas_pca = pred_delta @ pca_proj.T  # [P, sc_dim]

    flow.train()
    for _ in range(config.epochs):
        pi = int(np.random.randint(0, deltas_pca.shape[0]))
        idx = torch.randperm(n_ctrl, device=dev)[:bs]
        z0 = ctrl_pca[idx]
        s0 = ctrl_state[idx]
        d_1 = deltas_pca[pi]
        z1 = z0 + d_1.unsqueeze(0) + 0.05 * torch.randn_like(z0)
        perm = sinkhorn_ot_match(z0, z1, eps=config.sinkhorn_eps)
        z1_ot = z1[perm]
        t_val = float(np.random.uniform(0.05, 0.95))
        zt = (1.0 - t_val) * z0 + t_val * z1_ot
        v_pred = flow.velocity(zt, t_val, s0, d_1, d_1)
        loss = torch.mean((v_pred - (z1_ot - z0)) ** 2)
        opt.zero_grad()
        loss.backward()
        opt.step()

    flow.eval()
    n_sample = min(config.n_cells, n_ctrl)
    sampled_clouds = []
    with torch.no_grad():
        z0_s = ctrl_pca[:n_sample]
        s0_s = ctrl_state[:n_sample]
        for pi in range(deltas_pca.shape[0]):
            d_1 = deltas_pca[pi]
            z_hat = flow.integrate(z0_s, s0_s, d_1, d_1, n_steps=config.n_steps)
            sampled_clouds.append(z_hat.detach().cpu().numpy())

    config.flow_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"state_dict": flow.state_dict(), "z_dim": sc_dim, "state_dim": state_dim, "u_plur_hat": u_plur.cpu().numpy()},
        config.flow_ckpt_path,
    )
    cloud_path = config.flow_dir / "sampled_singlecell_clouds.npz"
    np.savez_compressed(
        cloud_path,
        targets=np.array(targets),
        perturbed_pca=np.stack(sampled_clouds, axis=0).astype(np.float32),
    )
    logger.info("Stage 4 complete: saved OT-CFM model & %d single-cell clouds -> %s", len(targets), cloud_path)
    return cloud_path


def run_prepare_data(config: PrepareDataConfig) -> Path:
    """Stage 0: Convert raw `.h5ad` AnnData into a leak-free StemRoute `.npz` bundle."""
    if config.h5ad_path is None:
        raise FileNotFoundError("Please supply `--h5ad-path` for `prepare-data`.")
    return prepare_h5ad_to_bundle(
        h5ad_path=config.h5ad_path,
        out_npz=config.prepared_bundle_path,
        pert_key=config.pert_key,
        ctrl_label=config.ctrl_label,
        batch_key=config.batch_key,
        layer=config.layer,
        gene_symbol_key=config.gene_symbol_key,
        n_top_genes=config.n_top_genes,
        pca_dim=config.pca_dim,
        val_frac=config.val_frac,
        query_frac=config.query_frac,
        query_targets=config.query_targets,
        min_cells_per_target=config.min_cells_per_target,
        seed=config.seed,
    )


def run_report(config: ReportConfig) -> Path:
    """Stage 5: Build standalone interactive HTML report for a StemRoute run."""
    return generate_html_report(project_dir=config.project_dir, out_dir=config.report_dir, top_k=config.top_k)


def run_quick_mode(config: QuickModeConfig) -> Dict[str, object]:
    """Run all StemRoute stages sequentially in one command (`stemroute quick-mode`)."""
    config.project_dir.mkdir(parents=True, exist_ok=True)
    input_npz = config.input_npz
    if config.h5ad_path is not None:
        input_npz = run_prepare_data(
            PrepareDataConfig(
                workdir=config.workdir,
                project_name=config.project_name,
                device=config.device,
                seed=config.seed,
                h5ad_path=config.h5ad_path,
                pert_key=config.pert_key,
                ctrl_label=config.ctrl_label,
                batch_key=config.batch_key,
                layer=config.layer,
                gene_symbol_key=config.gene_symbol_key,
                n_top_genes=config.n_top_genes,
            )
        )
    elif config.demo or input_npz is None:
        input_npz = create_demo_dataset(config.project_dir / "demo_input.npz", seed=config.seed)

    run_pretrain_basis(
        PretrainBasisConfig(
            workdir=config.workdir,
            project_name=config.project_name,
            device=config.device,
            seed=config.seed,
            pretrain_matrix_path=input_npz,
            rank=config.rank,
        )
    )
    run_train_router(
        TrainRouterConfig(
            workdir=config.workdir,
            project_name=config.project_name,
            device=config.device,
            seed=config.seed,
            train_data_path=input_npz,
            epochs=config.router_epochs,
        )
    )
    pred_summary = run_predict(
        PredictConfig(
            workdir=config.workdir,
            project_name=config.project_name,
            device=config.device,
            seed=config.seed,
            query_data_path=input_npz,
            top_k=config.top_k,
        )
    )
    cloud_path = run_flow_ot(
        FlowOTConfig(
            workdir=config.workdir,
            project_name=config.project_name,
            device=config.device,
            seed=config.seed,
            singlecell_data_path=input_npz,
            epochs=config.flow_epochs,
            n_cells=config.n_cells,
        )
    )
    report_html = run_report(
        ReportConfig(
            workdir=config.workdir,
            project_name=config.project_name,
            device=config.device,
            seed=config.seed,
            top_k=config.top_k,
        )
    )
    manifest = {
        "project_dir": str(config.project_dir),
        "input_bundle": str(input_npz),
        "basis": str(config.basis_path),
        "router_checkpoint": str(config.router_ckpt_path),
        "predictions": pred_summary,
        "flow_ot_clouds": str(cloud_path),
        "html_report": str(report_html),
    }
    manifest_path = config.project_dir / "run_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    logger.info("Quick-mode complete! Run manifest -> %s", manifest_path)
    return manifest
