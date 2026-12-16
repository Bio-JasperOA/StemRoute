"""Hardened modular execution pipeline for StemRoute (zero interactive web servers).

Implements deterministic, validated, atomically-written stages:
  0. `run_prepare_data`   : Stream `.h5ad` in chunks -> leak-free `.npz` bundle.
  1. `run_pretrain_basis` : Extract orthonormal shared basis V_S & spectrum.
  2. `run_train_router`   : Fit OrthogonalGradientDecoupledDSR (S (+) S^perp) + SWPC.
  3. `run_predict`        : Predict perturbation shifts Delta_p + orthogonality QC -> NPZ/CSV.
  4. `run_flow_ot`        : Fit & integrate Sinkhorn OT-CFM single-cell flows -> NPZ.
  5. `run_quick_mode`     : Execute full pipeline & write `qc_metrics.json` + `run_manifest.json`.
"""

from __future__ import annotations

import csv
import json
import logging
import os
import tempfile
import time
from pathlib import Path
from typing import Dict, Sequence

import numpy as np
import torch

from .config import (
    FlowOTConfig,
    PredictConfig,
    PrepareDataConfig,
    PretrainBasisConfig,
    QuickModeConfig,
    TrainRouterConfig,
)
from .dsr import OrthogonalGradientDecoupledDSR, orthogonal_gradient_decoupled_loss
from .e2e_model import compute_train_vcyc_basis
from .flow_ot import StemRouteFlowOT, sinkhorn_ot_match
from .io_h5ad import atomic_savez_compressed, prepare_h5ad_to_bundle

logger = logging.getLogger("stemroute")


def atomic_write_text(path: Path, text: str) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.stem}_", suffix=path.suffix, dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)
        raise
    return path


def _validate_finite(name: str, arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float32)
    if not np.all(np.isfinite(a)):
        bad = int(np.size(a) - np.isfinite(a).sum())
        raise ValueError(f"Input tensor '{name}' contains {bad} NaN/Inf values.")
    return a


def _require_keys(npz_obj, keys: Sequence[str], context: str) -> None:
    missing = [k for k in keys if k not in npz_obj]
    if missing:
        raise KeyError(f"Missing required keys {missing} in {context}. Available keys: {list(npz_obj.keys())}")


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
    """Create a self-contained synthetic multi-channel perturbation dataset (.npz)."""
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
    tr, va, qu = _make_split(n_tr), _make_split(n_val), _make_split(n_query)

    gene_names = np.array([f"GENE_{i:03d}" for i in range(n_genes)])
    query_targets = np.array([f"TARGET_{i:02d}" for i in range(n_query)])
    lam_prior = np.linspace(0.15, 0.90, n_genes, dtype=np.float32)

    ctrl_pca = rng.normal(scale=0.6, size=(n_ctrl_cells, sc_dim)).astype(np.float32)
    ctrl_state = rng.normal(scale=0.5, size=(n_ctrl_cells, state_dim)).astype(np.float32)
    pca_proj = rng.normal(scale=0.25, size=(sc_dim, n_genes)).astype(np.float32)
    u_plur_hat = rng.normal(size=(sc_dim,)).astype(np.float32)
    u_plur_hat /= np.linalg.norm(u_plur_hat) + 1e-8

    atomic_savez_compressed(
        Path(out_path),
        pretrain_deltas=pre_y,
        cons_train=tr["cons"],
        nat_train=tr["nat"],
        ctx_train=tr["t_ctx"],
        null_train=tr["n_feat"],
        y_train=tr["y"],
        train_targets=np.array([f"TRAIN_{i:02d}" for i in range(n_tr)]),
        cons_val=va["cons"],
        nat_val=va["nat"],
        ctx_val=va["t_ctx"],
        null_val=va["n_feat"],
        y_val=va["y"],
        val_targets=np.array([f"VAL_{i:02d}" for i in range(n_val)]),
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
    return Path(out_path)


def run_prepare_data(config: PrepareDataConfig) -> Path:
    """Stage 0: Stream raw `.h5ad` AnnData into a leak-free StemRoute `.npz` bundle."""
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
        chunk_size=config.chunk_size,
        seed=config.seed,
    )


def run_pretrain_basis(config: PretrainBasisConfig) -> Dict[str, object]:
    """Stage 1: Extract orthonormal shared-subspace basis V_S and singular spectrum."""
    t0 = time.perf_counter()
    set_seed(config.seed)
    if config.pretrain_matrix_path is None or not Path(config.pretrain_matrix_path).exists():
        raise FileNotFoundError(
            "Pretraining matrix (.npz with `pretrain_deltas`) not found. "
            "Pass `--pretrain-matrix-path` or run `stemroute quick-mode --demo`."
        )

    data = np.load(config.pretrain_matrix_path, allow_pickle=True)
    key = "pretrain_deltas" if "pretrain_deltas" in data else "y_train"
    if key not in data:
        raise KeyError(f"Expected 'pretrain_deltas' or 'y_train' in {config.pretrain_matrix_path}")
    mat = _validate_finite(key, data[key])
    if mat.ndim != 2 or mat.shape[0] < 2 or mat.shape[1] < 2:
        raise ValueError(f"Pretraining matrix must be 2D (>=2 x >=2); got {mat.shape}")

    mat_c = mat - mat.mean(axis=0, keepdims=True)
    _, s_vals, vt = np.linalg.svd(mat_c, full_matrices=False)
    k = min(int(config.rank), vt.shape[0], mat.shape[1] - 1)
    vt_k = vt[:k].astype(np.float32)
    s_norm = (s_vals[:k] / max(float(s_vals[0]), 1e-8)).astype(np.float32)
    orthonorm_err = float(np.max(np.abs(vt_k @ vt_k.T - np.eye(k, dtype=np.float32))))

    atomic_savez_compressed(config.basis_path, vt_shared=vt_k, s_norm=s_norm)
    elapsed = round(time.perf_counter() - t0, 3)
    logger.info("Stage 1 complete (%.2fs): basis V_S %s (orthonorm_err=%.2e) -> %s", elapsed, vt_k.shape, orthonorm_err, config.basis_path)
    return {"basis_path": str(config.basis_path), "rank": k, "n_genes": int(mat.shape[1]), "orthonorm_err": orthonorm_err, "elapsed_sec": elapsed}


def run_train_router(config: TrainRouterConfig) -> Dict[str, object]:
    """Stage 2: Train OrthogonalGradientDecoupledDSR (S (+) S^perp) with OGD loss."""
    t0 = time.perf_counter()
    set_seed(config.seed)
    dev = resolve_device(config.device)

    if config.train_data_path is None or not Path(config.train_data_path).exists():
        raise FileNotFoundError(f"Training bundle not found: {config.train_data_path}")
    basis_file = config.basis_file or config.basis_path
    if not Path(basis_file).exists():
        raise FileNotFoundError(f"Shared basis file not found: {basis_file}. Run `pretrain-basis` first.")

    raw = np.load(config.train_data_path, allow_pickle=True)
    _require_keys(raw, ("cons_train", "nat_train", "ctx_train", "null_train", "y_train"), str(config.train_data_path))
    bdata = np.load(basis_file, allow_pickle=True)
    _require_keys(bdata, ("vt_shared", "s_norm"), str(basis_file))

    # Strict disjoint split audit when target names are present
    split_overlap = 0
    if "train_targets" in raw and "query_targets" in raw:
        split_overlap += len(set(map(str, raw["train_targets"])) & set(map(str, raw["query_targets"])))
    if "val_targets" in raw and "query_targets" in raw:
        split_overlap += len(set(map(str, raw["val_targets"])) & set(map(str, raw["query_targets"])))
    if split_overlap > 0:
        raise ValueError(f"Zero-leakage violation detected: {split_overlap} overlapping targets between train/val and query splits!")

    vt_np = _validate_finite("vt_shared", bdata["vt_shared"])
    s_norm_np = _validate_finite("s_norm", bdata["s_norm"])
    cons_tr = torch.tensor(_validate_finite("cons_train", raw["cons_train"]), device=dev)
    nat_tr = torch.tensor(_validate_finite("nat_train", raw["nat_train"]), device=dev)
    ctx_tr = torch.tensor(_validate_finite("ctx_train", raw["ctx_train"]), device=dev)
    null_tr = torch.tensor(_validate_finite("null_train", raw["null_train"]), device=dev)
    y_tr = torch.tensor(_validate_finite("y_train", raw["y_train"]), device=dev)

    if y_tr.shape[1] != vt_np.shape[1]:
        raise ValueError(f"Gene dimension mismatch: y_train has {y_tr.shape[1]} genes vs basis {vt_np.shape[1]}.")

    b_mean = y_tr.mean(dim=0)
    y_tr_c = y_tr - b_mean
    n_genes, n_spec, n_cons, d_ctx, d_null = y_tr.shape[1], vt_np.shape[0], cons_tr.shape[1], ctx_tr.shape[1], null_tr.shape[2]

    vt_t = torch.tensor(vt_np, device=dev)
    s_norm_t = torch.tensor(s_norm_np, device=dev)
    lam_prior = (
        torch.tensor(_validate_finite("lam_prior", raw["lam_prior"]), device=dev)
        if "lam_prior" in raw
        else torch.full((n_genes,), 0.5, dtype=torch.float32, device=dev)
    )
    tr_idx = np.asarray(raw["train_idx"], dtype=np.int64) if "train_idx" in raw else np.full((y_tr.shape[0],), -1, dtype=np.int64)
    _, v_cyc = compute_train_vcyc_basis(y_tr.detach().cpu().numpy(), tr_idx, k_start=2, k_end=2 + min(config.vcyc_rank, max(1, n_genes // 8)))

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
            loss_s, loss_p = orthogonal_gradient_decoupled_loss(y_s, y_p, y_tr_c[idx], vt_t, tau=config.temperature)
            loss = loss_s + loss_p
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite loss encountered during StemRoute-DSR-OGD training.")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            last_loss = float(loss.item())

    val_rmse, val_mae = None, None
    if "cons_val" in raw and "y_val" in raw:
        model.eval()
        with torch.no_grad():
            pred_va_c, _, _, _, _, _ = model.forward_decoupled(
                torch.tensor(_validate_finite("cons_val", raw["cons_val"]), device=dev),
                torch.tensor(_validate_finite("nat_val", raw["nat_val"]), device=dev),
                torch.tensor(_validate_finite("ctx_val", raw["ctx_val"]), device=dev),
                torch.tensor(_validate_finite("null_val", raw["null_val"]), device=dev),
                vt_t, vt_t, s_norm_t, lam_prior,
            )
            y_va = torch.tensor(_validate_finite("y_val", raw["y_val"]), device=dev)
            diff = pred_va_c + b_mean - y_va
            val_rmse = float(torch.sqrt(torch.mean(diff ** 2)).item())
            val_mae = float(torch.mean(torch.abs(diff)).item())

    config.router_dir.mkdir(parents=True, exist_ok=True)
    fd, tmp_ckpt = tempfile.mkstemp(prefix=".stemroute_dsr_", suffix=".pt", dir=str(config.router_dir))
    os.close(fd)
    try:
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
                "val_mae": val_mae,
            },
            tmp_ckpt,
        )
        os.replace(tmp_ckpt, config.router_ckpt_path)
    except Exception:
        if os.path.exists(tmp_ckpt):
            os.remove(tmp_ckpt)
        raise

    elapsed = round(time.perf_counter() - t0, 3)
    logger.info(
        "Stage 2 complete (%.2fs): checkpoint -> %s (train_loss=%.4f%s)",
        elapsed, config.router_ckpt_path, last_loss,
        f", val_rmse={val_rmse:.4f}" if val_rmse is not None else "",
    )
    return {
        "checkpoint_path": str(config.router_ckpt_path),
        "train_loss": round(last_loss, 6),
        "val_rmse": round(val_rmse, 6) if val_rmse is not None else None,
        "val_mae": round(val_mae, 6) if val_mae is not None else None,
        "split_overlap_targets": split_overlap,
        "elapsed_sec": elapsed,
    }


def run_predict(config: PredictConfig) -> Dict[str, object]:
    """Stage 3: Predict perturbation response vectors, audit orthogonality & write CSV/NPZ."""
    t0 = time.perf_counter()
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
    _require_keys(qraw, ("cons_query", "nat_query", "ctx_query", "null_query"), str(config.query_data_path))
    cons_q = torch.tensor(_validate_finite("cons_query", qraw["cons_query"]), device=dev)
    nat_q = torch.tensor(_validate_finite("nat_query", qraw["nat_query"]), device=dev)
    ctx_q = torch.tensor(_validate_finite("ctx_query", qraw["ctx_query"]), device=dev)
    null_q = torch.tensor(_validate_finite("null_query", qraw["null_query"]), device=dev)
    targets = [str(t) for t in (qraw["query_targets"] if "query_targets" in qraw else [f"Q{i}" for i in range(len(cons_q))])]

    with torch.no_grad():
        pred_c, _, pred_s, pred_p, alpha_g, gamma_k = model.forward_decoupled(
            cons_q, nat_q, ctx_q, null_q, vt_t, vt_t, s_norm_t, lam_prior
        )
        orth_inner = torch.abs((pred_s * pred_p).sum(dim=-1)).max().item()
        pred_np = (pred_c + b_mean).detach().cpu().numpy()
        pred_s_np = pred_s.detach().cpu().numpy()
        pred_p_np = pred_p.detach().cpu().numpy()
        alpha_np = alpha_g.detach().cpu().numpy()
        gamma_np = gamma_k.detach().cpu().numpy()

    atomic_savez_compressed(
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
    lines = ["target,l2_norm,shared_energy_frac,orth_energy_frac,top_upregulated,top_downregulated"]
    for i, tgt in enumerate(targets):
        v = pred_np[i]
        es = float(np.sum(pred_s_np[i] ** 2))
        ep = float(np.sum(pred_p_np[i] ** 2))
        etot = max(es + ep, 1e-12)
        up_idx = np.argsort(-v)[: config.top_k]
        dn_idx = np.argsort(v)[: config.top_k]
        up_s = ";".join(f"{gene_names[j]}:{v[j]:+.3f}" for j in up_idx)
        dn_s = ";".join(f"{gene_names[j]}:{v[j]:+.3f}" for j in dn_idx)
        lines.append(f"{tgt},{float(np.linalg.norm(v)):.4f},{es/etot:.4f},{ep/etot:.4f},\"{up_s}\",\"{dn_s}\"")
    atomic_write_text(csv_path, "\n".join(lines) + "\n")

    elapsed = round(time.perf_counter() - t0, 3)
    summary: Dict[str, object] = {
        "n_targets": len(targets),
        "n_genes": len(gene_names),
        "max_orthogonality_residual": float(orth_inner),
        "predictions_npz": str(config.predictions_path),
        "summary_csv": str(csv_path),
        "elapsed_sec": elapsed,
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
    logger.info("Stage 3 complete (%.2fs): %d targets x %d genes (max|<y_S,y_P>|=%.2e) -> %s", elapsed, len(targets), len(gene_names), orth_inner, config.predictions_path)
    return summary


def run_flow_ot(config: FlowOTConfig) -> Dict[str, object]:
    """Stage 4: Train and sample state-conditioned Sinkhorn OT-CFM single-cell distributions."""
    t0 = time.perf_counter()
    set_seed(config.seed)
    dev = resolve_device(config.device)

    if config.singlecell_data_path is None or not Path(config.singlecell_data_path).exists():
        raise FileNotFoundError(f"Single-cell bundle not found: {config.singlecell_data_path}")
    pred_file = config.predictions_file or config.predictions_path
    if not Path(pred_file).exists():
        raise FileNotFoundError(f"Predictions file not found: {pred_file}. Run `predict` first.")

    sc = np.load(config.singlecell_data_path, allow_pickle=True)
    _require_keys(sc, ("ctrl_pca", "ctrl_state", "pca_proj", "u_plur_hat"), str(config.singlecell_data_path))
    pr = np.load(pred_file, allow_pickle=True)
    _require_keys(pr, ("pred_delta", "targets"), str(pred_file))

    ctrl_pca = torch.tensor(_validate_finite("ctrl_pca", sc["ctrl_pca"]), device=dev)
    ctrl_state = torch.tensor(_validate_finite("ctrl_state", sc["ctrl_state"]), device=dev)
    pca_proj = torch.tensor(_validate_finite("pca_proj", sc["pca_proj"]), device=dev)
    u_plur = torch.tensor(_validate_finite("u_plur_hat", sc["u_plur_hat"]), device=dev)
    pred_delta = torch.tensor(_validate_finite("pred_delta", pr["pred_delta"]), device=dev)
    targets = [str(t) for t in pr["targets"]]

    sc_dim, state_dim = ctrl_pca.shape[1], ctrl_state.shape[1]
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
    deltas_pca = pred_delta @ pca_proj.T

    flow.train()
    last_loss = 0.0
    for _ in range(config.epochs):
        pi = int(np.random.randint(0, deltas_pca.shape[0]))
        idx = torch.randperm(n_ctrl, device=dev)[:bs]
        z0, s0, d_1 = ctrl_pca[idx], ctrl_state[idx], deltas_pca[pi]
        z1 = z0 + d_1.unsqueeze(0) + 0.05 * torch.randn_like(z0)
        perm = sinkhorn_ot_match(z0, z1, eps=config.sinkhorn_eps)
        z1_ot = z1[perm]
        t_val = float(np.random.uniform(0.05, 0.95))
        zt = (1.0 - t_val) * z0 + t_val * z1_ot
        v_pred = flow.velocity(zt, t_val, s0, d_1, d_1)
        loss = torch.mean((v_pred - (z1_ot - z0)) ** 2)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(flow.parameters(), 2.0)
        opt.step()
        last_loss = float(loss.item())

    flow.eval()
    n_sample = min(config.n_cells, n_ctrl)
    sampled_clouds = []
    with torch.no_grad():
        z0_s, s0_s = ctrl_pca[:n_sample], ctrl_state[:n_sample]
        for pi in range(deltas_pca.shape[0]):
            d_1 = deltas_pca[pi]
            z_hat = flow.integrate(z0_s, s0_s, d_1, d_1, n_steps=config.n_steps)
            sampled_clouds.append(z_hat.detach().cpu().numpy())

    config.flow_dir.mkdir(parents=True, exist_ok=True)
    fd, tmp_pt = tempfile.mkstemp(prefix=".stemroute_flow_", suffix=".pt", dir=str(config.flow_dir))
    os.close(fd)
    try:
        torch.save(
            {"state_dict": flow.state_dict(), "z_dim": sc_dim, "state_dim": state_dim, "u_plur_hat": u_plur.cpu().numpy()},
            tmp_pt,
        )
        os.replace(tmp_pt, config.flow_ckpt_path)
    except Exception:
        if os.path.exists(tmp_pt):
            os.remove(tmp_pt)
        raise

    cloud_path = config.flow_dir / "sampled_singlecell_clouds.npz"
    atomic_savez_compressed(
        cloud_path,
        targets=np.array(targets),
        perturbed_pca=np.stack(sampled_clouds, axis=0).astype(np.float32),
    )
    elapsed = round(time.perf_counter() - t0, 3)
    logger.info("Stage 4 complete (%.2fs): OT-CFM model & %d clouds (%d cells each) -> %s", elapsed, len(targets), n_sample, cloud_path)
    return {
        "flow_checkpoint": str(config.flow_ckpt_path),
        "clouds_npz": str(cloud_path),
        "n_targets": len(targets),
        "n_cells": n_sample,
        "final_ot_loss": round(last_loss, 6),
        "elapsed_sec": elapsed,
    }


def run_quick_mode(config: QuickModeConfig) -> Dict[str, object]:
    """Run all StemRoute stages sequentially in one command (`stemroute quick-mode`)."""
    t0 = time.perf_counter()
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

    s1 = run_pretrain_basis(
        PretrainBasisConfig(
            workdir=config.workdir,
            project_name=config.project_name,
            device=config.device,
            seed=config.seed,
            pretrain_matrix_path=input_npz,
            rank=config.rank,
        )
    )
    s2 = run_train_router(
        TrainRouterConfig(
            workdir=config.workdir,
            project_name=config.project_name,
            device=config.device,
            seed=config.seed,
            train_data_path=input_npz,
            epochs=config.router_epochs,
        )
    )
    s3 = run_predict(
        PredictConfig(
            workdir=config.workdir,
            project_name=config.project_name,
            device=config.device,
            seed=config.seed,
            query_data_path=input_npz,
            top_k=config.top_k,
        )
    )
    s4 = run_flow_ot(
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
    qc = {
        "project": config.project_name,
        "seed": config.seed,
        "total_elapsed_sec": round(time.perf_counter() - t0, 3),
        "stage1_basis": s1,
        "stage2_router": s2,
        "stage3_predictions": s3,
        "stage4_flow_ot": s4,
    }
    atomic_write_text(config.qc_metrics_path, json.dumps(qc, indent=2) + "\n")
    manifest = {
        "project_dir": str(config.project_dir),
        "input_bundle": str(input_npz),
        "basis": str(config.basis_path),
        "router_checkpoint": str(config.router_ckpt_path),
        "predictions": s3,
        "flow_ot_clouds": s4["clouds_npz"],
        "qc_metrics": str(config.qc_metrics_path),
    }
    atomic_write_text(config.project_dir / "run_manifest.json", json.dumps(manifest, indent=2) + "\n")
    logger.info("Quick-mode complete (%.2fs)! QC metrics -> %s", qc["total_elapsed_sec"], config.qc_metrics_path)
    return manifest
