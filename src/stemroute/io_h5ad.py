"""Native AnnData (.h5ad) ingestion and leak-free preprocessing for StemRoute.

Reads standard single-cell perturbation `.h5ad` files via `anndata` (when
installed) or directly through `h5py` + `scipy.sparse` (supporting dense,
CSR, and CSC expression matrices as well as modern AnnData categorical `obs`
and `var` encodings).

Preprocessing strictly prevents held-out target leakage:
  - Batch-matched control subtraction per `(target, batch)` lane.
  - Gene-universe selection, control PCA manifold, basal cell-state covariates,
    and gene-coexpression graph priors computed solely on control cells and
    training targets (zero validation or query response leakage).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import h5py
import numpy as np
from scipy import sparse

logger = logging.getLogger("stemroute")

PLURIPOTENCY_MARKERS = ("POU5F1", "NANOG", "SOX2", "DPPA4", "ZFP42", "TDGF1", "DNMT3B", "LIN28A")
CELL_CYCLE_MARKERS = ("MKI67", "TOP2A", "CDK1", "CCNB1", "PCNA", "UBE2C", "HMGB2", "TYMS")
STRESS_MARKERS = ("CDKN1A", "MDM2", "GADD45A", "BTG2", "ATF4", "DDIT3", "HSPA5", "BAX")


def _decode_str_array(arr: np.ndarray) -> np.ndarray:
    out = []
    for x in arr:
        if isinstance(x, (bytes, np.bytes_)):
            out.append(x.decode("utf-8", errors="replace"))
        else:
            out.append(str(x))
    return np.asarray(out, dtype=object)


def _read_h5_obs_col(group: h5py.Group, key: str) -> np.ndarray:
    if key not in group:
        raise KeyError(f"Column '{key}' not found in .h5ad group '{group.name}'. Available: {list(group.keys())}")
    item = group[key]
    if isinstance(item, h5py.Group) and "categories" in item and "codes" in item:
        cats = _decode_str_array(item["categories"][:])
        codes = np.asarray(item["codes"][:], dtype=np.int64)
        return np.array([cats[c] if 0 <= c < len(cats) else "NA" for c in codes], dtype=object)
    raw = item[:]
    # Older AnnData categorical encoding using __categories
    if "__categories" in group and key in group["__categories"]:
        cats = _decode_str_array(group["__categories"][key][:])
        codes = np.asarray(raw, dtype=np.int64)
        return np.array([cats[c] if 0 <= c < len(cats) else "NA" for c in codes], dtype=object)
    return _decode_str_array(raw)


def _read_h5_matrix(node) -> sparse.csr_matrix | np.ndarray:
    if isinstance(node, h5py.Dataset):
        return np.asarray(node[:], dtype=np.float32)
    enc = node.attrs.get("encoding-type", "")
    if isinstance(enc, bytes):
        enc = enc.decode("utf-8", errors="ignore")
    shape = tuple(int(v) for v in node.attrs["shape"])
    data = np.asarray(node["data"][:], dtype=np.float32)
    indices = np.asarray(node["indices"][:], dtype=np.int32)
    indptr = np.asarray(node["indptr"][:], dtype=np.int64)
    if "csc" in str(enc).lower():
        return sparse.csc_matrix((data, indices, indptr), shape=shape).tocsr()
    return sparse.csr_matrix((data, indices, indptr), shape=shape)


def load_h5ad_matrix(
    h5ad_path: Path,
    pert_key: str = "target_gene",
    batch_key: Optional[str] = None,
    layer: Optional[str] = None,
    gene_symbol_key: Optional[str] = None,
) -> Tuple[sparse.csr_matrix | np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load expression matrix, gene names, perturbation labels, and batch labels from `.h5ad`."""
    h5ad_path = Path(h5ad_path)
    if not h5ad_path.exists():
        raise FileNotFoundError(f"Input .h5ad file not found: {h5ad_path}")

    with h5py.File(h5ad_path, "r") as fh:
        if layer is not None:
            if "layers" not in fh or layer not in fh["layers"]:
                raise KeyError(f"Layer '{layer}' not found in {h5ad_path}")
            X = _read_h5_matrix(fh["layers"][layer])
        else:
            X = _read_h5_matrix(fh["X"])

        obs = fh["obs"]
        var = fh["var"]
        pert = _read_h5_obs_col(obs, pert_key)
        if batch_key and batch_key in obs:
            batch = _read_h5_obs_col(obs, batch_key)
        else:
            batch = np.full(len(pert), "batch_0", dtype=object)

        if gene_symbol_key and gene_symbol_key in var:
            genes = _read_h5_obs_col(var, gene_symbol_key)
        else:
            idx_key = var.attrs.get("_index", "_index")
            if isinstance(idx_key, bytes):
                idx_key = idx_key.decode("utf-8", errors="ignore")
            if idx_key not in var:
                for cand in ("_index", "gene_name", "gene_symbol", "feature_name", "index"):
                    if cand in var:
                        idx_key = cand
                        break
            genes = _read_h5_obs_col(var, idx_key)

    return X, genes.astype(str), pert.astype(str), batch.astype(str)


def _normalize_log1p_cp10k(X: sparse.csr_matrix | np.ndarray, target_sum: float = 1e4) -> np.ndarray:
    """Normalize raw counts to log1p(CP10K); preserve already log-normalized matrices."""
    X_dense = X.toarray().astype(np.float32) if sparse.issparse(X) else np.asarray(X, dtype=np.float32).copy()
    max_val = float(np.nanmax(X_dense)) if X_dense.size > 0 else 0.0
    is_integer_like = bool(np.allclose(X_dense[: min(64, len(X_dense))], np.round(X_dense[: min(64, len(X_dense))]), atol=1e-3))
    if max_val > 25.0 or (is_integer_like and max_val > 10.0):
        row_sums = X_dense.sum(axis=1, keepdims=True)
        row_sums = np.where(row_sums > 0, row_sums, 1.0)
        X_dense = np.log1p((X_dense / row_sums) * float(target_sum))
    return X_dense


def _score_program(X_norm: np.ndarray, gene_names: np.ndarray, markers: Sequence[str], fallback_idx: int) -> np.ndarray:
    name_to_idx = {str(g).upper(): i for i, g in enumerate(gene_names)}
    hits = [name_to_idx[m] for m in markers if m in name_to_idx]
    if hits:
        s = X_norm[:, hits].mean(axis=1)
    else:
        s = X_norm[:, fallback_idx % X_norm.shape[1]]
    std = float(np.std(s))
    return ((s - float(np.mean(s))) / (std if std > 1e-6 else 1.0)).astype(np.float32)


def prepare_h5ad_to_bundle(
    h5ad_path: Path,
    out_npz: Path,
    pert_key: str = "target_gene",
    ctrl_label: str = "non-targeting",
    batch_key: Optional[str] = None,
    layer: Optional[str] = None,
    gene_symbol_key: Optional[str] = None,
    n_top_genes: int = 2500,
    pca_dim: int = 32,
    val_frac: float = 0.15,
    query_frac: float = 0.20,
    query_targets: Optional[Sequence[str]] = None,
    min_cells_per_target: int = 5,
    max_ctrl_cells: int = 2000,
    seed: int = 42,
) -> Path:
    """Convert raw single-cell `.h5ad` perturbation data into a leak-free StemRoute `.npz` bundle."""
    rng = np.random.default_rng(seed)
    X_raw, all_genes, pert_labels, batch_labels = load_h5ad_matrix(
        h5ad_path=h5ad_path,
        pert_key=pert_key,
        batch_key=batch_key,
        layer=layer,
        gene_symbol_key=gene_symbol_key,
    )
    X_norm = _normalize_log1p_cp10k(X_raw)
    n_cells, n_all_genes = X_norm.shape
    logger.info("Loaded .h5ad %s: %d cells x %d genes", h5ad_path.name, n_cells, n_all_genes)

    ctrl_mask = pert_labels == ctrl_label
    if int(ctrl_mask.sum()) < 2:
        raise ValueError(
            f"Control label '{ctrl_label}' has only {int(ctrl_mask.sum())} cells in obs['{pert_key}']. "
            f"Available labels (sample): {list(np.unique(pert_labels)[:10])}"
        )

    # Identify valid perturbation targets with sufficient cell counts
    uniq_p, counts_p = np.unique(pert_labels[~ctrl_mask], return_counts=True)
    valid_targets = [str(t) for t, c in zip(uniq_p, counts_p) if int(c) >= int(min_cells_per_target)]
    if len(valid_targets) < 6:
        raise ValueError(f"Need at least 6 perturbation targets with >= {min_cells_per_target} cells; found {len(valid_targets)}.")

    # Select leak-free gene universe from control cell dispersion + target symbols
    X_ctrl_all = X_norm[ctrl_mask]
    ctrl_var = np.var(X_ctrl_all, axis=0)
    ctrl_mean = np.mean(X_ctrl_all, axis=0)
    k_genes = min(int(n_top_genes), n_all_genes)
    top_idx = list(np.argsort(-ctrl_var)[:k_genes])
    gene_to_i = {str(g): i for i, g in enumerate(all_genes)}
    must_keep = [gene_to_i[t] for t in valid_targets if t in gene_to_i]
    for mi in must_keep:
        if mi not in top_idx and len(top_idx) > 0:
            top_idx[-1] = mi
    sel_idx = np.array(sorted(set(top_idx)), dtype=np.int64)
    X_sel = X_norm[:, sel_idx]
    gene_names = all_genes[sel_idx]
    n_genes = len(gene_names)

    # Batch-matched control subtraction: y_p = sum_b n_{p,b} (mean_{p,b} - mean_{ctrl,b}) / sum_b n_{p,b}
    global_ctrl_mean = X_sel[ctrl_mask].mean(axis=0)
    batch_ctrl_means: Dict[str, np.ndarray] = {}
    for b in np.unique(batch_labels):
        bm = ctrl_mask & (batch_labels == b)
        batch_ctrl_means[str(b)] = X_sel[bm].mean(axis=0) if bm.sum() > 0 else global_ctrl_mean

    deltas = np.zeros((len(valid_targets), n_genes), dtype=np.float32)
    for ti, tgt in enumerate(valid_targets):
        tm = pert_labels == tgt
        tot = 0
        acc = np.zeros(n_genes, dtype=np.float64)
        for b in np.unique(batch_labels[tm]):
            tbm = tm & (batch_labels == b)
            cnt = int(tbm.sum())
            acc += cnt * (X_sel[tbm].mean(axis=0) - batch_ctrl_means[str(b)])
            tot += cnt
        deltas[ti] = (acc / max(tot, 1)).astype(np.float32)

    # Split targets strictly into train / val / query (zero overlap)
    if query_targets:
        q_set = set(str(q) for q in query_targets)
        q_idx = [i for i, t in enumerate(valid_targets) if t in q_set]
        rem_idx = [i for i, t in enumerate(valid_targets) if t not in q_set]
        if not q_idx:
            raise ValueError("None of the requested --query-targets were found among valid targets.")
        perm_rem = rng.permutation(rem_idx)
        n_val = max(1, int(round(len(perm_rem) * val_frac)))
        va_idx = list(perm_rem[:n_val])
        tr_idx_list = list(perm_rem[n_val:])
    else:
        perm = rng.permutation(len(valid_targets))
        n_q = max(2, int(round(len(perm) * query_frac)))
        n_val = max(1, int(round(len(perm) * val_frac)))
        n_tr = len(perm) - n_q - n_val
        if n_tr < 3:
            n_val = 1
            n_q = max(1, len(perm) // 5)
            n_tr = len(perm) - n_q - n_val
        tr_idx_list = list(perm[:n_tr])
        va_idx = list(perm[n_tr : n_tr + n_val])
        q_idx = list(perm[n_tr + n_val :])

    # Construct strictly leak-free control co-expression & basal priors
    X_ctrl = X_sel[ctrl_mask]
    if len(X_ctrl) > max_ctrl_cells:
        c_sub = rng.choice(len(X_ctrl), size=max_ctrl_cells, replace=False)
        X_ctrl_sub = X_ctrl[c_sub]
    else:
        X_ctrl_sub = X_ctrl

    Xc = X_ctrl_sub - X_ctrl_sub.mean(axis=0, keepdims=True)
    norms = np.linalg.norm(Xc, axis=0, keepdims=True) + 1e-6
    X_unit = Xc / norms
    coexpr = (X_unit.T @ X_unit).astype(np.float32)  # (G, G)
    np.fill_diagonal(coexpr, 0.0)

    # Training-only linear kernel propagation (zero val/query target leakage)
    y_tr = deltas[tr_idx_list]
    g2i_sel = {str(g): i for i, g in enumerate(gene_names)}

    def _target_gene_idx(t_list: Sequence[int]) -> np.ndarray:
        return np.array([g2i_sel.get(valid_targets[i], -1) for i in t_list], dtype=np.int64)

    tr_gidx = _target_gene_idx(tr_idx_list)
    va_gidx = _target_gene_idx(va_idx)
    q_gidx = _target_gene_idx(q_idx)

    # Build target-level prior embeddings from control co-expression rows
    def _coexpr_rows(g_indices: np.ndarray) -> np.ndarray:
        out = np.zeros((len(g_indices), n_genes), dtype=np.float32)
        for i, gi in enumerate(g_indices):
            if gi >= 0:
                out[i] = coexpr[gi]
        return out

    Z_tr = _coexpr_rows(tr_gidx)
    Z_va = _coexpr_rows(va_gidx)
    Z_q = _coexpr_rows(q_gidx)

    # Multi-scale analytical RKHS conserved/native branch priors fitted strictly on train targets
    K_tr = Z_tr @ Z_tr.T
    tr_scale = float(np.mean(np.diag(K_tr))) + 1e-5
    K_tr_n = K_tr / tr_scale

    def _ridge_branches(Z_eval: np.ndarray, alphas: Sequence[float]) -> np.ndarray:
        K_ev = (Z_eval @ Z_tr.T) / tr_scale
        branches = []
        for a in alphas:
            w = np.linalg.solve(K_tr_n + a * np.eye(len(y_tr), dtype=np.float32), y_tr)
            branches.append((K_ev @ w).astype(np.float32))
        return np.stack(branches, axis=1)  # (B, K_cons, G)

    alphas_cons = (0.25, 1.0, 4.0, 12.0)
    cons_tr = _ridge_branches(Z_tr, alphas_cons)
    cons_va = _ridge_branches(Z_va, alphas_cons)
    cons_q = _ridge_branches(Z_q, alphas_cons)

    # Native 1-hop coexpression scaled shift
    y_tr_std = np.std(y_tr, axis=0, keepdims=True) + 1e-4
    nat_tr = (Z_tr * y_tr_std).astype(np.float32)
    nat_va = (Z_va * y_tr_std).astype(np.float32)
    nat_q = (Z_q * y_tr_std).astype(np.float32)

    def _build_ctx_and_null(cons_b: np.ndarray, nat_b: np.ndarray, z_b: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        c_mean = cons_b.mean(axis=1)
        c_std = cons_b.std(axis=1)
        ctx = np.stack(
            [
                np.linalg.norm(c_mean, axis=1),
                np.linalg.norm(nat_b, axis=1),
                np.linalg.norm(z_b, axis=1),
                c_std.mean(axis=1),
                np.max(np.abs(c_mean), axis=1),
                np.max(np.abs(nat_b), axis=1),
                (c_mean > 0).mean(axis=1),
                (nat_b > 0).mean(axis=1),
                np.percentile(np.abs(c_mean), 95, axis=1),
                np.percentile(np.abs(nat_b), 95, axis=1),
            ],
            axis=1,
        ).astype(np.float32)
        null_f = np.stack(
            [cons_b[:, 0], cons_b[:, 1], cons_b[:, 2], c_mean, c_std, nat_b],
            axis=-1,
        ).astype(np.float32)
        return ctx, null_f

    ctx_tr, null_tr = _build_ctx_and_null(cons_tr, nat_tr, Z_tr)
    ctx_va, null_va = _build_ctx_and_null(cons_va, nat_va, Z_va)
    ctx_q, null_q = _build_ctx_and_null(cons_q, nat_q, Z_q)

    # Unsupervised basal detection prior for conservation gate initialization
    det_rate = (X_ctrl_sub > 0).mean(axis=0).astype(np.float32)
    lam_prior = np.clip(0.15 + 0.75 * det_rate, 0.05, 0.95).astype(np.float32)

    # Control single-cell PCA manifold & state covariates for Stage 4 OT-CFM
    d_pca = min(int(pca_dim), X_ctrl_sub.shape[0] - 1, n_genes - 1)
    _, _, vt_sc = np.linalg.svd(Xc, full_matrices=False)
    pca_proj = vt_sc[:d_pca].astype(np.float32)  # (d_pca, G)
    ctrl_pca = (Xc @ pca_proj.T).astype(np.float32)

    s_plur = _score_program(X_ctrl_sub, gene_names, PLURIPOTENCY_MARKERS, 0)
    s_cyc = _score_program(X_ctrl_sub, gene_names, CELL_CYCLE_MARKERS, 1)
    s_str = _score_program(X_ctrl_sub, gene_names, STRESS_MARKERS, 2)
    s_mag = ((np.linalg.norm(Xc, axis=1) - float(np.mean(np.linalg.norm(Xc, axis=1)))) / (float(np.std(np.linalg.norm(Xc, axis=1))) + 1e-6)).astype(np.float32)
    ctrl_state = np.stack([s_plur, s_cyc, s_str, s_mag], axis=1).astype(np.float32)

    # Unit pluripotency axis in control PCA space
    u_plur_hat = (ctrl_pca.T @ s_plur).astype(np.float32)
    u_plur_hat /= float(np.linalg.norm(u_plur_hat)) + 1e-8

    out_npz = Path(out_npz)
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz,
        pretrain_deltas=y_tr.astype(np.float32),
        cons_train=cons_tr,
        nat_train=nat_tr,
        ctx_train=ctx_tr,
        null_train=null_tr,
        y_train=y_tr.astype(np.float32),
        train_idx=tr_gidx,
        cons_val=cons_va,
        nat_val=nat_va,
        ctx_val=ctx_va,
        null_val=null_va,
        y_val=deltas[va_idx].astype(np.float32),
        cons_query=cons_q,
        nat_query=nat_q,
        ctx_query=ctx_q,
        null_query=null_q,
        lam_prior=lam_prior,
        gene_names=gene_names,
        query_targets=np.array([valid_targets[i] for i in q_idx]),
        ctrl_pca=ctrl_pca,
        ctrl_state=ctrl_state,
        pca_proj=pca_proj,
        u_plur_hat=u_plur_hat,
    )
    logger.info(
        "Prepared leak-free StemRoute bundle from .h5ad: train=%d, val=%d, query=%d, genes=%d -> %s",
        len(tr_idx_list), len(va_idx), len(q_idx), n_genes, out_npz,
    )
    return out_npz
