"""High-level scikit-learn / scvi-tools style Python library API for StemRoute.

Example:
    >>> import stemroute as sr
    >>> model = sr.StemRoute(rank=64, device="auto")
    >>> model.fit_h5ad("perturb.h5ad", pert_key="target_gene", ctrl_label="non-targeting", batch_key="batch")
    >>> preds = model.predict(["MED19", "REST", "NANOG"], top_k=10)
    >>> cells = model.simulate_cells("MED19", n_cells=200)
    >>> model.save("my_stemroute.pt")
    >>> reloaded = sr.StemRoute.load("my_stemroute.pt")
"""

from __future__ import annotations

import logging
import os
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

import numpy as np
import torch

from .dsr import OrthogonalGradientDecoupledDSR, orthogonal_gradient_decoupled_loss
from .e2e_model import compute_train_vcyc_basis
from .flow_ot import StemRouteFlowOT, sinkhorn_ot_match
from .io_h5ad import prepare_h5ad_to_bundle
from .pipeline import create_demo_dataset, resolve_device, set_seed

logger = logging.getLogger("stemroute")


class StemRoute:
    """High-level estimator wrapping Dual-Subspace OGD Routing and Sinkhorn OT-CFM.

    Supports three fitting entry points:
      - `fit_h5ad(...)`: Stream directly from a single-cell `.h5ad` AnnData file.
      - `fit_matrices(...)`: Fit directly from in-memory NumPy perturbation matrices.
      - `fit_bundle(...)`: Fit from a prepared StemRoute `.npz` bundle.

    Once fitted, `predict(...)`, `predict_dataframe(...)`, `decompose(...)`,
    `get_conservation_gates()`, `simulate_cells(...)`, and `save(...)`/`load(...)`
    operate seamlessly in memory with zero external data dependencies.
    """

    def __init__(
        self,
        rank: int = 64,
        vcyc_rank: int = 4,
        lr: float = 1.5e-3,
        weight_decay: float = 1e-2,
        temperature: float = 0.08,
        device: str = "auto",
        seed: int = 42,
    ) -> None:
        self.rank = int(rank)
        self.vcyc_rank = int(vcyc_rank)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.temperature = float(temperature)
        self.device_str = str(device)
        self.device = resolve_device(device)
        self.seed = int(seed)

        # Fitted state
        self.is_fitted_: bool = False
        self.router_: Optional[OrthogonalGradientDecoupledDSR] = None
        self.flow_: Optional[StemRouteFlowOT] = None
        self.gene_names_: List[str] = []
        self.query_targets_: List[str] = []
        self.qc_metrics_: Dict[str, object] = {}

        # Internal tensors needed for portable zero-shot prediction & OT sampling
        self._vt_shared: Optional[np.ndarray] = None
        self._s_norm: Optional[np.ndarray] = None
        self._v_cyc: Optional[np.ndarray] = None
        self._b_mean: Optional[np.ndarray] = None
        self._lam_prior: Optional[np.ndarray] = None
        self._model_kwargs: Dict[str, int] = {}
        self._query_cache: Dict[str, Dict[str, np.ndarray]] = {}
        self._train_deltas: Optional[np.ndarray] = None
        self._coexpr_matrix: Optional[np.ndarray] = None
        self._train_gidx: Optional[np.ndarray] = None
        self._ctrl_pca: Optional[np.ndarray] = None
        self._ctrl_state: Optional[np.ndarray] = None
        self._pca_proj: Optional[np.ndarray] = None
        self._u_plur_hat: Optional[np.ndarray] = None

    def __repr__(self) -> str:
        status = f"fitted(genes={len(self.gene_names_)}, rank={self._vt_shared.shape[0]})" if self.is_fitted_ and self._vt_shared is not None else "unfitted"
        return f"StemRoute(rank={self.rank}, device='{self.device}', status={status})"

    def _check_fitted(self) -> None:
        if not self.is_fitted_ or self.router_ is None:
            raise RuntimeError("This StemRoute instance is not fitted yet. Call `fit_h5ad`, `fit_matrices`, or `fit_bundle` first.")

    def fit_h5ad(
        self,
        h5ad_path: Union[str, Path],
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
        chunk_size: int = 8192,
        epochs: int = 40,
        batch_size: int = 32,
        fit_flow: bool = True,
        flow_epochs: int = 25,
    ) -> "StemRoute":
        """Stream a single-cell `.h5ad` file and fit StemRoute end-to-end."""
        with tempfile.TemporaryDirectory(prefix="stemroute_fit_") as tmpdir:
            bundle_path = Path(tmpdir) / "prepared.npz"
            prepare_h5ad_to_bundle(
                h5ad_path=Path(h5ad_path),
                out_npz=bundle_path,
                pert_key=pert_key,
                ctrl_label=ctrl_label,
                batch_key=batch_key,
                layer=layer,
                gene_symbol_key=gene_symbol_key,
                n_top_genes=n_top_genes,
                pca_dim=pca_dim,
                val_frac=val_frac,
                query_frac=query_frac,
                query_targets=query_targets,
                min_cells_per_target=min_cells_per_target,
                chunk_size=chunk_size,
                seed=self.seed,
            )
            return self.fit_bundle(
                bundle_path,
                epochs=epochs,
                batch_size=batch_size,
                fit_flow=fit_flow,
                flow_epochs=flow_epochs,
            )

    def fit_matrices(
        self,
        y_train: np.ndarray,
        gene_names: Optional[Sequence[str]] = None,
        target_names: Optional[Sequence[str]] = None,
        ctrl_cells: Optional[np.ndarray] = None,
        pretrain_deltas: Optional[np.ndarray] = None,
        val_frac: float = 0.15,
        epochs: int = 40,
        batch_size: int = 32,
        fit_flow: bool = False,
        flow_epochs: int = 20,
    ) -> "StemRoute":
        """Fit directly from an in-memory perturbation delta matrix `y_train` of shape `(N_targets, G)`."""
        rng = np.random.default_rng(self.seed)
        y_all = np.asarray(y_train, dtype=np.float32)
        if y_all.ndim != 2 or y_all.shape[0] < 4 or y_all.shape[1] < 4:
            raise ValueError(f"y_train must be 2D with shape (>=4, >=4); got {y_all.shape}")
        if not np.all(np.isfinite(y_all)):
            raise ValueError("y_train contains NaN or Inf values.")

        n_tot, n_genes = y_all.shape
        g_names = [str(g) for g in gene_names] if gene_names is not None else [f"GENE_{i:04d}" for i in range(n_genes)]
        t_names = [str(t) for t in target_names] if target_names is not None else [g_names[i % n_genes] for i in range(n_tot)]
        if len(g_names) != n_genes:
            raise ValueError(f"gene_names length {len(g_names)} != n_genes {n_genes}")
        if len(t_names) != n_tot:
            raise ValueError(f"target_names length {len(t_names)} != n_targets {n_tot}")

        # Split train / val cleanly
        perm = rng.permutation(n_tot)
        n_val = max(1, int(round(n_tot * val_frac))) if n_tot >= 8 else 0
        va_idx = perm[:n_val]
        tr_idx = perm[n_val:]

        # Build control or training-residual gene co-expression prior
        if ctrl_cells is not None:
            xc = np.asarray(ctrl_cells, dtype=np.float32)
            xc = xc - xc.mean(axis=0, keepdims=True)
        else:
            xc = y_all[tr_idx] - y_all[tr_idx].mean(axis=0, keepdims=True)
        coexpr = (xc / (np.linalg.norm(xc, axis=0, keepdims=True) + 1e-6))
        coexpr_mat = (coexpr.T @ coexpr).astype(np.float32)
        np.fill_diagonal(coexpr_mat, 0.0)

        g2i = {g: i for i, g in enumerate(g_names)}
        tr_gidx = np.array([g2i.get(t_names[i], -1) for i in tr_idx], dtype=np.int64)
        va_gidx = np.array([g2i.get(t_names[i], -1) for i in va_idx], dtype=np.int64)

        def _rows(gidxs: np.ndarray) -> np.ndarray:
            out = np.zeros((len(gidxs), n_genes), dtype=np.float32)
            for i, gi in enumerate(gidxs):
                if gi >= 0:
                    out[i] = coexpr_mat[gi]
            return out

        y_tr = y_all[tr_idx]
        z_tr = _rows(tr_gidx)
        k_tr = z_tr @ z_tr.T
        scale = float(np.mean(np.diag(k_tr))) + 1e-5
        k_tr_n = k_tr / scale

        def _make_feats(z_ev: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            k_ev = (z_ev @ z_tr.T) / scale
            cons = np.stack(
                [
                    (k_ev @ np.linalg.solve(k_tr_n + a * np.eye(len(y_tr), dtype=np.float32), y_tr)).astype(np.float32)
                    for a in (0.25, 1.0, 4.0, 12.0)
                ],
                axis=1,
            )
            nat = (z_ev * (np.std(y_tr, axis=0, keepdims=True) + 1e-4)).astype(np.float32)
            c_mean, c_std = cons.mean(axis=1), cons.std(axis=1)
            ctx = np.stack(
                [
                    np.linalg.norm(c_mean, axis=1),
                    np.linalg.norm(nat, axis=1),
                    np.linalg.norm(z_ev, axis=1),
                    c_std.mean(axis=1),
                    np.max(np.abs(c_mean), axis=1),
                    np.max(np.abs(nat), axis=1),
                    (c_mean > 0).mean(axis=1),
                    (nat > 0).mean(axis=1),
                    np.percentile(np.abs(c_mean), 95, axis=1),
                    np.percentile(np.abs(nat), 95, axis=1),
                ],
                axis=1,
            ).astype(np.float32)
            null_f = np.stack([cons[:, 0], cons[:, 1], cons[:, 2], c_mean, c_std, nat], axis=-1).astype(np.float32)
            return cons, nat, ctx, null_f

        cons_tr, nat_tr, ctx_tr, null_tr = _make_feats(z_tr)
        bundle: Dict[str, np.ndarray] = {
            "pretrain_deltas": np.asarray(pretrain_deltas, dtype=np.float32) if pretrain_deltas is not None else y_tr,
            "cons_train": cons_tr,
            "nat_train": nat_tr,
            "ctx_train": ctx_tr,
            "null_train": null_tr,
            "y_train": y_tr,
            "train_idx": tr_gidx,
            "train_targets": np.array([t_names[i] for i in tr_idx]),
            "gene_names": np.array(g_names),
            "lam_prior": np.full((n_genes,), 0.5, dtype=np.float32),
        }
        if n_val > 0:
            z_va = _rows(va_gidx)
            cons_va, nat_va, ctx_va, null_va = _make_feats(z_va)
            bundle.update(
                {
                    "cons_val": cons_va,
                    "nat_val": nat_va,
                    "ctx_val": ctx_va,
                    "null_val": null_va,
                    "y_val": y_all[va_idx],
                    "val_targets": np.array([t_names[i] for i in va_idx]),
                    "cons_query": cons_va,
                    "nat_query": nat_va,
                    "ctx_query": ctx_va,
                    "null_query": null_va,
                    "query_targets": np.array([t_names[i] for i in va_idx]),
                }
            )

        if ctrl_cells is not None and fit_flow:
            d_pca = min(32, xc.shape[0] - 1, n_genes - 1)
            _, _, vt_sc = np.linalg.svd(xc, full_matrices=False)
            pca_proj = vt_sc[:d_pca].astype(np.float32)
            ctrl_pca = (xc @ pca_proj.T).astype(np.float32)
            ctrl_state = np.zeros((ctrl_pca.shape[0], 4), dtype=np.float32)
            u_plur = np.zeros((d_pca,), dtype=np.float32)
            u_plur[0] = 1.0
            bundle.update(
                {"ctrl_pca": ctrl_pca, "ctrl_state": ctrl_state, "pca_proj": pca_proj, "u_plur_hat": u_plur}
            )

        self._coexpr_matrix = coexpr_mat
        self._train_deltas = y_tr.copy()
        self._train_gidx = tr_gidx.copy()

        with tempfile.TemporaryDirectory(prefix="stemroute_mat_") as tmpdir:
            bp = Path(tmpdir) / "mat_bundle.npz"
            np.savez_compressed(bp, **bundle)
            return self.fit_bundle(bp, epochs=epochs, batch_size=batch_size, fit_flow=fit_flow, flow_epochs=flow_epochs)

    def fit_bundle(
        self,
        bundle_path: Union[str, Path],
        epochs: int = 40,
        batch_size: int = 32,
        fit_flow: bool = True,
        flow_epochs: int = 25,
    ) -> "StemRoute":
        """Fit StemRoute (basis + DSR-OGD router + optional OT-CFM flow) from a `.npz` bundle."""
        set_seed(self.seed)
        raw = np.load(bundle_path, allow_pickle=True)
        pre_key = "pretrain_deltas" if "pretrain_deltas" in raw else "y_train"
        pre_mat = np.asarray(raw[pre_key], dtype=np.float32)
        pre_c = pre_mat - pre_mat.mean(axis=0, keepdims=True)
        _, s_vals, vt = np.linalg.svd(pre_c, full_matrices=False)
        k = min(self.rank, vt.shape[0], pre_mat.shape[1] - 1)
        vt_np = vt[:k].astype(np.float32)
        s_norm_np = (s_vals[:k] / max(float(s_vals[0]), 1e-8)).astype(np.float32)

        cons_tr = torch.tensor(np.asarray(raw["cons_train"], dtype=np.float32), device=self.device)
        nat_tr = torch.tensor(np.asarray(raw["nat_train"], dtype=np.float32), device=self.device)
        ctx_tr = torch.tensor(np.asarray(raw["ctx_train"], dtype=np.float32), device=self.device)
        null_tr = torch.tensor(np.asarray(raw["null_train"], dtype=np.float32), device=self.device)
        y_tr = torch.tensor(np.asarray(raw["y_train"], dtype=np.float32), device=self.device)
        b_mean = y_tr.mean(dim=0)
        y_tr_c = y_tr - b_mean

        n_genes, n_spec, n_cons, d_ctx, d_null = y_tr.shape[1], vt_np.shape[0], cons_tr.shape[1], ctx_tr.shape[1], null_tr.shape[2]
        vt_t = torch.tensor(vt_np, device=self.device)
        s_norm_t = torch.tensor(s_norm_np, device=self.device)
        lam_prior = (
            torch.tensor(np.asarray(raw["lam_prior"], dtype=np.float32), device=self.device)
            if "lam_prior" in raw
            else torch.full((n_genes,), 0.5, dtype=torch.float32, device=self.device)
        )
        tr_idx = np.asarray(raw["train_idx"], dtype=np.int64) if "train_idx" in raw else np.full((y_tr.shape[0],), -1, dtype=np.int64)
        _, v_cyc = compute_train_vcyc_basis(y_tr.detach().cpu().numpy(), tr_idx, k_start=2, k_end=2 + min(self.vcyc_rank, max(1, n_genes // 8)))

        kw = {
            "n_genes": n_genes,
            "n_spec": n_spec,
            "n_conserved_branches": n_cons,
            "d_target_ctx": d_ctx,
            "d_null_feat": d_null,
        }
        router = OrthogonalGradientDecoupledDSR(**kw).to(self.device)
        opt = torch.optim.AdamW(router.parameters(), lr=self.lr, weight_decay=self.weight_decay)

        n_samples = y_tr.shape[0]
        bs = min(int(batch_size), n_samples)
        router.train()
        last_loss = 0.0
        for _ in range(int(epochs)):
            perm = torch.randperm(n_samples, device=self.device)
            for i in range(0, n_samples, bs):
                idx = perm[i : i + bs]
                opt.zero_grad()
                _, _, y_s, y_p, _, _ = router.forward_decoupled(
                    cons_tr[idx], nat_tr[idx], ctx_tr[idx], null_tr[idx], vt_t, vt_t, s_norm_t, lam_prior
                )
                loss_s, loss_p = orthogonal_gradient_decoupled_loss(y_s, y_p, y_tr_c[idx], vt_t, tau=self.temperature)
                loss = loss_s + loss_p
                loss.backward()
                torch.nn.utils.clip_grad_norm_(router.parameters(), 2.0)
                opt.step()
                last_loss = float(loss.item())

        router.eval()
        val_rmse = None
        if "cons_val" in raw and "y_val" in raw:
            with torch.no_grad():
                p_va, _, _, _, _, _ = router.forward_decoupled(
                    torch.tensor(np.asarray(raw["cons_val"], dtype=np.float32), device=self.device),
                    torch.tensor(np.asarray(raw["nat_val"], dtype=np.float32), device=self.device),
                    torch.tensor(np.asarray(raw["ctx_val"], dtype=np.float32), device=self.device),
                    torch.tensor(np.asarray(raw["null_val"], dtype=np.float32), device=self.device),
                    vt_t, vt_t, s_norm_t, lam_prior,
                )
                y_va = torch.tensor(np.asarray(raw["y_val"], dtype=np.float32), device=self.device)
                val_rmse = float(torch.sqrt(torch.mean((p_va + b_mean - y_va) ** 2)).item())

        self.router_ = router
        self._model_kwargs = kw
        self._vt_shared = vt_np
        self._s_norm = s_norm_np
        self._v_cyc = v_cyc
        self._b_mean = b_mean.detach().cpu().numpy()
        self._lam_prior = lam_prior.detach().cpu().numpy()
        self.gene_names_ = [str(g) for g in (raw["gene_names"] if "gene_names" in raw else [f"G{i}" for i in range(n_genes)])]

        # Cache query targets for zero-argument `predict()` and target lookup
        self._query_cache = {}
        self.query_targets_ = []
        if "cons_query" in raw:
            q_tgts = [str(t) for t in (raw["query_targets"] if "query_targets" in raw else [f"Q{i}" for i in range(len(raw["cons_query"]))])]
            self.query_targets_ = q_tgts
            for i, tgt in enumerate(q_tgts):
                self._query_cache[tgt] = {
                    "cons": np.asarray(raw["cons_query"][i], dtype=np.float32),
                    "nat": np.asarray(raw["nat_query"][i], dtype=np.float32),
                    "ctx": np.asarray(raw["ctx_query"][i], dtype=np.float32),
                    "null": np.asarray(raw["null_query"][i], dtype=np.float32),
                }
        if "val_targets" in raw and "cons_val" in raw:
            for i, tgt in enumerate([str(t) for t in raw["val_targets"]]):
                self._query_cache.setdefault(
                    tgt,
                    {
                        "cons": np.asarray(raw["cons_val"][i], dtype=np.float32),
                        "nat": np.asarray(raw["nat_val"][i], dtype=np.float32),
                        "ctx": np.asarray(raw["ctx_val"][i], dtype=np.float32),
                        "null": np.asarray(raw["null_val"][i], dtype=np.float32),
                    },
                )
        if "train_targets" in raw:
            for i, tgt in enumerate([str(t) for t in raw["train_targets"]]):
                self._query_cache.setdefault(
                    tgt,
                    {
                        "cons": np.asarray(raw["cons_train"][i], dtype=np.float32),
                        "nat": np.asarray(raw["nat_train"][i], dtype=np.float32),
                        "ctx": np.asarray(raw["ctx_train"][i], dtype=np.float32),
                        "null": np.asarray(raw["null_train"][i], dtype=np.float32),
                    },
                )

        # Optional Stage 4: Fit StemRouteFlowOT single-cell transport
        self.flow_ = None
        if fit_flow and all(k in raw for k in ("ctrl_pca", "ctrl_state", "pca_proj", "u_plur_hat")):
            self._ctrl_pca = np.asarray(raw["ctrl_pca"], dtype=np.float32)
            self._ctrl_state = np.asarray(raw["ctrl_state"], dtype=np.float32)
            self._pca_proj = np.asarray(raw["pca_proj"], dtype=np.float32)
            self._u_plur_hat = np.asarray(raw["u_plur_hat"], dtype=np.float32)

            ctrl_pca_t = torch.tensor(self._ctrl_pca, device=self.device)
            ctrl_state_t = torch.tensor(self._ctrl_state, device=self.device)
            pca_proj_t = torch.tensor(self._pca_proj, device=self.device)
            u_plur_t = torch.tensor(self._u_plur_hat, device=self.device)

            sc_dim, state_dim = ctrl_pca_t.shape[1], ctrl_state_t.shape[1]
            flow = StemRouteFlowOT(
                u_plur_hat=u_plur_t,
                z_dim=sc_dim,
                state_dim=state_dim,
                cond_dim=sc_dim,
                cov_rank=min(8, sc_dim),
                hidden=128,
            ).to(self.device)
            fopt = torch.optim.AdamW(flow.parameters(), lr=1e-3, weight_decay=1e-4)
            deltas_pca = y_tr @ pca_proj_t.T
            n_ctrl = ctrl_pca_t.shape[0]
            fbs = min(64, n_ctrl)
            flow.train()
            for _ in range(int(flow_epochs)):
                pi = int(np.random.randint(0, deltas_pca.shape[0]))
                idx = torch.randperm(n_ctrl, device=self.device)[:fbs]
                z0, s0, d_1 = ctrl_pca_t[idx], ctrl_state_t[idx], deltas_pca[pi]
                z1 = z0 + d_1.unsqueeze(0) + 0.05 * torch.randn_like(z0)
                perm_ot = sinkhorn_ot_match(z0, z1, eps=0.25)
                z1_ot = z1[perm_ot]
                t_val = float(np.random.uniform(0.05, 0.95))
                zt = (1.0 - t_val) * z0 + t_val * z1_ot
                v_pred = flow.velocity(zt, t_val, s0, d_1, d_1)
                floss = torch.mean((v_pred - (z1_ot - z0)) ** 2)
                fopt.zero_grad()
                floss.backward()
                torch.nn.utils.clip_grad_norm_(flow.parameters(), 2.0)
                fopt.step()
            flow.eval()
            self.flow_ = flow

        self.is_fitted_ = True
        self.qc_metrics_ = {
            "n_train": int(n_samples),
            "n_genes": int(n_genes),
            "basis_rank": int(n_spec),
            "orthonorm_err": float(np.max(np.abs(vt_np @ vt_np.T - np.eye(n_spec, dtype=np.float32)))),
            "train_loss": round(last_loss, 6),
            "val_rmse": round(val_rmse, 6) if val_rmse is not None else None,
            "has_flow_ot": self.flow_ is not None,
        }
        return self

    def _assemble_features_for_targets(self, targets: Sequence[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        cons_l, nat_l, ctx_l, null_l = [], [], [], []
        g2i = {g: i for i, g in enumerate(self.gene_names_)}
        for tgt in targets:
            if tgt in self._query_cache:
                c = self._query_cache[tgt]
                cons_l.append(c["cons"])
                nat_l.append(c["nat"])
                ctx_l.append(c["ctx"])
                null_l.append(c["null"])
            elif self._coexpr_matrix is not None and self._train_deltas is not None and self._train_gidx is not None and tgt in g2i:
                gi = g2i[tgt]
                z_ev = self._coexpr_matrix[gi : gi + 1]
                z_tr = np.zeros((len(self._train_gidx), len(self.gene_names_)), dtype=np.float32)
                for r_i, g_i in enumerate(self._train_gidx):
                    if g_i >= 0:
                        z_tr[r_i] = self._coexpr_matrix[g_i]
                k_tr = z_tr @ z_tr.T
                sc = float(np.mean(np.diag(k_tr))) + 1e-5
                k_ev = (z_ev @ z_tr.T) / sc
                k_tr_n = k_tr / sc
                cons = np.stack(
                    [(k_ev @ np.linalg.solve(k_tr_n + a * np.eye(len(self._train_deltas), dtype=np.float32), self._train_deltas))[0] for a in (0.25, 1.0, 4.0, 12.0)],
                    axis=0,
                ).astype(np.float32)
                nat = (z_ev[0] * (np.std(self._train_deltas, axis=0) + 1e-4)).astype(np.float32)
                c_m, c_s = cons.mean(axis=0), cons.std(axis=0)
                ctx = np.array(
                    [
                        np.linalg.norm(c_m), np.linalg.norm(nat), np.linalg.norm(z_ev[0]), float(c_s.mean()),
                        float(np.max(np.abs(c_m))), float(np.max(np.abs(nat))), float((c_m > 0).mean()),
                        float((nat > 0).mean()), float(np.percentile(np.abs(c_m), 95)), float(np.percentile(np.abs(nat), 95)),
                    ],
                    dtype=np.float32,
                )
                null_f = np.stack([cons[0], cons[1], cons[2], c_m, c_s, nat], axis=-1).astype(np.float32)
                cons_l.append(cons); nat_l.append(nat); ctx_l.append(ctx); null_l.append(null_f)
            else:
                avail = list(self._query_cache.keys())[:8]
                raise KeyError(f"Target '{tgt}' not found in fitted query/gene cache. Example available targets: {avail}")
        return np.stack(cons_l, axis=0), np.stack(nat_l, axis=0), np.stack(ctx_l, axis=0), np.stack(null_l, axis=0)

    def predict(
        self,
        targets: Optional[Union[str, Sequence[str]]] = None,
        top_k: int = 10,
    ) -> Dict[str, object]:
        """Predict transcriptional perturbation responses for one or more targets."""
        self._check_fitted()
        assert self.router_ is not None and self._vt_shared is not None and self._s_norm is not None and self._b_mean is not None and self._lam_prior is not None

        if targets is None:
            tgt_list = list(self.query_targets_) if self.query_targets_ else list(self._query_cache.keys())
        elif isinstance(targets, str):
            tgt_list = [targets]
        else:
            tgt_list = [str(t) for t in targets]

        cons_q, nat_q, ctx_q, null_q = self._assemble_features_for_targets(tgt_list)
        vt_t = torch.tensor(self._vt_shared, device=self.device)
        s_t = torch.tensor(self._s_norm, device=self.device)
        b_t = torch.tensor(self._b_mean, device=self.device)
        lam_t = torch.tensor(self._lam_prior, device=self.device)

        with torch.no_grad():
            pred_c, _, y_s, y_p, alpha_g, gamma_k = self.router_.forward_decoupled(
                torch.tensor(cons_q, device=self.device),
                torch.tensor(nat_q, device=self.device),
                torch.tensor(ctx_q, device=self.device),
                torch.tensor(null_q, device=self.device),
                vt_t, vt_t, s_t, lam_t,
            )
            orth_res = float(torch.abs((y_s * y_p).sum(dim=-1)).max().item())
            delta_np = (pred_c + b_t).detach().cpu().numpy()
            ys_np = y_s.detach().cpu().numpy()
            yp_np = y_p.detach().cpu().numpy()

        per_target: Dict[str, Dict[str, object]] = {}
        k_eff = min(int(top_k), len(self.gene_names_))
        for i, tgt in enumerate(tgt_list):
            v = delta_np[i]
            es = float(np.sum(ys_np[i] ** 2))
            ep = float(np.sum(yp_np[i] ** 2))
            etot = max(es + ep, 1e-12)
            up_idx = np.argsort(-v)[:k_eff]
            dn_idx = np.argsort(v)[:k_eff]
            per_target[tgt] = {
                "l2_norm": float(np.linalg.norm(v)),
                "shared_energy_frac": es / etot,
                "orth_energy_frac": ep / etot,
                "top_upregulated": [(self.gene_names_[j], float(v[j])) for j in up_idx],
                "top_downregulated": [(self.gene_names_[j], float(v[j])) for j in dn_idx],
            }

        return {
            "targets": tgt_list,
            "gene_names": list(self.gene_names_),
            "pred_delta": delta_np,
            "pred_shared": ys_np,
            "pred_orthogonal": yp_np,
            "max_orthogonality_residual": orth_res,
            "conservation_gate": alpha_g.detach().cpu().numpy(),
            "swpc_gain": gamma_k.detach().cpu().numpy(),
            "summary": per_target,
        }

    def predict_dataframe(self, targets: Optional[Union[str, Sequence[str]]] = None, top_k: int = 10):
        """Return target-level predictions as a `pandas.DataFrame` (requires `pandas`)."""
        import pandas as pd

        out = self.predict(targets=targets, top_k=top_k)
        rows = []
        for tgt in out["targets"]:
            s = out["summary"][tgt]
            rows.append(
                {
                    "target": tgt,
                    "l2_norm": s["l2_norm"],
                    "shared_energy_frac": s["shared_energy_frac"],
                    "orth_energy_frac": s["orth_energy_frac"],
                    "top_upregulated": "; ".join(f"{g} ({v:+.3f})" for g, v in s["top_upregulated"]),
                    "top_downregulated": "; ".join(f"{g} ({v:+.3f})" for g, v in s["top_downregulated"]),
                }
            )
        return pd.DataFrame(rows).set_index("target")

    def decompose(self, targets: Optional[Union[str, Sequence[str]]] = None) -> Dict[str, object]:
        """Return the exact orthogonal decomposition `S (+) S^perp` and orthogonality residual."""
        out = self.predict(targets=targets, top_k=5)
        return {
            "targets": out["targets"],
            "shared": out["pred_shared"],
            "orthogonal": out["pred_orthogonal"],
            "max_orthogonality_residual": out["max_orthogonality_residual"],
        }

    def get_conservation_gates(self) -> Dict[str, float]:
        """Return the learned per-gene conservation routing gate `alpha_g in (0, 1)`."""
        self._check_fitted()
        assert self.router_ is not None and self._lam_prior is not None
        with torch.no_grad():
            lam_t = torch.tensor(self._lam_prior, device=self.device)
            lp = lam_t.clamp(1e-4, 1.0 - 1e-4)
            alpha = torch.sigmoid(self.router_.cg_scale * torch.logit(lp) + self.router_.cg_bias + self.router_.cg_res)
            vals = alpha.detach().cpu().numpy()
        return {g: float(v) for g, v in zip(self.gene_names_, vals)}

    def simulate_cells(
        self,
        target: str,
        n_cells: int = 200,
        n_steps: int = 8,
        seed: Optional[int] = None,
    ) -> np.ndarray:
        """Transport resting control single cells under predicted perturbation `target` via OT-CFM."""
        self._check_fitted()
        if self.flow_ is None or self._ctrl_pca is None or self._ctrl_state is None or self._pca_proj is None:
            raise RuntimeError("Single-cell OT-CFM flow was not fitted. Pass `fit_flow=True` during fitting.")
        rng = np.random.default_rng(self.seed if seed is None else seed)
        pred = self.predict(targets=[target], top_k=1)
        delta_g = pred["pred_delta"][0]
        delta_pca = (delta_g @ self._pca_proj.T).astype(np.float32)

        n_avail = self._ctrl_pca.shape[0]
        n_req = int(n_cells)
        idx = rng.choice(n_avail, size=n_req, replace=(n_req > n_avail))
        z0 = torch.tensor(self._ctrl_pca[idx], device=self.device)
        s0 = torch.tensor(self._ctrl_state[idx], device=self.device)
        d_1 = torch.tensor(delta_pca, device=self.device)
        with torch.no_grad():
            z_hat = self.flow_.integrate(z0, s0, d_1, d_1, n_steps=int(n_steps))
        return z_hat.detach().cpu().numpy()

    def save(self, path: Union[str, Path]) -> Path:
        """Atomically save the complete fitted StemRoute model to a single portable `.pt` file."""
        self._check_fitted()
        assert self.router_ is not None
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format": "stemroute_library_v1",
            "init_kwargs": {
                "rank": self.rank,
                "vcyc_rank": self.vcyc_rank,
                "lr": self.lr,
                "weight_decay": self.weight_decay,
                "temperature": self.temperature,
                "seed": self.seed,
            },
            "model_kwargs": self._model_kwargs,
            "router_state_dict": self.router_.state_dict(),
            "vt_shared": self._vt_shared,
            "s_norm": self._s_norm,
            "v_cyc": self._v_cyc,
            "b_mean": self._b_mean,
            "lam_prior": self._lam_prior,
            "gene_names": self.gene_names_,
            "query_targets": self.query_targets_,
            "query_cache": self._query_cache,
            "coexpr_matrix": self._coexpr_matrix,
            "train_deltas": self._train_deltas,
            "train_gidx": self._train_gidx,
            "qc_metrics": self.qc_metrics_,
            "ctrl_pca": self._ctrl_pca,
            "ctrl_state": self._ctrl_state,
            "pca_proj": self._pca_proj,
            "u_plur_hat": self._u_plur_hat,
            "flow_state_dict": self.flow_.state_dict() if self.flow_ is not None else None,
        }
        fd, tmp = tempfile.mkstemp(prefix=f".{path.stem}_", suffix=".pt", dir=str(path.parent))
        os.close(fd)
        try:
            torch.save(payload, tmp)
            os.replace(tmp, path)
        except Exception:
            if os.path.exists(tmp):
                os.remove(tmp)
            raise
        return path

    @classmethod
    def load(cls, path: Union[str, Path], device: str = "auto") -> "StemRoute":
        """Reload a saved StemRoute library artifact."""
        dev = resolve_device(device)
        ckpt = torch.load(path, map_location=dev, weights_only=False)
        obj = cls(device=device, **ckpt["init_kwargs"])
        obj._model_kwargs = ckpt["model_kwargs"]
        obj.router_ = OrthogonalGradientDecoupledDSR(**obj._model_kwargs).to(dev)
        obj.router_.load_state_dict(ckpt["router_state_dict"])
        obj.router_.eval()
        obj._vt_shared = ckpt["vt_shared"]
        obj._s_norm = ckpt["s_norm"]
        obj._v_cyc = ckpt["v_cyc"]
        obj._b_mean = ckpt["b_mean"]
        obj._lam_prior = ckpt["lam_prior"]
        obj.gene_names_ = ckpt["gene_names"]
        obj.query_targets_ = ckpt["query_targets"]
        obj._query_cache = ckpt["query_cache"]
        obj._coexpr_matrix = ckpt.get("coexpr_matrix")
        obj._train_deltas = ckpt.get("train_deltas")
        obj._train_gidx = ckpt.get("train_gidx")
        obj.qc_metrics_ = ckpt["qc_metrics"]
        obj._ctrl_pca = ckpt["ctrl_pca"]
        obj._ctrl_state = ckpt["ctrl_state"]
        obj._pca_proj = ckpt["pca_proj"]
        obj._u_plur_hat = ckpt["u_plur_hat"]
        if ckpt.get("flow_state_dict") is not None and obj._ctrl_pca is not None and obj._ctrl_state is not None and obj._u_plur_hat is not None:
            sc_dim, state_dim = obj._ctrl_pca.shape[1], obj._ctrl_state.shape[1]
            obj.flow_ = StemRouteFlowOT(
                u_plur_hat=torch.tensor(obj._u_plur_hat, device=dev),
                z_dim=sc_dim,
                state_dim=state_dim,
                cond_dim=sc_dim,
                cov_rank=min(8, sc_dim),
                hidden=128,
            ).to(dev)
            obj.flow_.load_state_dict(ckpt["flow_state_dict"])
            obj.flow_.eval()
        obj.is_fitted_ = True
        return obj

    @classmethod
    def from_demo(
        cls,
        rank: int = 16,
        epochs: int = 20,
        fit_flow: bool = True,
        flow_epochs: int = 10,
        device: str = "auto",
        seed: int = 42,
    ) -> "StemRoute":
        """Create and fit a self-contained synthetic demo StemRoute model in memory."""
        model = cls(rank=rank, device=device, seed=seed)
        with tempfile.TemporaryDirectory(prefix="stemroute_demo_") as tmpdir:
            bundle = create_demo_dataset(Path(tmpdir) / "demo.npz", seed=seed)
            model.fit_bundle(bundle, epochs=epochs, fit_flow=fit_flow, flow_epochs=flow_epochs)
        return model
