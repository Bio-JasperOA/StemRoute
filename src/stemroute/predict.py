"""End-to-end bulk and single-cell inference utilities for StemRoute & StemRoute-Flow."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np


class StemRoutePredictor:
    """Clean inference interface over exported StemRoute predictions and checkpoints."""

    def __init__(self, bundle_path: Path = Path("results/submission/stemroute_h1_predictions.npz")) -> None:
        if not bundle_path.exists():
            raise FileNotFoundError(
                f"Prediction bundle not found at {bundle_path}. "
                "Run `python scripts/export_submission_tables.py` to generate submission artifacts."
            )
        data = np.load(bundle_path, allow_pickle=True)
        self.gene_universe: List[str] = [str(g) for g in data["gene_universe"]]
        self.gene_to_idx: Dict[str, int] = {g: i for i, g in enumerate(self.gene_universe)}
        self.test_targets: List[str] = [str(g) for g in data["test_targets"]]
        self.target_to_row: Dict[str, int] = {g: i for i, g in enumerate(self.test_targets)}
        self.pred_test: np.ndarray = data["pred_test"].astype(np.float32)
        self.b_train: np.ndarray = data["b_train"].astype(np.float32)
        self.epistemic_u: np.ndarray = data["epistemic_u"].astype(np.float32)
        self.lambda_g: np.ndarray = data["lambda_g"].astype(np.float32)
        self.prospective_tfs: List[str] = [str(g) for g in data["prospective_tfs"]]
        self.prospective_markers: List[str] = [str(g) for g in data["prospective_markers"]]
        self.prospective_matrix: np.ndarray = data["prospective_matrix"].astype(np.float32)
        self.prospective_spec: np.ndarray = data["prospective_spec"].astype(np.float32)

        self.plur_genes = [g for g in ("POU5F1", "NANOG", "SOX2", "DNMT3B", "PODXL", "ZFP42", "LEFTY1", "LEFTY2", "NODAL") if g in self.gene_to_idx]
        self.cyc_genes = [g for g in ("MKI67", "TOP2A", "CDK1", "CCNB1", "PCNA", "UBE2C") if g in self.gene_to_idx]

    def predict_target(self, target_gene: str, top_k: int = 10) -> Dict[str, object]:
        """Return predicted transcriptional response, program shifts, and uncertainty for a target gene."""
        tg = target_gene.upper().strip()
        if tg in self.target_to_row:
            r = self.target_to_row[tg]
            delta = self.pred_test[r].copy()
            centered = delta - self.b_train
            if tg in self.gene_to_idx:
                centered[self.gene_to_idx[tg]] = 0.0
            up_idx = np.argsort(centered)[-top_k:][::-1]
            dn_idx = np.argsort(centered)[:top_k]
            plur_shift = float(np.mean([delta[self.gene_to_idx[g]] for g in self.plur_genes])) if self.plur_genes else 0.0
            cyc_shift = float(np.mean([delta[self.gene_to_idx[g]] for g in self.cyc_genes])) if self.cyc_genes else 0.0
            return {
                "target": tg,
                "source": "locked_h1_heldout_prediction",
                "epistemic_uncertainty": float(self.epistemic_u[r]),
                "l2_response_norm": float(np.linalg.norm(delta)),
                "pluripotency_mean_shift": plur_shift,
                "cell_cycle_mean_shift": cyc_shift,
                "top_upregulated": [(self.gene_universe[i], float(centered[i])) for i in up_idx],
                "top_downregulated": [(self.gene_universe[i], float(centered[i])) for i in dn_idx],
            }
        if tg in self.prospective_tfs:
            r = self.prospective_tfs.index(tg)
            shifts = {m: float(self.prospective_matrix[r, j]) for j, m in enumerate(self.prospective_markers) if abs(float(self.prospective_matrix[r, j])) > 1e-6}
            up_ord = sorted([(k, v) for k, v in shifts.items() if v > 0], key=lambda kv: -kv[1])[:top_k]
            dn_ord = sorted([(k, v) for k, v in shifts.items() if v < 0], key=lambda kv: kv[1])[:top_k]
            return {
                "target": tg,
                "source": "prospective_unscreened_h1_tf_virtual_screen",
                "specificity_index": float(self.prospective_spec[r]),
                "marker_shifts": shifts,
                "top_upregulated": up_ord,
                "top_downregulated": dn_ord,
            }
        available_hint = ", ".join(self.prospective_tfs[:5] + self.test_targets[:5])
        raise KeyError(f"Target '{tg}' not found in H1 locked test or prospective TF screen. Examples: {available_hint}")


class StemRouteFlowSampler:
    """Single-cell optimal-transport sampler backed by the exported StemRouteFlowOT checkpoint."""

    def __init__(
        self,
        checkpoint_path: Path = Path("checkpoints/stemroute_flow_ot_unified.pt"),
        manifold_path: Path = Path("data/processed/v4_singlecell_manifold.npz"),
        pred_bundle_path: Path = Path("results/submission/stemroute_h1_predictions.npz"),
        device: Optional[str] = None,
    ) -> None:
        import torch
        from .flow_ot import StemRouteFlowOT

        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        u_plur = ckpt["u_plur_hat"].to(self.device)
        self.cond_dim = int(ckpt["cond_dim"])
        self.models = []
        for sd in ckpt["state_dicts"]:
            m = StemRouteFlowOT(
                u_plur_hat=u_plur,
                z_dim=int(ckpt["z_dim"]),
                state_dim=int(ckpt["state_dim"]),
                cond_dim=self.cond_dim,
                cov_rank=8,
                hidden=192,
            ).to(self.device)
            m.load_state_dict(sd)
            m.eval()
            self.models.append(m)

        sc = np.load(manifold_path, allow_pickle=True)
        self.Z_ctrl = sc["Z_ctrl"].astype(np.float32)
        self.comps = sc["pca_components"].astype(np.float32)
        self.sc_mean = sc["sc_mean"].astype(np.float32)
        self.core_pos = sc["core_pos"].astype(np.int64)
        self.c_mu = sc["c_mu"].astype(np.float32).reshape(-1)
        self.c_sd = sc["c_sd"].astype(np.float32).reshape(-1)
        self.plur_ctrl = sc["plur_ctrl"].astype(np.float32)
        self.plur_thresh = float(self.plur_ctrl.mean() - 1.0 * self.plur_ctrl.std())

        pb = np.load(pred_bundle_path, allow_pickle=True)
        self.test_targets = [str(g) for g in pb["test_targets"]]
        self.pred_test = pb["pred_test"].astype(np.float32)
        self.latent_te = pb["latent_te"].astype(np.float32)

    def sample_target(self, target_gene: str, n_cells: int = 200, n_steps: int = 5, seed: int = 42) -> Dict[str, float]:
        """Transport unperturbed H1 control single cells under a target knockdown."""
        import torch

        tg = target_gene.upper().strip()
        if tg not in self.test_targets:
            raise KeyError(f"Target '{tg}' not in locked H1 test panel. Example: MED19, TAF11, PSMG1, NSDHL.")
        idx = self.test_targets.index(tg)
        rng = np.random.default_rng(seed)
        c_idx = rng.choice(len(self.Z_ctrl), size=min(n_cells, len(self.Z_ctrl)), replace=False)
        z0 = torch.tensor(self.Z_ctrl[c_idx], dtype=torch.float32, device=self.device)
        # Lightweight basal state vector (pluripotency z-score + 3 normalized PC coordinates)
        x_core0 = self.Z_ctrl[c_idx] @ self.comps[:, self.core_pos] + self.sc_mean[self.core_pos][None, :]
        plur0 = ((x_core0 - self.c_mu[None, :]) / self.c_sd[None, :]).mean(axis=1, keepdims=True)
        s0_np = np.concatenate([plur0, self.Z_ctrl[c_idx, :3] / np.maximum(self.Z_ctrl[:, :3].std(axis=0, keepdims=True), 1e-6)], axis=1).astype(np.float32)
        s0 = torch.tensor(s0_np, dtype=torch.float32, device=self.device)

        d_pca = torch.tensor((self.pred_test[idx] @ self.comps.T).astype(np.float32), dtype=torch.float32, device=self.device)
        b_raw = self.latent_te[idx]
        if len(b_raw) < self.cond_dim:
            b_vec = np.pad(b_raw, (0, self.cond_dim - len(b_raw)), mode="constant")
        else:
            b_vec = b_raw[: self.cond_dim]
        b_t = torch.tensor(b_vec, dtype=torch.float32, device=self.device)

        with torch.no_grad():
            zp = np.mean([m.integrate(z0, s0, d_pca, b_t, n_steps=n_steps).cpu().numpy() for m in self.models], axis=0)
        x_core_p = zp @ self.comps[:, self.core_pos] + self.sc_mean[self.core_pos][None, :]
        plur_p = ((x_core_p - self.c_mu[None, :]) / self.c_sd[None, :]).mean(axis=1)
        return {
            "target": tg,
            "n_cells": int(len(zp)),
            "ctrl_plur_mean": float(plur0.mean()),
            "pred_plur_mean": float(plur_p.mean()),
            "pred_plur_std": float(plur_p.std()),
            "pred_exit_fraction": float((plur_p < self.plur_thresh).mean()),
            "ctrl_exit_fraction": float((plur0[:, 0] < self.plur_thresh).mean()),
        }
