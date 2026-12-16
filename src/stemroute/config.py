"""Dataclass-based configuration schema for the StemRoute software pipeline.

Follows a modular project-directory layout (`workdir/project_name/...`) so each
stage (`pretrain-basis`, `train-router`, `predict`, `flow-ot`, and `quick-mode`)
writes reproducible, self-contained artifacts without cross-stage leakage.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass
class BaseProjectConfig:
    """Shared workspace and device settings across all StemRoute commands."""

    workdir: Path = Path("stemroute_work")
    project_name: str = "stemroute_run"
    device: str = "auto"
    seed: int = 42

    @property
    def project_dir(self) -> Path:
        return Path(self.workdir) / self.project_name

    @property
    def basis_dir(self) -> Path:
        return self.project_dir / "stage1_basis"

    @property
    def router_dir(self) -> Path:
        return self.project_dir / "stage2_router"

    @property
    def pred_dir(self) -> Path:
        return self.project_dir / "stage3_predictions"

    @property
    def flow_dir(self) -> Path:
        return self.project_dir / "stage4_flow_ot"

    @property
    def basis_path(self) -> Path:
        return self.basis_dir / "shared_basis.npz"

    @property
    def router_ckpt_path(self) -> Path:
        return self.router_dir / "stemroute_dsr_ogd.pt"

    @property
    def predictions_path(self) -> Path:
        return self.pred_dir / "predicted_shifts.npz"

    @property
    def flow_ckpt_path(self) -> Path:
        return self.flow_dir / "stemroute_flow_ot.pt"


@dataclass
class PretrainBasisConfig(BaseProjectConfig):
    """Stage 1: Zero-target-leakage shared subspace basis pretraining."""

    pretrain_matrix_path: Optional[Path] = None
    rank: int = 64
    epochs: int = 20
    batch_size: int = 64
    lr: float = 1e-3


@dataclass
class TrainRouterConfig(BaseProjectConfig):
    """Stage 2: Dual-Subspace Orthogonal Gradient Decoupling (DSR-OGD) training."""

    train_data_path: Optional[Path] = None
    basis_file: Optional[Path] = None
    epochs: int = 40
    batch_size: int = 32
    lr: float = 1.5e-3
    weight_decay: float = 1e-2
    hidden_dim: int = 256
    null_hidden: int = 128
    vcyc_rank: int = 4
    temperature: float = 0.08


@dataclass
class PredictConfig(BaseProjectConfig):
    """Stage 3: Transcriptional perturbation prediction & virtual screening."""

    query_data_path: Optional[Path] = None
    checkpoint_path: Optional[Path] = None
    target: Optional[str] = None
    top_k: int = 10


@dataclass
class FlowOTConfig(BaseProjectConfig):
    """Stage 4: State-conditioned Sinkhorn OT-CFM single-cell transport."""

    singlecell_data_path: Optional[Path] = None
    predictions_file: Optional[Path] = None
    epochs: int = 30
    batch_size: int = 64
    lr: float = 1e-3
    n_cells: int = 200
    n_steps: int = 8
    sinkhorn_eps: float = 0.25


@dataclass
class QuickModeConfig(BaseProjectConfig):
    """One-command end-to-end StemRoute pipeline (`quick-mode`)."""

    input_npz: Optional[Path] = None
    demo: bool = False
    rank: int = 32
    router_epochs: int = 25
    flow_epochs: int = 20
    n_cells: int = 100
    top_k: int = 8
