"""Dataclass-based configuration schema for the StemRoute software pipeline.

Follows a modular project-directory layout (`workdir/project_name/...`) so each
stage (`prepare-data`, `pretrain-basis`, `train-router`, `predict`, `flow-ot`,
`report`, and `quick-mode`) writes reproducible, self-contained artifacts
without cross-stage leakage.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple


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
    def prepared_dir(self) -> Path:
        return self.project_dir / "stage0_prepared"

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
    def report_dir(self) -> Path:
        return self.project_dir / "stage5_report"

    @property
    def prepared_bundle_path(self) -> Path:
        return self.prepared_dir / "prepared_bundle.npz"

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

    @property
    def report_html_path(self) -> Path:
        return self.report_dir / "stemroute_report.html"


@dataclass
class PrepareDataConfig(BaseProjectConfig):
    """Stage 0: Convert raw single-cell `.h5ad` (AnnData) into a leak-free StemRoute bundle."""

    h5ad_path: Optional[Path] = None
    pert_key: str = "target_gene"
    ctrl_label: str = "non-targeting"
    batch_key: Optional[str] = None
    layer: Optional[str] = None
    gene_symbol_key: Optional[str] = None
    n_top_genes: int = 2500
    pca_dim: int = 32
    val_frac: float = 0.15
    query_frac: float = 0.20
    query_targets: Optional[Tuple[str, ...]] = None
    min_cells_per_target: int = 5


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
class ReportConfig(BaseProjectConfig):
    """Stage 5: Generate standalone interactive HTML analysis report."""

    top_k: int = 10


@dataclass
class QuickModeConfig(BaseProjectConfig):
    """One-command end-to-end StemRoute pipeline (`quick-mode`)."""

    h5ad_path: Optional[Path] = None
    pert_key: str = "target_gene"
    ctrl_label: str = "non-targeting"
    batch_key: Optional[str] = None
    layer: Optional[str] = None
    gene_symbol_key: Optional[str] = None
    n_top_genes: int = 2500
    input_npz: Optional[Path] = None
    demo: bool = False
    rank: int = 32
    router_epochs: int = 25
    flow_epochs: int = 20
    n_cells: int = 100
    top_k: int = 8
