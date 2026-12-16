"""Command-line interface for StemRoute (modular gsMap-style workflow)."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from . import __version__
from .config import (
    FlowOTConfig,
    PredictConfig,
    PretrainBasisConfig,
    QuickModeConfig,
    TrainRouterConfig,
)
from .pipeline import (
    run_flow_ot,
    run_predict,
    run_pretrain_basis,
    run_quick_mode,
    run_train_router,
)


def _configure_logging(verbose: bool = False) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="[%(asctime)s] %(levelname)s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def _add_common_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--workdir", type=Path, default=Path("stemroute_work"), help="Root output directory")
    p.add_argument("--project-name", type=str, default="stemroute_run", help="Project subdirectory name")
    p.add_argument("--device", type=str, default="auto", help="Compute device: auto | cpu | cuda")
    p.add_argument("--seed", type=int, default=42, help="Random seed")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="stemroute",
        description="StemRoute: Dual-Subspace Conservation Routing & Single-Cell Optimal Transport",
    )
    parser.add_argument("--version", action="version", version=f"stemroute {__version__}")
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable debug logging")
    sub = parser.add_subparsers(dest="cmd", required=True)

    # 1. quick-mode (one-command full pipeline)
    p_qm = sub.add_parser("quick-mode", help="Run all four StemRoute stages sequentially in one command")
    _add_common_args(p_qm)
    p_qm.add_argument("--input-npz", type=Path, default=None, help="Input multi-channel perturbation bundle (.npz)")
    p_qm.add_argument("--demo", action="store_true", help="Run on a self-contained synthetic demo dataset")
    p_qm.add_argument("--rank", type=int, default=32, help="Shared orthogonal subspace rank")
    p_qm.add_argument("--router-epochs", type=int, default=25, help="DSR-OGD training epochs")
    p_qm.add_argument("--flow-epochs", type=int, default=20, help="OT-CFM training epochs")
    p_qm.add_argument("--n-cells", type=int, default=100, help="Single cells to sample per target")
    p_qm.add_argument("--top-k", type=int, default=8, help="Top up/down genes recorded per target")

    # 2. pretrain-basis (Stage 1)
    p_s1 = sub.add_parser("pretrain-basis", help="Stage 1: Learn shared orthogonal subspace basis U_S")
    _add_common_args(p_s1)
    p_s1.add_argument("--pretrain-matrix-path", type=Path, required=True, help="External perturbation matrix (.npz)")
    p_s1.add_argument("--rank", type=int, default=64, help="Subspace basis rank")

    # 3. train-router (Stage 2)
    p_s2 = sub.add_parser("train-router", help="Stage 2: Train Dual-Subspace OGD Conservation Router")
    _add_common_args(p_s2)
    p_s2.add_argument("--train-data-path", type=Path, required=True, help="Training perturbation bundle (.npz)")
    p_s2.add_argument("--basis-file", type=Path, default=None, help="Optional path to shared_basis.npz")
    p_s2.add_argument("--epochs", type=int, default=40, help="Training epochs")
    p_s2.add_argument("--batch-size", type=int, default=32, help="Mini-batch size")
    p_s2.add_argument("--lr", type=float, default=1.5e-3, help="AdamW learning rate")
    p_s2.add_argument("--hidden-dim", type=int, default=256, help="Shared branch hidden width")
    p_s2.add_argument("--null-hidden", type=int, default=128, help="Orthogonal branch hidden width")

    # 4. predict (Stage 3)
    p_s3 = sub.add_parser("predict", help="Stage 3: Predict transcriptional perturbation shifts & screen targets")
    _add_common_args(p_s3)
    p_s3.add_argument("--query-data-path", type=Path, required=True, help="Query target bundle (.npz)")
    p_s3.add_argument("--checkpoint-path", type=Path, default=None, help="Optional path to stemroute_dsr_ogd.pt")
    p_s3.add_argument("--target", type=str, default=None, help="Optional single target symbol to print in detail")
    p_s3.add_argument("--top-k", type=int, default=10, help="Top up/down-regulated genes to export")

    # 5. flow-ot (Stage 4)
    p_s4 = sub.add_parser("flow-ot", help="Stage 4: Fit & sample Sinkhorn OT-CFM single-cell distributions")
    _add_common_args(p_s4)
    p_s4.add_argument("--singlecell-data-path", type=Path, required=True, help="Control single-cell manifold (.npz)")
    p_s4.add_argument("--predictions-file", type=Path, default=None, help="Optional path to predicted_shifts.npz")
    p_s4.add_argument("--epochs", type=int, default=30, help="OT-CFM training epochs")
    p_s4.add_argument("--n-cells", type=int, default=200, help="Cells to sample per target")
    p_s4.add_argument("--n-steps", type=int, default=8, help="ODE integration steps")

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    _configure_logging(args.verbose)

    if args.cmd == "quick-mode":
        res = run_quick_mode(
            QuickModeConfig(
                workdir=args.workdir,
                project_name=args.project_name,
                device=args.device,
                seed=args.seed,
                input_npz=args.input_npz,
                demo=args.demo,
                rank=args.rank,
                router_epochs=args.router_epochs,
                flow_epochs=args.flow_epochs,
                n_cells=args.n_cells,
                top_k=args.top_k,
            )
        )
        print(json.dumps(res, indent=2))
    elif args.cmd == "pretrain-basis":
        out = run_pretrain_basis(
            PretrainBasisConfig(
                workdir=args.workdir,
                project_name=args.project_name,
                device=args.device,
                seed=args.seed,
                pretrain_matrix_path=args.pretrain_matrix_path,
                rank=args.rank,
            )
        )
        print(out)
    elif args.cmd == "train-router":
        out = run_train_router(
            TrainRouterConfig(
                workdir=args.workdir,
                project_name=args.project_name,
                device=args.device,
                seed=args.seed,
                train_data_path=args.train_data_path,
                basis_file=args.basis_file,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                hidden_dim=args.hidden_dim,
                null_hidden=args.null_hidden,
            )
        )
        print(out)
    elif args.cmd == "predict":
        res = run_predict(
            PredictConfig(
                workdir=args.workdir,
                project_name=args.project_name,
                device=args.device,
                seed=args.seed,
                query_data_path=args.query_data_path,
                checkpoint_path=args.checkpoint_path,
                target=args.target,
                top_k=args.top_k,
            )
        )
        print(json.dumps(res, indent=2))
    elif args.cmd == "flow-ot":
        out = run_flow_ot(
            FlowOTConfig(
                workdir=args.workdir,
                project_name=args.project_name,
                device=args.device,
                seed=args.seed,
                singlecell_data_path=args.singlecell_data_path,
                predictions_file=args.predictions_file,
                epochs=args.epochs,
                n_cells=args.n_cells,
                n_steps=args.n_steps,
            )
        )
        print(out)


if __name__ == "__main__":
    main()
