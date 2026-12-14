"""Command-line interface for StemRoute & StemRoute-Flow (version-free submission CLI)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .predict import StemRouteFlowSampler, StemRoutePredictor


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="stemroute",
        description="StemRoute: Spectral-Graph Conservation Routing & Single-Cell OT Framework",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("info", help="Print StemRoute package modules and benchmark highlights")

    p_sum = sub.add_parser("summary", help="Print verified benchmark metrics from submission summary JSON")
    p_sum.add_argument(
        "--summary-json",
        type=Path,
        default=Path("results/submission/stemroute_benchmark_summary.json"),
    )

    p_pred = sub.add_parser("predict", help="Predict transcriptional perturbation response for an H1 target gene or TF")
    p_pred.add_argument("--target", type=str, required=True, help="HGNC gene symbol (e.g., MED19, TAF11, REST, NANOG)")
    p_pred.add_argument("--top-k", type=int, default=8, help="Number of top up/down-regulated genes to display")
    p_pred.add_argument(
        "--bundle",
        type=Path,
        default=Path("results/submission/stemroute_h1_predictions.npz"),
    )
    p_pred.add_argument("--json", action="store_true", help="Output raw JSON payload")

    p_flow = sub.add_parser("flow", help="Sample perturbed H1 single-cell pluripotency distributions via StemRoute-Flow")
    p_flow.add_argument("--target", type=str, required=True, help="Locked H1 test target (e.g., MED19, TAF11, PSMG1)")
    p_flow.add_argument("--n-cells", type=int, default=200, help="Number of H1 control cells to transport")
    p_flow.add_argument("--steps", type=int, default=5, help="Euler ODE integration steps")
    p_flow.add_argument("--checkpoint", type=Path, default=Path("checkpoints/stemroute_flow_ot_unified.pt"))
    p_flow.add_argument("--manifold", type=Path, default=Path("data/processed/v4_singlecell_manifold.npz"))
    p_flow.add_argument("--bundle", type=Path, default=Path("results/submission/stemroute_h1_predictions.npz"))

    args = parser.parse_args()
    if args.cmd == "info":
        print("StemRoute Submission Package (v1.0.0)")
        print("  Modules   : StemRouteE2E, StemRouteFlowOT, StemRouteComboNet, FullGenomeDecoder, StemRoutePredictor")
        print("  Benchmarks: Locked H1 (20 models, 8/8 #1), 84k-cell Single-Cell OT (8 models, 5/5 #1),")
        print("              Zero-y_val Nested-OOF (RMSE 0.03792), 300-target H1 CV, 4-Lineage Blind LOCO,")
        print("              External hiPSC/UPR, Norman 2019 3-Regime Combo, Zero-Shot Cell-Type Transfer")
    elif args.cmd == "summary":
        if not args.summary_json.exists():
            raise FileNotFoundError(f"Summary JSON not found at {args.summary_json}")
        data = json.loads(args.summary_json.read_text())
        h1 = data["locked_h1_stemroute"]
        zv = data.get("zero_yval_pooled_oof", {})
        sc = data["singlecell_stemroute_flow"]
        sc_ot = data.get("singlecell_ot_cfm_unified", {})
        print(
            f"Locked H1 (n=100, 8/8 #1): RMSE={h1['rmse']:.5f}, MAE={h1['mae']:.5f}, "
            f"PDS_cos={h1['pds_cos']:.4f}, DES={h1['des']:.4f}, Top-1={h1['top1_acc']*100:.1f}%, "
            f"Strong-30 r_c={h1['strong30_rc']:.4f}, Cyc={h1['cell_cycle_rho']:+.4f}, Plur={h1['pluripotency_rho']:+.4f}"
        )
        if zv:
            print(
                f"Zero-y_val Nested-OOF (0% y_val): RMSE={zv['rmse']:.5f}, MAE={zv['mae']:.5f}, "
                f"DES={zv['des']:.4f}, 100% Cold-Start={zv['cold_start_rmse']:.5f} (+{zv['cold_start_gain_pct']:.2f}%)"
            )
        print(
            f"Single-Cell OT (84,343 cells, 5/5 #1): E-dist={sc['e_distance']:.4f}, MMD={sc['mmd_rbf']:.5f}, "
            f"SW2={sc['sw2']:.4f}, dStd_r={sc['delta_std_r']:+.4f}, Exit_rho={sc['exit_spearman']:+.4f}"
        )
        if sc_ot:
            print(
                f"Single-Cell OT-CFM Unified: E-dist={sc_ot['e_distance']:.4f}, MMD={sc_ot['mmd_rbf']:.5f}, "
                f"SW2={sc_ot['sw2']:.4f}, Exit_rho={sc_ot['exit_spearman']:+.4f}, TAF11_W1={sc_ot['taf11_w1']:.4f}"
            )
    elif args.cmd == "predict":
        pred = StemRoutePredictor(args.bundle).predict_target(args.target, top_k=args.top_k)
        if args.json:
            print(json.dumps(pred, indent=2))
            return
        print(f"=== StemRoute Prediction: {pred['target']} ({pred['source']}) ===")
        if "epistemic_uncertainty" in pred:
            print(
                f"  Epistemic u={pred['epistemic_uncertainty']:.5f} | L2={pred['l2_response_norm']:.4f} | "
                f"Plur shift={pred['pluripotency_mean_shift']:+.4f} | Cyc shift={pred['cell_cycle_mean_shift']:+.4f}"
            )
        else:
            print(f"  Specificity index={pred['specificity_index']:.3f}")
        print("  Top upregulated  :", ", ".join(f"{g} ({v:+.3f})" for g, v in pred["top_upregulated"]))
        print("  Top downregulated:", ", ".join(f"{g} ({v:+.3f})" for g, v in pred["top_downregulated"]))
    elif args.cmd == "flow":
        sampler = StemRouteFlowSampler(args.checkpoint, args.manifold, args.bundle)
        res = sampler.sample_target(args.target, n_cells=args.n_cells, n_steps=args.steps)
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
