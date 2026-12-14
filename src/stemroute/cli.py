"""Command-line interface for StemRoute & StemRoute-Flow."""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="stemroute",
        description="StemRoute: Spectral-Graph Conservation Routing & Single-Cell OT Framework",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("info", help="Print StemRoute architecture modules and available checkpoints")

    args = parser.parse_args()
    if args.cmd == "info":
        print("StemRoute & StemRoute-Flow (v1.0.0)")
        print("  Modules     : StemRouteE2E, GeneConservationHyperRouter, DifferentiableVcycSpectralLayer,")
        print("                ColdStartSequenceAttention, StemRouteFlowOT, StemRouteComboNet, FullGenomeDecoder")
        ckpts = sorted(Path("checkpoints").glob("*.pt")) if Path("checkpoints").exists() else []
        print("  Checkpoints :", [p.name for p in ckpts] if ckpts else "none in ./checkpoints")


if __name__ == "__main__":
    main()
