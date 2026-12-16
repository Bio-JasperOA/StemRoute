# Changelog

All notable software changes to **StemRoute** are documented here.

## [1.0.0] - 2026-12-16

### Added
- Modular four-stage CLI (`stemroute quick-mode`, `pretrain-basis`, `train-router`, `predict`, `flow-ot`, `--version`) and `python -m stemroute` entry point.
- Dataclass configuration layer (`stemroute.config`) and reproducible project-directory pipeline (`stemroute.pipeline`) with built-in `--demo` verification mode.
- `OrthogonalGradientDecoupledDSR` and `DualSubspaceConservationRouter` (`stemroute.dsr`) implementing exact Pythagorean $\mathcal{S} \oplus \mathcal{S}^{\perp}$ decomposition, stop-gradient decoupling, per-gene conservation routing, and SWPC.
- Multi-atlas foundation modules (`stemroute.foundation`, `stemroute.pancell`), state-conditioned Sinkhorn OT-CFM (`stemroute.flow_ot`), combinatorial set-attention epistasis (`stemroute.combo`), and automated unit + CLI end-to-end test suite (`tests/test_stemroute.py`).
- Official StemRoute logo (`assets/stemroute_icon.png`), method schematic (`assets/stemroute_architecture.png`), and software usage guide (`docs/usage.md`).
