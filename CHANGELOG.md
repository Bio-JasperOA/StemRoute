# Changelog

All notable software changes to **StemRoute** are documented here.

## [1.0.0] - 2026-12-17

### Added
- High-level Python library API (`stemroute.StemRoute`) supporting `fit_h5ad`, `fit_matrices`, `fit_bundle`, `from_demo`, `predict`, `predict_dataframe`, `decompose`, `get_conservation_gates`, `simulate_cells`, and portable atomic `save`/`load`.
- Memory-safe chunked sparse `.h5ad` ingestion (`stemroute.io_h5ad`), headless modular CLI (`stemroute quick-mode`, `prepare-data`, `pretrain-basis`, `train-router`, `predict`, `flow-ot`, `--version`), and automated QC auditing (`qc_metrics.json`).
- Zero-dependency native Rust edition (`rust/stemroute-rs`, `stemroute-rs` binary) providing double-precision (`f64`) Dual-Subspace Conservation Routing, SWPC spectral calibration, log-domain Sinkhorn optimal transport, and native latency benchmarking.
- Dataclass configuration layer (`stemroute.config`), `OrthogonalGradientDecoupledDSR` and `DualSubspaceConservationRouter` (`stemroute.dsr`), multi-atlas foundation modules (`stemroute.foundation`, `stemroute.pancell`), state-conditioned Sinkhorn OT-CFM (`stemroute.flow_ot`), combinatorial set-attention epistasis (`stemroute.combo`), and automated unit + `.h5ad` + library API test suite (`tests/test_stemroute.py`).
- Official StemRoute logo (`assets/stemroute_icon.png`), method schematic (`assets/stemroute_architecture.png`), and software usage guide (`docs/usage.md`).
