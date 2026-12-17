<p align="center">
  <img src="assets/stemroute_icon.png" width="160" alt="StemRoute Logo">
</p>

<h1 align="center">StemRoute</h1>

<p align="center">
  <strong>Dual-Subspace Conservation Routing and Single-Cell Optimal Transport for Virtual Human Pluripotent Stem Cells</strong>
</p>

| | | | |
| :--- | :--- | :--- | :--- |
| **Version** | [![Version](https://img.shields.io/badge/version-1.0.0-blue.svg)](CHANGELOG.md) [![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org) | **Engines** | [![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C.svg)](https://pytorch.org) [![Rust](https://img.shields.io/badge/Rust-2021-DEA584.svg)](rust/stemroute-rs) |
| **License** | [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE) [![Docker](https://img.shields.io/badge/Docker-ready-2496ED.svg)](Dockerfile) | **Community** | [![Issues](https://img.shields.io/github/issues/Bio-JasperOA/StemRoute)](https://github.com/Bio-JasperOA/StemRoute/issues) [![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](https://github.com/Bio-JasperOA/StemRoute/pulls) |

`StemRoute` is a headless, installable perturbation modeling library and CLI available in **two complementary implementations**:

- **Python Library & CLI (`stemroute`)**: High-level `scikit-learn`/`scvi-tools`-style Python API (`import stemroute as sr; sr.StemRoute().fit_h5ad(...).predict(...).simulate_cells(...)`) plus modular CLI with memory-safe chunked `.h5ad` sparse streaming, GPU-accelerated `DSR-OGD` neural routing, `Sinkhorn OT-CFM` single-cell synthesis, combinatorial epistasis, and automated QC auditing.
- **Native Rust Edition (`stemroute-rs`)**: Zero-dependency compiled native binary for ultra-fast CPU inference, exact double-precision (`f64`) Dual-Subspace Conservation Routing + SWPC spectral calibration, and log-domain Sinkhorn optimal transport.

---

## Features

- **Dual-Subspace Orthogonal Gradient Decoupling (`DSR-OGD`)**  
  Decomposes perturbation responses into a conserved pan-lineage subspace ($\mathcal{S}$) and a strictly orthogonal target-specific complement ($\mathcal{S}^{\perp}$), eliminating gradient interference between L2 accuracy and contrastive target discrimination.

- **Memory-Safe Sparse `.h5ad` Streaming & Atomic I/O**  
  Processes large single-cell AnnData (`.h5ad`) screens in bounded sparse cell chunks with batch-matched control subtraction, strict finite/NaN validation, disjoint split verification, atomic writes, and machine-readable `qc_metrics.json`.

- **State-Conditioned Single-Cell Optimal Transport (`OT-CFM`)**  
  Transports resting control cells into perturbed single-cell populations via log-domain entropic Sinkhorn optimal transport and state–perturbation cross-attention.

- **Dual Python & Rust Implementations**  
  Use `stemroute` (Python/PyTorch) for GPU model training and `.h5ad` workflows, or `stemroute-rs` (zero-dependency Rust) for sub-millisecond HPC routing and Sinkhorn OT execution.

---

## Overview

`StemRoute` executes a leak-free modular pipeline:

1. **Chunked `.h5ad` ingestion (`prepare-data`).** Streams sparse single-cell counts in bounded chunks, computes batch-matched control-subtracted pseudobulk shifts, and builds control-only priors and PCA manifolds.
2. **Shared orthogonal basis extraction (`pretrain-basis`).** Fits an orthonormal shared perturbation basis $U_{\mathcal{S}}$ strictly on non-held-out perturbations.
3. **Dual-subspace conservation routing (`train-router`).** Trains `OrthogonalGradientDecoupledDSR` across $\mathcal{S} \oplus \mathcal{S}^{\perp}$ with stop-gradient decoupling ($\mathrm{sg}$), per-gene conservation gate $\lambda_j$, and SWPC calibration protecting cell-cycle eigenmodes $V_{\mathrm{cyc}}$.
4. **Perturbation prediction & OT-CFM synthesis (`predict`, `flow-ot`).** Outputs genome-wide shift predictions (`.npz` / `.csv`), orthogonality QC (`qc_metrics.json`), and Sinkhorn OT-CFM single-cell clouds.

<p align="center">
  <img src="assets/stemroute_architecture.png" width="100%" alt="StemRoute Method Schematic">
</p>

---

## Installation

### Python Library & CLI (`stemroute`)

Requires Python 3.10+ (CPU or CUDA GPU):

```bash
# Install directly from GitHub
pip install git+https://github.com/Bio-JasperOA/StemRoute.git

# Or install in editable / development mode
git clone https://github.com/Bio-JasperOA/StemRoute.git
cd StemRoute
pip install -e ".[full]"

# Build local distributable wheel (.whl) and sdist (.tar.gz)
uv build

stemroute --version
```

### Rust Edition (`stemroute-rs`)

Zero external crates — compiles offline in ~2 seconds with Rust 1.75+:

```bash
cd rust/stemroute-rs
cargo build --release
./target/release/stemroute-rs --version
```

---

## Quick start

### Python Library API (`import stemroute as sr`)

```python
import stemroute as sr

# 1. Fit directly from a sparse single-cell .h5ad AnnData file (or use `fit_matrices(...)` / `from_demo()`)
model = sr.StemRoute(rank=64, device="auto").fit_h5ad(
    "path/to/perturb_atlas.h5ad",
    pert_key="target_gene",
    ctrl_label="non-targeting",
    batch_key="batch",
)

# 2. Predict perturbation responses & exact orthogonal decomposition S (+) S^perp
preds = model.predict(["MED19", "REST", "NANOG"], top_k=10)
df = model.predict_dataframe(["MED19", "REST", "NANOG"], top_k=5)
gates = model.get_conservation_gates()

# 3. Synthesize perturbed single-cell populations via Sinkhorn OT-CFM
cells = model.simulate_cells("MED19", n_cells=200)

# 4. Save and reload as a single portable model artifact
model.save("my_stemroute_model.pt")
reloaded = sr.StemRoute.load("my_stemroute_model.pt")
```

Try the library immediately in 2 lines with zero external data:

```python
import stemroute as sr
model = sr.StemRoute.from_demo()
print(model.predict()["max_orthogonality_residual"])
```

### Python CLI (`stemroute`)

Run the complete leak-free pipeline directly from a raw single-cell `.h5ad` file:

```bash
stemroute quick-mode \
    --workdir stemroute_work \
    --project-name my_hesc_project \
    --h5ad-path path/to/perturb_atlas.h5ad \
    --pert-key target_gene \
    --ctrl-label non-targeting \
    --batch-key batch
```

Or run the self-contained synthetic demo (zero external downloads required):

```bash
stemroute quick-mode --workdir stemroute_work --project-name demo_run --demo
```

Step-by-step subcommands are also available (`prepare-data`, `pretrain-basis`, `train-router`, `predict`, `flow-ot`); see [docs/usage.md](docs/usage.md).

### Rust CLI (`stemroute-rs`)

```bash
# Self-contained DSR + SWPC + Sinkhorn OT demo with QC metrics
stemroute-rs demo --workdir stemroute_rs_work --project-name demo_run

# Batch Dual-Subspace routing from CSV matrices
stemroute-rs route \
    --basis basis.csv --cons cons.csv --nat nat.csv --null null.csv \
    --lambda lambda.csv --bias bias.csv --out routed_out --top-k 10

# Log-domain Entropic Sinkhorn optimal transport between cell clouds
stemroute-rs sinkhorn --source ctrl.csv --target pert.csv --eps 0.05 --iters 40 --out ot_out

# Native latency & orthogonality benchmark
stemroute-rs benchmark --targets 100 --genes 2500 --rank 128
```

### Low-Level PyTorch Modules

```python
import torch
from stemroute import (
    OrthogonalGradientDecoupledDSR,
    orthogonal_gradient_decoupled_loss,
)

model = OrthogonalGradientDecoupledDSR(
    n_genes=2500,
    n_spec=128,
    n_conserved_branches=4,
    d_target_ctx=14,
    d_null_feat=6,
)

y_hat, y_hat_ogd, y_s, y_p, alpha_g, gamma_k = model.forward_decoupled(
    cons_branches, native_branch, target_ctx, null_feat,
    vt_full, vt_proj, s_norm, lam_prior,
)
loss_s, loss_p = orthogonal_gradient_decoupled_loss(y_s, y_p, y_true, vt_proj)
(loss_s + loss_p).backward()
```

---

## Repository Layout

```text
StemRoute/
├── Dockerfile                # Reproducible container image
├── assets/                   # Official logo and method schematic
├── docs/                     # Input schema and software usage guide
├── notebooks/                # Quickstart walkthrough notebook
├── rust/stemroute-rs/        # Zero-dependency native Rust edition (DSR + SWPC + Sinkhorn OT)
├── src/stemroute/            # Hardened Python/PyTorch package
│   ├── api.py                # High-level StemRoute library class (fit_h5ad, fit_matrices, predict, simulate_cells, save/load)
│   ├── cli.py                # Headless CLI (quick-mode, prepare-data, pretrain-basis, train-router, predict, flow-ot)
│   ├── config.py             # Dataclass pipeline configuration objects
│   ├── io_h5ad.py            # Memory-safe chunked sparse .h5ad ingestion & atomic I/O
│   ├── pipeline.py           # Validated multi-stage execution engine + QC metrics
│   ├── dsr.py                # DualSubspaceConservationRouter & OrthogonalGradientDecoupledDSR
│   ├── e2e_model.py          # StemRouteE2E, V_cyc basis & single-forward uncertainty
│   ├── foundation.py         # Multi-atlas translators, Token Transformer & Bayes directional routing
│   ├── pancell.py            # PanCellUnitZTranslator & PairwiseMetricNet
│   ├── flow_ot.py            # State-conditioned Sinkhorn OT-CFM single-cell flow
│   ├── combo.py              # StemRouteComboNet & FullGenomeDecoder
│   └── predict.py            # High-level inference & single-cell sampling helpers
└── tests/                    # Automated unit, streaming .h5ad, QC & CLI tests
```

---

## Testing

```bash
# Python unit & end-to-end integration tests
pytest -v tests/test_stemroute.py

# Rust unit tests
cargo test --manifest-path rust/stemroute-rs/Cargo.toml
```

---

## License

`StemRoute` is released under the [MIT License](LICENSE).
