<p align="center">
  <img src="assets/stemroute_icon.png" width="160" alt="StemRoute Logo">
</p>

<h1 align="center">StemRoute</h1>

<p align="center">
  <strong>Dual-Subspace Conservation Routing and Single-Cell Optimal Transport for Virtual Human Pluripotent Stem Cells</strong>
</p>

| | | | |
| :--- | :--- | :--- | :--- |
| **Version** | [![Version](https://img.shields.io/badge/version-1.0.0-blue.svg)](CHANGELOG.md) [![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org) | **Container** | [![Docker](https://img.shields.io/badge/Docker-ready-2496ED.svg)](Dockerfile) [![Platform](https://img.shields.io/badge/Platform-Linux%20%7C%20macOS-lightgrey.svg)](pyproject.toml) |
| **License** | [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE) [![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C.svg)](https://pytorch.org) | **Community** | [![Issues](https://img.shields.io/github/issues/Bio-JasperOA/StemRoute)](https://github.com/Bio-JasperOA/StemRoute/issues) [![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](https://github.com/Bio-JasperOA/StemRoute/pulls) |

`StemRoute` is a modular, leak-free Python framework for predicting genome-wide transcriptional responses and single-cell fate transitions under genetic perturbations in human pluripotent stem cells (hESCs/hiPSCs) and somatic lineages.

---

## Features

- **Dual-Subspace Orthogonal Gradient Decoupling (`DSR-OGD`)**  
  Decomposes perturbation responses into a conserved pan-lineage subspace ($\mathcal{S}$) and a strictly orthogonal target-specific complement ($\mathcal{S}^{\perp}$), eliminating gradient interference between L2 accuracy and target-discrimination objectives.

- **Per-Gene Conservation Routing & Spectral Calibration (`SWPC`)**  
  Learns an interpretable per-gene routing gate ($\lambda_j$) that transfers conserved housekeeping and cell-cycle programs across lineages while protecting stem-cell-exclusive pluripotency circuitry, paired with validation-only spectral Wiener denoising protecting cell-cycle eigenmodes ($V_{\mathrm{cyc}}$).

- **State-Conditioned Single-Cell Optimal Transport (`OT-CFM`)**  
  Transports resting control cells into perturbed single-cell distributions via entropic mini-batch Sinkhorn optimal transport and state–perturbation cross-attention, preserving bimodal fate heterogeneity.

- **Native `.h5ad` Ingestion & Interactive HTML Reports**  
  Directly ingests standard AnnData (`.h5ad`) perturbation screens with batch-matched control subtraction and automatically generates a self-contained interactive HTML report (`stemroute report-view`).

---

## Overview

`StemRoute` operates in four modular stages:

1. **Zero-leakage shared basis pretraining (`pretrain-basis`).** Extracts an orthonormal shared perturbation basis $U_{\mathcal{S}}$ and singular spectrum strictly from external perturbation atlases without touching held-out target-lineage labels.
2. **Dual-subspace conservation routing (`train-router`).** Trains `OrthogonalGradientDecoupledDSR` across $\mathcal{S} \oplus \mathcal{S}^{\perp}$ with stop-gradient decoupling ($\mathrm{sg}$), per-gene conservation gate $\lambda_j$, and smooth monotonic Spectral Wiener-Precision Calibration (`SWPC`).
3. **Perturbation response prediction & virtual screening (`predict`).** Predicts genome-wide shift vectors $\hat{\Delta}_p$ and top up-/down-regulated markers for unseen genetic perturbations, exporting structured `.npz` and `.csv` outputs.
4. **Single-cell optimal-transport synthesis (`flow-ot`).** Fits and integrates a state-conditioned Sinkhorn $W_2$ conditional flow matching velocity field ($\mathrm{d}x_t/\mathrm{d}t = v_{\theta}(x_t, t \mid \hat{\Delta}_p)$) to generate perturbed single-cell populations.

<p align="center">
  <img src="assets/stemroute_architecture.png" width="100%" alt="StemRoute Method Schematic">
</p>

---

## Installation

`StemRoute` requires Python 3.10 or later (CPU or CUDA GPU). We recommend installing with [`uv`](https://docs.astral.sh/uv/) or `pip`:

```bash
git clone https://github.com/Bio-JasperOA/StemRoute.git
cd StemRoute

# Option A: uv (recommended)
uv venv --python 3.12
source .venv/bin/activate
uv pip install -e .

# Option B: standard pip
pip install -e .

stemroute --version
```

---

## Quick start

### 1. One-command pipeline (`quick-mode`)

Run the complete pipeline directly from a raw single-cell AnnData (`.h5ad`) file and open the interactive HTML report:

```bash
stemroute quick-mode \
    --workdir stemroute_work \
    --project-name my_hesc_project \
    --h5ad-path path/to/perturb_atlas.h5ad \
    --pert-key target_gene \
    --ctrl-label non-targeting \
    --batch-key batch

stemroute report-view stemroute_work/my_hesc_project/stage5_report
```

Or verify your installation immediately on the built-in synthetic demo dataset (zero external downloads required):

```bash
stemroute quick-mode \
    --workdir stemroute_work \
    --project-name demo_run \
    --demo

stemroute report-view stemroute_work/demo_run/stage5_report
```

### 2. Step-by-step modular CLI

Each stage can also be executed independently, mirroring a reproducible multi-step workflow:

```bash
# Stage 0: Convert raw .h5ad into a leak-free StemRoute bundle
stemroute prepare-data \
    --workdir stemroute_work \
    --project-name my_project \
    --h5ad-path path/to/perturb_atlas.h5ad \
    --pert-key target_gene \
    --ctrl-label non-targeting \
    --batch-key batch

# Stage 1: Learn shared orthogonal basis U_S
stemroute pretrain-basis \
    --workdir stemroute_work \
    --project-name my_project \
    --pretrain-matrix-path stemroute_work/my_project/stage0_prepared/prepared_bundle.npz \
    --rank 64

# Stage 2: Train Dual-Subspace OGD Conservation Router
stemroute train-router \
    --workdir stemroute_work \
    --project-name my_project \
    --train-data-path stemroute_work/my_project/stage0_prepared/prepared_bundle.npz \
    --epochs 40

# Stage 3: Predict transcriptional shifts for unseen targets
stemroute predict \
    --workdir stemroute_work \
    --project-name my_project \
    --query-data-path stemroute_work/my_project/stage0_prepared/prepared_bundle.npz \
    --top-k 10

# Stage 4: Sample single-cell distributions via Sinkhorn OT-CFM
stemroute flow-ot \
    --workdir stemroute_work \
    --project-name my_project \
    --singlecell-data-path stemroute_work/my_project/stage0_prepared/prepared_bundle.npz \
    --n-cells 200

# Stage 5: Generate and view interactive HTML report
stemroute report --workdir stemroute_work --project-name my_project
stemroute report-view stemroute_work/my_project/stage5_report
```

### 3. Python API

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

## Documentation & Repository Layout

- [docs/usage.md](docs/usage.md) — Input bundle specification, CLI reference, and Python API examples (`DSR-OGD`, `FlowOT`, `ComboNet`, `FullGenomeDecoder`).
- [notebooks/quickstart_demo.ipynb](notebooks/quickstart_demo.ipynb) — Interactive quickstart notebook.
- [CHANGELOG.md](CHANGELOG.md) — Software release history.

```text
StemRoute/
├── .github/workflows/    # Automated CI tests
├── Dockerfile            # Reproducible container image
├── assets/               # Official logo and method schematic
├── docs/                 # Input schema and software usage guide
├── notebooks/            # Interactive quickstart walkthrough
├── src/stemroute/
│   ├── cli.py            # Modular CLI (quick-mode, prepare-data, pretrain-basis, train-router, predict, flow-ot, report, report-view)
│   ├── config.py         # Dataclass pipeline configuration objects
│   ├── io_h5ad.py        # Native AnnData (.h5ad) ingestion & batch-matched preprocessing
│   ├── pipeline.py       # End-to-end multi-stage execution engine
│   ├── report.py         # Interactive offline HTML report generator & viewer
│   ├── dsr.py            # DualSubspaceConservationRouter & OrthogonalGradientDecoupledDSR
│   ├── e2e_model.py      # StemRouteE2E, V_cyc basis & single-forward uncertainty
│   ├── foundation.py     # Multi-atlas translators, Token Transformer & Bayes directional routing
│   ├── pancell.py        # PanCellUnitZTranslator & PairwiseMetricNet
│   ├── flow_ot.py        # State-conditioned Sinkhorn OT-CFM single-cell flow
│   ├── combo.py          # StemRouteComboNet & FullGenomeDecoder
│   └── predict.py        # High-level inference & single-cell sampling helpers
└── tests/                # Automated unit, .h5ad ingestion, HTML report & CLI tests
```

---

## Testing

```bash
pytest -v tests/test_stemroute.py
```

---

## License

`StemRoute` is released under the [MIT License](LICENSE).
