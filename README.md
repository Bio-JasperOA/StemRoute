<p align="left">
  <img src="assets/stemroute_icon.png" alt="StemRoute Icon" width="112" />
</p>

# StemRoute & StemRoute-Flow

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**StemRoute**, **StemRoute-Flow**, and **StemRoute-Combo** provide a modular, version-free PyTorch framework for spectral–graph conservation-routed genetic perturbation modeling, state-conditioned single-cell optimal transport, and permutation-invariant combinatorial perturbation prediction in human pluripotent stem cells.

## Repository Structure

```text
StemRoute/
├── src/stemroute/
│   ├── __init__.py       # Lazy package exports
│   ├── e2e_model.py      # StemRouteE2E, GeneConservationHyperRouter, DifferentiableVcycSpectralLayer, ColdStartSequenceAttention
│   ├── flow_ot.py        # StemRouteFlowOT, StatePertCrossAttention, mini-batch Sinkhorn OT-CFM
│   ├── combo.py          # StemRouteComboNet (permutation-invariant set attention) & FullGenomeDecoder
│   ├── predict.py        # StemRoutePredictor & StemRouteFlowSampler inference interfaces
│   └── cli.py            # Command-line interface (`stemroute info|summary|predict|flow`)
├── checkpoints/
│   ├── stemroute_zero_yval_summary.pt   # Zero-y_val Pooled Nested-OOF StemRoute checkpoint
│   └── stemroute_flow_ot_unified.pt     # State-conditioned Sinkhorn OT-CFM checkpoint
├── assets/
│   └── stemroute_icon.png               # StemRoute emblem
├── notebooks/                           # Interactive quickstart notebook
├── tests/                               # Automated architectural invariance & CLI unit tests
├── Makefile                             # Standard test & CLI shortcuts
├── pyproject.toml
└── requirements.txt
```

## Core Architecture Modules

1. **Conservation-Routed Perturbation Encoder (`src/stemroute/e2e_model.py`)**
   - Combines multi-kernel RKHS representations with dual-head graph neural encoding (`Conserved 2-hop` pathway propagation and `H1-native 1-hop` cis-regulatory projection).
   - **Per-Gene Conservation Router (`GeneConservationHyperRouter`)**: Learns gene-level routing weights $\lambda_j \in [0.03, 0.98]$ balancing cross-lineage transfer and stem-cell-native representations.
   - **Spectral Eigenmode Protection (`DifferentiableVcycSpectralLayer`)**: Orthogonal projection layer preserving unsupervised training cell-cycle eigenmodes during spectral coupling.
   - **Cold-Start Sequence Attention (`ColdStartSequenceAttention`)**: Cross-modal attention over sequence, epigenomic, and complex priors.
   - **Decoupled Uncertainty Head**: Single-forward heteroscedastic aleatoric and epistemic uncertainty estimation.

2. **Single-Cell Optimal Transport Flow (`src/stemroute/flow_ot.py`)**
   - `StemRouteFlowOT`: State-conditioned mini-batch Sinkhorn optimal-transport conditional flow matching (OT-CFM) with `StatePertCrossAttention` for distributional single-cell trajectory generation.

3. **Combinatorial Epistasis & Full-Genome Decoding (`src/stemroute/combo.py`)**
   - `StemRouteComboNet`: Permutation-invariant set-attention encoder with an explicit symmetric interaction residual head.
   - `FullGenomeDecoder`: Low-memory decoder scaling from core evaluation panels (`2,500` genes) to full-genome expression readouts (`18,080` genes).

4. **Inference & CLI (`src/stemroute/predict.py`, `src/stemroute/cli.py`)**
   - `StemRoutePredictor` and `StemRouteFlowSampler` expose clean programmatic and CLI interfaces (`stemroute info`, `stemroute summary`, `stemroute predict`, `stemroute flow`) over user-generated or released inference bundles.

## Installation & Quickstart

```bash
git clone https://github.com/Bio-JasperOA/StemRoute.git
cd StemRoute
pip install -e .
```

Verify installation and architectural invariance tests:

```bash
stemroute info
pytest -v tests/test_stemroute.py
```

## Loading Checkpoints

```python
import torch

flow_ckpt = torch.load("checkpoints/stemroute_flow_ot_unified.pt", map_location="cpu", weights_only=False)
bulk_ckpt = torch.load("checkpoints/stemroute_zero_yval_summary.pt", map_location="cpu", weights_only=False)
```

## License

Released under the [MIT License](LICENSE).
