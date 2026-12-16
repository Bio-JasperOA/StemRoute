<p align="center">
  <img src="assets/stemroute_icon.png" width="160" alt="StemRoute Logo">
</p>

<h1 align="center">StemRoute</h1>

<p align="center">
  <strong>Conservation-Routed Perturbation &amp; Single-Cell Optimal Transport for Virtual Human Pluripotent Stem Cells</strong>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License: MIT"></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB.svg" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/PyTorch-2.x-EE4C2C.svg" alt="PyTorch 2.x">
</p>

**StemRoute** (paired with its 23-channel pan-genome foundation scaling **StemRoute-Foundation**, single-cell optimal-transport module **StemRoute-Flow**, and combinatorial epistasis module **StemRoute-Combo**) is a leak-free virtual cell framework for predicting genome-wide transcriptional and single-cell fate responses to genetic perturbations in human embryonic stem cells (H1 hESCs), somatic lineages, combinatorial CRISPRa screens, and zero-shot unseen cell types.

## Architecture Overview

<p align="center">
  <img src="assets/stemroute_architecture.png" width="100%" alt="StemRoute Dual-Subspace OGD & OT-CFM Architecture">
</p>

1. **`StemRoute` & `StemRouteE2E` (`src/stemroute/e2e_model.py`)**:
   - **Dual-Encoder Conservation Architecture**: Integrates multi-kernel RKHS representations across 15 orthogonal prior views with a dual-head graph neural network (`Conserved 2-hop` cellular machinery propagation + `H1-native 1-hop` cis-regulatory TF–chromatin branch).
   - **Per-Gene Conservation Router ($\lambda_j$)**: End-to-end differentiable HyperNet routing conserved housekeeping/cell-cycle/UPR programs to cross-lineage transfer while protecting H1-exclusive pluripotency targets (`POU5F1`, `SOX2`, `NANOG`) from somatic negative transfer.
   - **Cell-Cycle Orthogonal Spectral Coupling ($V_{\mathrm{cyc}}$)**: Protects unsupervised training cell-cycle eigenmodes (`V_spec[:, 2:6]`) during OOD hubness debiasing, verified under both validation-calibrated and strictly zero-$y_{\mathrm{val}}$ Pooled Nested-OOF protocols.
   - **Cold-Start Cross-Modal Sequence Attention & Native 1-Forward Uncertainty**: Attends over `ESM-2`, `AlphaGenome`, `ProTrek`, `DepMap`, `CORUM`, and `ENCODE H1 Epigenome` tokens while decoupling experimental replicate (aleatoric) noise from OOD epistemic risk in a single forward pass (`0.039 ms/target`).

2. **`PanCellUnitZTranslator` & `PairwiseMetricNet` (`src/stemroute/pancell.py`)**:
   - Variance-unified five-lineage cross-cell perturbation translator pretrained across 3,052 somatic perturbations (`K562, RPE1, Jurkat, HepG2`) with exact per-gene measured-column masking and `train_gene_scale` physics mapping (`RMSE 0.03797` solo, surpassing all 19 baselines without graph propagation), paired with dual-subspace nonlinear metric attention and abstention-aware conservation-routed fusion.

3. **`StemRoute-DSR-OGD` & `StemRoute-Foundation` (`src/stemroute/dsr.py`, `src/stemroute/foundation.py`)**:
   - Scales conservation-routed perturbation translation across **23 independent zero-leakage human perturbation channels** (`>3.0M` single cells: batch-matched `log1p(CP10K)` `Doctor 2024 KOLF2.1J` pan-genome hiPSC + 11,533-target `PluripotentDenoisingAutoencoder` & `STATE-SE-600M` retrieval channel, `Feng 2026` hiPSC, `X-Atlas/Orion`, `Replogle/Nadig`, and `Joung 2023` TF-Atlas; `99/100` locked test pluripotent coverage, `0.00%` H1 test leakage).
   - Implements **`OrthogonalGradientDecoupledDSR`** (`StemRoute-DSR-OGD`, exact Pythagorean $\mathcal{S} \oplus \mathcal{S}^\perp$ orthogonal decomposition with `detach()` gradient decoupling between L2/program supervision in $\mathcal{S}$ and `OOF-ONS` + symmetric InfoNCE in $\mathcal{S}^\perp$), `compute_cross_atlas_self_consistency` ($r=+0.7688$ with unseen H1 accuracy), `PanCellFoundationTranslator`, `CrossLineageGeneProgramTransformer`, `PerGeneChannelMixerFiLM`, `DualTempMetricNet`, `NullspaceGeneTranslator`, `three_band_spectral_equalize`, and `bayes_projected_directional_route`.

4. **`StemRoute-Flow` & `StemRouteFlowOT` (`src/stemroute/flow_ot.py`)**:
   - State-conditioned mini-batch Sinkhorn optimal-transport conditional flow matching (OT-CFM) with **State–Perturbation Cross-Attention**, sliced 2-Wasserstein / variance-trace regularization, and bimodal pluripotency-exit preservation.

5. **`StemRoute-Combo` & `FullGenomeDecoder` (`src/stemroute/combo.py`)**:
   - Permutation-invariant set-attention combinatorial perturbation encoder with symmetric epistasis residual head (`Norman 2019` 3-regime K562 double CRISPRa benchmark) and scalable `2,500 → 18,080` full-genome decoder (`0.044 ms/target`, `34.4 MB` VRAM).

## Verified Headline Benchmarks

| Benchmark Suite | Scale & Protocol | StemRoute / StemRoute-Foundation Performance |
| :--- | :--- | :--- |
| **Track 2: `StemRoute-Foundation-DSR` (Locked H1, Unified 8/8 SOTA)** | 23 independent human channels + `SE-600M` (`>3M` cells, 0% H1 test leakage), 100 unseen targets, vs. **all 25 comparators** (incl. `STATE-SE-600M` & 5 matched 23-ch models) | **8 / 8 strict #1 (Aggregate = `1.00`)**: **`RMSE 0.03614`** (**`+15.95%`** vs Mean; beats pre-OGD `0.03642` on **`75/100`** targets, `Wilcoxon p = 1.01×10⁻⁶`; **`86–92/100`** wins & **`boot_p < 2.5×10⁻⁴`**, **`Wilcoxon p = 2.8×10⁻¹⁶–1.9×10⁻¹³`** vs `STATE-SE-600M 0.04291` and all 5 matched 23-ch models `0.04015–0.04181`), **`MAE 0.02229` (#1)**, **`PDS_cos 0.8474` (#1)**, **`DES 0.2100` (#1)**, **`Top-1 31.0%` (#1)**, **`S30 r_c 0.4911` (#1)**, **`Cell Cycle ρ +0.7341` (#1)**, **`Pluripotency ρ +0.4872` (#1)**; standalone single-model **`StemRoute-DSR-OGD`** hits **`RMSE 0.03580` (`MAE 0.02177`, `DES 0.2127`, `Plur +0.4908`, 5/5 seeds improved by `y_P`)**; L2-optimal `Super-Core` hits **`RMSE 0.03492`** (**`+18.79%`** vs Mean, **`1.86×`** best baseline gain) |
| **Track 2: Full 300-Target H1 5-Fold CV** | All 300 H1 CRISPRi targets (5 × 60, 0% fold leakage) | **5 / 5 fold wins**: **`RMSE 0.03572 ± 0.00274`** (**`+19.08%`** vs Mean `0.04414`, **Wilcoxon $p = 2.15\times 10^{-31}$**), `MAE 0.02209`, `PDS 0.8279`, `DES 0.2297`, **`Top-1 31.0%`** (up to `40.0%`), `Cell Cycle ρ +0.6452`, **`Pluripotency ρ +0.5510`** |
| **Track 1: `StemRoute` (Equal-12-Prior Parity)** | 414,694 cells, 100 unseen targets, identical 12 priors | **8 / 8 strict #1** (`RMSE 0.03748` / `+12.84%` vs Mean / **`+26.7%` more error reduction than best baseline**; `MAE 0.02293`, `PDS_cos 0.7954`, `DES 0.2025`, `Top-1 14.0%`, `S30 r_c 0.4346`, `Cell Cycle ρ +0.6930`, `Pluripotency ρ +0.3710`; **paired bootstrap $p = 0.0055\text{--}0.0270$, Wilcoxon $p = 1.1\times 10^{-5}\text{--}5.1\times 10^{-5}$** vs all 4 equal-anchor baselines) |
| **Track 1: Full 300-Target H1 5-Fold CV** | All 300 H1 CRISPRi targets (5 × 60, 12 priors) | **5 / 5 fold wins**: **`RMSE 0.03885 ± 0.00298`** vs `0.04247` Linear (`Wilcoxon p = 3.22 × 10^-26`), `MAE 0.02411`, `DES 0.2073`, `Cell Cycle ρ +0.5390`, `Pluripotency ρ +0.3783` |
| **Zero-$y_{\mathrm{val}}$ Pooled Nested-OOF** | 0.00% $y_{\mathrm{val}}$ touched, locked H1 | `RMSE 0.03792`, `MAE 0.02320`; 100% Cold-Start `RMSE 0.03946` (**`+8.23%`** vs Mean) |
| **Fair 8-Model Single-Cell OT** | 84,343 H1 cells, 100 unseen targets | **5 / 5 strict #1** (`E-dist 0.4801`, `MMD 0.02143`, `SW_2 0.2444`, `Δσ r +0.137`, `Exit ρ +0.333`); OT-CFM upgrade: `E-dist 0.4774`, `MMD 0.02119`, **`Exit ρ +0.3519`**, `TAF11 W_1 0.0923` |
| **4-Lineage Blind LOCO** | K562 (406), RPE1 (122), Jurkat (119), HepG2 (119) | `#1 PDS_cos` across K562 (`0.725`), RPE1 (`0.874`), HepG2 (`0.880`) |
| **External Cross-Lab Cohorts (`StemRoute-DSR`)** | Pure-Native Adamson UPR (n=86), KOLF2.1J hiPSC (n=25) | **Adamson UPR: strict 5/5 #1** (`RMSE 0.09150` vs `GEARS 0.09234`, `MAE 0.06297`, `r_c +0.4380`, `PDS_cos 0.7549` winning 5/5 folds, `DES 0.4722`); **KOLF2.1J hiPSC: beats GEARS/CPA/ResMLP 5/5** (`RMSE 0.09850`, `MAE 0.07196`, **`r_c +0.2066`** vs `GEARS +0.1242`, `+66.3%`, Wilcoxon `p = 0.0183`, `PDS 0.6300`, `DES 0.1279`) |
| **Independent Cross-Lab Blind Validation (`Feng 2026`)** | 0% `Feng`/`KOLF` training data (Track 1 virtual H1 screen vs real `Feng 2026` hiPSC CRISPRi) | **34-Donor (`n=89`)**: mean cos `+0.191` (`85.4%` pos, `p = 3.86e-13`), **Top-25% (`n=23`) `cos = +0.323` (`23/23 = 100%` pos, `p = 1.19e-7`)**, impact `ρ = +0.437` (`p = 1.83e-5`); **GW (`n=1,116`)**: `63.1%` pos (`p = 2.45e-29`), **6/6 programs validated (`p <= 4.9e-3`)**, `MED10`/`SMC3`/`NANOG`/`POU5F1`/`MED18` confirmed |
| **Norman 2019 3-Regime Combo** | 111,445 cells, 105 singlets, 131 doublets | **4/4 #1** on 2/2 Seen (`RMSE 0.05634`, `Epistasis r +0.637`); **3/3 #1** on 1/2 Seen (`RMSE 0.08716`, `r 0.751`, `DES 0.388`) |
| **Zero-Shot Unseen Cell-Type Transfer** | 0 target-lineage perturbation labels | H1 WT Router (`Plur 0.202` vs `Cyc 0.631`) cuts RMSE **−36.7%** vs Naive Somatic (`PDS 0.781`); 4/4 somatic unseen lineages beat Zero-Change (`PDS 0.757–0.859`) |

## Quickstart Installation, CLI Inference & Verification

```bash
pip install -e .
pytest -v tests/test_stemroute.py            # 15/15 automated unit tests (incl. OGD zero-leakage)
stemroute info                               # Package overview
stemroute summary                            # Verified benchmark headline table
stemroute predict --target MED19 --top-k 8   # Held-out H1 target knockdown response
stemroute predict --target REST --top-k 8    # Unscreened prospective H1 TF virtual screen
stemroute flow --target MED19 --n-cells 200  # Single-cell OT pluripotency-exit sampling
```

## Single-Command Reproducibility

```bash
bash reproduce.sh        # Exports Tables S1-S6, Source Data, Zero-Shot Audit, ED Fig 1 & CLI checks
make test                # Runs full pytest suite
make predict TARGET=REST # Runs CLI virtual CRISPRi prediction
```

## Repository Structure

- `assets/` — Official `StemRoute` logo (`stemroute_icon.png`) and framework architecture diagram (`stemroute_architecture.png`).
- `src/stemroute/` — Clean, version-free Python package (`dsr.py`, `e2e_model.py`, `pancell.py`, `foundation.py`, `flow_ot.py`, `combo.py`, `predict.py`, `cli.py`), including `DualSubspaceConservationRouter` (`StemRoute-DSR`, exact Pythagorean $\mathcal{S} \oplus \mathcal{S}^\perp$ orthogonal decomposition, smooth monotonic SWPC, per-gene conservation gate $\alpha_g$, and OOF-ONS).
- `checkpoints/` — Exported portable checkpoints (`stemroute_zero_yval_summary.pt`, `stemroute_flow_ot_unified.pt`).
- `notebooks/quickstart_demo.ipynb` — 2-minute interactive quickstart walkthrough.
- `tests/` — 15 automated unit tests verifying Pythagorean dual-subspace orthogonality, Orthogonal Gradient Decoupling zero-gradient leakage, OOF-ONS gradient flow, foundation translators/transformers, nullspace directional routing, CLI end-to-end prediction, and checkpoint sampling.

## Biophysical Mechanism Highlights & Robustness

- **2×2 Biophysical Law of the Human Pluripotent Perturbome**: Joint auditing of 300 H1 CRISPRi perturbations (median split-half replicability `0.9157`) and 280 shared somatic knockdowns reveals four distinct quadrants: Conserved Shared Core (`Myc` FDR `1.42e-40`, `Cell Cycle` `4.77e-15`, `UPR` `2.87e-10`), Conserved Complex Nullspace (`CORUM` `n=632`, conservation FDR `7.68e-18`, nullspace enrichment FDR `1.83e-5`), hESC-Native Low-Rank Attractor (`Core Pluripotency` somatic $r=0.000$, FDR `2.76e-4`; `H1 Bivalent` $r=0.000$, FDR `6.88e-3`), and Rewired TF/Stress Nullspace (`Human TFs` conservation FDR `2.74e-6`, nullspace FDR `9.58e-4`; `Apoptosis` FDR `7.62e-6`).
- **Unsupervised Epigenetic Gate Recovery**: Without chromatin/pathway supervision, the learned per-gene gate $\alpha_g$ independently recovers `CORUM` (`FDR 5.55e-36`), `Cell Cycle` (`9.38e-32`), `Myc` (`5.02e-23`) vs. `Core Pluripotency` (`3.26e-4`), `H1 Bivalent` (`1.59e-3`), and `Human TFs` (`5.95e-3`).
- **Noise-Adjusted Bayes Ceiling, 23-Ch OGD Ablations & Cross-Lab `Feng 2026` Blind Validation**: Captures **`30.0%` (`31.2%` L2-Core, `28.0%` 1-Model DSR-OGD)** of theoretical learnable variance (split-half noise floor `0.00851` — **`1.9–2.0×` `CPA +23-Ch`**, **`50×` `STATE-SE-600M`**), wins **`83–96%`** across all 5 subgroups, proves OGD (`+0.00087`, `p = 2.88e-6`), Zero-H1 11K-AE (`+0.00100`, `p = 8.44e-5`), and Cross-Atlas Transformer (`+0.00023`, `p = 0.028`) in matched 23-channel ablations, passes 23-ch 300-target 5-fold CV (`0.03685 ± 0.00225`, `235/300` wins, $p=6.90\times 10^{-23}$), and blindly validates on real `Feng 2026` 34-donor (`n=89`, Top-25% `23/23` positive `p = 1.19e-7`) and genome-wide (`n=1,116`, `6/6` programs `p <= 4.9e-3`) hiPSC Perturb-seq with `0%` `Feng`/`KOLF` training data.
