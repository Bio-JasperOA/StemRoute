# StemRoute Usage Guide

## 0. High-Level Python Library API (`sr.StemRoute`)

For interactive analysis, Jupyter notebooks, or integration into downstream Python pipelines, use the top-level `StemRoute` estimator class:

```python
import stemroute as sr

# Fit from an .h5ad AnnData file (chunked sparse streaming)
model = sr.StemRoute(rank=64, device="auto").fit_h5ad(
    "perturb_atlas.h5ad",
    pert_key="target_gene",
    ctrl_label="non-targeting",
    batch_key="batch",
)

# Or fit directly from in-memory NumPy arrays:
# model = sr.StemRoute(rank=64).fit_matrices(y_deltas, gene_names=genes, target_names=targets, ctrl_cells=ctrl_X, fit_flow=True)

# Or run the built-in synthetic demo:
# model = sr.StemRoute.from_demo()

out = model.predict(["MED19", "REST"], top_k=10)
df = model.predict_dataframe(["MED19", "REST"], top_k=5)
decomp = model.decompose(["MED19"])                  # exact S (+) S^perp split + orthogonality residual
gates = model.get_conservation_gates()               # learned per-gene routing weights alpha_g in (0, 1)
cells = model.simulate_cells("MED19", n_cells=200)   # Sinkhorn OT-CFM single-cell transport

model.save("stemroute_model.pt")
reloaded = sr.StemRoute.load("stemroute_model.pt")
```

---

## 1. Input Bundle Format (`.npz`)

`stemroute quick-mode` and the individual stage commands operate on NumPy `.npz` archives so preprocessing stays decoupled from model training and zero held-out target leakage is enforced by construction.

| Key | Shape | Stage(s) | Description |
| :--- | :--- | :--- | :--- |
| `pretrain_deltas` | `(N_pre, G)` | `pretrain-basis` | External non-target-lineage perturbation response matrix used solely to fit the orthonormal shared basis $V_{\mathcal{S}}$. |
| `cons_train` | `(N_tr, K_cons, G)` | `train-router` | Conserved multi-atlas / graph branch predictions for training targets. |
| `nat_train` | `(N_tr, G)` | `train-router` | Target-lineage native chromatin/GRN branch predictions for training targets. |
| `ctx_train` | `(N_tr, D_ctx)` | `train-router` | Zero-label target context descriptors (e.g., cross-atlas self-consistency). |
| `null_train` | `(N_tr, G, D_null)` | `train-router` | Full-rank per-(target, gene) features feeding the orthogonal complement branch $\mathcal{S}^{\perp}$. |
| `y_train` | `(N_tr, G)` | `train-router` | Observed batch-matched training perturbation delta vectors. |
| `cons_val`, `nat_val`, `ctx_val`, `null_val`, `y_val` | `(N_val, ...)` | `train-router` (optional) | Held-out validation split used only for read-only RMSE logging / calibration. |
| `lam_prior` | `(G,)` | `train-router` (optional) | Prior per-gene conservation scores in $[0, 1]$. |
| `gene_names` | `(G,)` | `train-router`, `predict` | HGNC gene symbols aligned to columns `0..G-1`. |
| `cons_query`, `nat_query`, `ctx_query`, `null_query` | `(N_q, ...)` | `predict` | Feature tensors for unseen query perturbation targets. |
| `query_targets` | `(N_q,)` | `predict` | Target gene symbols for query rows. |
| `ctrl_pca` | `(N_cells, D_sc)` | `flow-ot` | Control single-cell coordinates in PCA latent space. |
| `ctrl_state` | `(N_cells, D_state)` | `flow-ot` | Basal cell-state covariates (e.g., pluripotency, cell cycle, stress). |
| `pca_proj` | `(D_sc, G)` | `flow-ot` | Linear projection mapping $G$-gene shifts into the single-cell PCA basis. |
| `u_plur_hat` | `(D_sc,)` | `flow-ot` | Unit vector defining the pluripotency-exit axis in PCA space. |

---

## 2. Output Directory Layout

Running `stemroute quick-mode --workdir work --project-name my_run` creates a deterministic project tree:

```text
work/my_run/
├── stage0_prepared/
│   └── prepared_bundle.npz           # Leak-free bundle created by `prepare-data` (when using .h5ad)
├── stage1_basis/
│   └── shared_basis.npz              # Orthonormal basis V_S and normalized singular spectrum
├── stage2_router/
│   └── stemroute_dsr_ogd.pt          # Trained OrthogonalGradientDecoupledDSR checkpoint + V_cyc
├── stage3_predictions/
│   ├── predicted_shifts.npz          # Predicted deltas, S / S^perp components, learned gates alpha_g
│   └── top_predicted_responses.csv   # Ranked top upregulated / downregulated genes per target
├── stage4_flow_ot/
│   ├── stemroute_flow_ot.pt          # Trained Sinkhorn OT-CFM velocity network
│   └── sampled_singlecell_clouds.npz # Transported single-cell clouds per query target
├── qc_metrics.json                   # Orthogonality residuals, split-disjointness audit & timings
└── run_manifest.json                 # Paths to all stage artifacts
```

---

## 3. Native Rust Edition (`stemroute-rs`)

For lightweight, zero-dependency HPC inference on CPU clusters:

```bash
cd rust/stemroute-rs
cargo build --release
./target/release/stemroute-rs demo --workdir stemroute_rs_work --project-name demo_run
./target/release/stemroute-rs benchmark --targets 100 --genes 2500 --rank 128
```

---

## 4. Additional Python Modules

### Single-Cell Optimal Transport (`StemRouteFlowOT`)

```python
import torch
from stemroute import StemRouteFlowOT, sinkhorn_ot_match

u_plur = torch.randn(64)
flow = StemRouteFlowOT(u_plur_hat=u_plur, z_dim=64, state_dim=4, cond_dim=64)
z_perturbed = flow.integrate(z0, s0, delta_1, bio_1, n_steps=8)
```

### Combinatorial Perturbations (`StemRouteComboNet`) & Full-Genome Decoding

```python
import torch
from stemroute import StemRouteComboNet, FullGenomeDecoder

combo = StemRouteComboNet(gene_feat_dim=64, n_genes=2500)
delta_ab, _, delta_epi = combo(h_a, h_b, is_double=torch.ones(8))

decoder = FullGenomeDecoder(n_core=2500, n_full=18080, rank=128)
full_genome_delta = decoder(delta_ab)
```
