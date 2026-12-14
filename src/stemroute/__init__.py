"""StemRoute: Unified End-to-End Spectral-Graph Conservation Routing & Single-Cell OT Framework.

Public submission-grade package implementing:
  - StemRouteE2E        : Zero-y_val end-to-end differentiable conservation router,
                          train-only V_cyc orthogonal spectral projection, cold-start
                          sequence-attention branch, causal attribution, and native
                          single-forward aleatoric + epistemic uncertainty.
  - StemRouteFlowOT     : State-conditioned mini-batch Sinkhorn OT-CFM single-cell
                          velocity field with state-perturbation cross-attention and
                          bimodal pluripotency-exit Wasserstein preservation.
  - StemRouteComboNet   : Permutation-invariant set-attention combinatorial perturbation
                          model with explicit symmetric epistasis residual head.
  - FullGenomeDecoder   : Scalable 2,500 -> 18,080 full-genome readout decoder.
"""

from .combo import FullGenomeDecoder, StemRouteComboNet
from .e2e_model import StemRouteE2E, StemRouteE2EConfig, compute_train_vcyc_basis
from .flow_ot import StatePertCrossAttention, StemRouteFlowOT, sinkhorn_ot_match

__all__ = [
    "StemRouteE2E",
    "StemRouteE2EConfig",
    "compute_train_vcyc_basis",
    "StemRouteFlowOT",
    "StatePertCrossAttention",
    "sinkhorn_ot_match",
    "StemRouteComboNet",
    "FullGenomeDecoder",
]
