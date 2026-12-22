"""StemRoute: Unified Spectral-Graph Conservation Routing & Single-Cell OT Framework.

Public submission-grade package implementing:
  - StemRoute            : High-level scikit-learn / scvi-tools style estimator
                           (`fit_h5ad`, `fit_matrices`, `predict`, `decompose`,
                           `get_conservation_gates`, `simulate_cells`, `save`/`load`).
  - StemRouteE2E         : Zero-y_val end-to-end differentiable conservation router,
                           train-only V_cyc orthogonal spectral projection, cold-start
                           sequence-attention branch, causal attribution, and native
                           single-forward aleatoric + epistemic uncertainty.
  - StemRouteFlowOT      : State-conditioned mini-batch Sinkhorn OT-CFM single-cell
                           velocity field with state-perturbation cross-attention and
                           bimodal pluripotency-exit Wasserstein preservation.
  - StemRouteComboNet    : Permutation-invariant set-attention combinatorial perturbation
                           model with explicit symmetric epistasis residual head.
  - FullGenomeDecoder    : Scalable 2,500 -> 18,080 full-genome readout decoder.
  - StemRoutePredictor   : End-to-end bulk and prospective TF perturbation inference API.
  - StemRouteFlowSampler : Checkpoint-backed single-cell optimal-transport sampler.
"""

__version__ = "1.0.0"

from .config import (
    BaseProjectConfig,
    FlowOTConfig,
    PredictConfig,
    PrepareDataConfig,
    PretrainBasisConfig,
    QuickModeConfig,
    TrainRouterConfig,
)
from .predict import StemRouteFlowSampler, StemRoutePredictor

_LAZY_TORCH_EXPORTS = {
    "StemRoute": (".api", "StemRoute"),
    "create_demo_dataset": (".pipeline", "create_demo_dataset"),
    "prepare_h5ad_to_bundle": (".io_h5ad", "prepare_h5ad_to_bundle"),
    "run_prepare_data": (".pipeline", "run_prepare_data"),
    "run_pretrain_basis": (".pipeline", "run_pretrain_basis"),
    "run_train_router": (".pipeline", "run_train_router"),
    "run_predict": (".pipeline", "run_predict"),
    "run_flow_ot": (".pipeline", "run_flow_ot"),
    "run_quick_mode": (".pipeline", "run_quick_mode"),
    "StemRouteE2E": (".e2e_model", "StemRouteE2E"),
    "StemRouteE2EConfig": (".e2e_model", "StemRouteE2EConfig"),
    "compute_train_vcyc_basis": (".e2e_model", "compute_train_vcyc_basis"),
    "StemRouteFlowOT": (".flow_ot", "StemRouteFlowOT"),
    "StatePertCrossAttention": (".flow_ot", "StatePertCrossAttention"),
    "sinkhorn_ot_match": (".flow_ot", "sinkhorn_ot_match"),
    "StemRouteComboNet": (".combo", "StemRouteComboNet"),
    "FullGenomeDecoder": (".combo", "FullGenomeDecoder"),
    "PanCellUnitZTranslator": (".pancell", "PanCellUnitZTranslator"),
    "PairwiseMetricNet": (".pancell", "PairwiseMetricNet"),
    "abstention_aware_conservation_fuse": (".pancell", "abstention_aware_conservation_fuse"),
    "PanCellFoundationTranslator": (".foundation", "PanCellFoundationTranslator"),
    "CrossLineageGeneProgramTransformer": (".foundation", "CrossLineageGeneProgramTransformer"),
    "PluripotentDenoisingAutoencoder": (".foundation", "PluripotentDenoisingAutoencoder"),
    "PerGeneChannelMixerFiLM": (".foundation", "PerGeneChannelMixerFiLM"),
    "DualTempMetricNet": (".foundation", "DualTempMetricNet"),
    "compute_cross_atlas_self_consistency": (".foundation", "compute_cross_atlas_self_consistency"),
    "three_band_spectral_equalize": (".foundation", "three_band_spectral_equalize"),
    "NullspaceGeneTranslator": (".foundation", "NullspaceGeneTranslator"),
    "bayes_projected_directional_route": (".foundation", "bayes_projected_directional_route"),
    "pluripotent_svd_impute_unitz": (".foundation", "pluripotent_svd_impute_unitz"),
    "conservation_routed_foundation_fuse": (".foundation", "conservation_routed_foundation_fuse"),
    "DualSubspaceConservationRouter": (".dsr", "DualSubspaceConservationRouter"),
    "OrthogonalGradientDecoupledDSR": (".dsr", "OrthogonalGradientDecoupledDSR"),
    "BasalDecoupledTriBandRouter": (".dsr", "BasalDecoupledTriBandRouter"),
    "oof_orthogonal_nullspace_loss": (".dsr", "oof_orthogonal_nullspace_loss"),
    "orthogonal_gradient_decoupled_loss": (".dsr", "orthogonal_gradient_decoupled_loss"),
    "basal_decoupled_triband_loss": (".dsr", "basal_decoupled_triband_loss"),
}


def __getattr__(name: str):
    if name in _LAZY_TORCH_EXPORTS:
        import importlib
        mod_name, attr_name = _LAZY_TORCH_EXPORTS[name]
        mod = importlib.import_module(mod_name, __name__)
        return getattr(mod, attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "__version__",
    "StemRoute",
    "BaseProjectConfig",
    "PrepareDataConfig",
    "PretrainBasisConfig",
    "TrainRouterConfig",
    "PredictConfig",
    "FlowOTConfig",
    "QuickModeConfig",
    "create_demo_dataset",
    "prepare_h5ad_to_bundle",
    "run_prepare_data",
    "run_pretrain_basis",
    "run_train_router",
    "run_predict",
    "run_flow_ot",
    "run_quick_mode",
    "StemRouteE2E",
    "StemRouteE2EConfig",
    "compute_train_vcyc_basis",
    "StemRouteFlowOT",
    "StatePertCrossAttention",
    "sinkhorn_ot_match",
    "StemRouteComboNet",
    "FullGenomeDecoder",
    "PanCellUnitZTranslator",
    "PairwiseMetricNet",
    "abstention_aware_conservation_fuse",
    "PanCellFoundationTranslator",
    "CrossLineageGeneProgramTransformer",
    "PluripotentDenoisingAutoencoder",
    "PerGeneChannelMixerFiLM",
    "DualTempMetricNet",
    "compute_cross_atlas_self_consistency",
    "three_band_spectral_equalize",
    "NullspaceGeneTranslator",
    "bayes_projected_directional_route",
    "pluripotent_svd_impute_unitz",
    "conservation_routed_foundation_fuse",
    "DualSubspaceConservationRouter",
    "OrthogonalGradientDecoupledDSR",
    "BasalDecoupledTriBandRouter",
    "oof_orthogonal_nullspace_loss",
    "orthogonal_gradient_decoupled_loss",
    "basal_decoupled_triband_loss",
    "StemRoutePredictor",
    "StemRouteFlowSampler",
]
