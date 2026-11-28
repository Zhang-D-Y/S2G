"""Cross-stage graph distillation models and funnel ranking contracts."""
from .distill_contract import FunnelCandidatePrediction, rank_distilled_funnel

__all__ = ["FunnelCandidatePrediction", "rank_distilled_funnel"]
