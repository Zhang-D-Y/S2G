"""Cross-stage layout-to-synthesis HeteroGNN distillation models and candidate funnel contracts."""
from .distill_contract import (
    AllInfeasiblePolicy,
    CandidateGroundTruth,
    FunnelCandidatePrediction,
    FunnelSelectionResult,
    evaluate_candidate_pool_regret,
    rank_distilled_funnel,
    select_distilled_funnel,
)

__all__ = [
    "AllInfeasiblePolicy",
    "CandidateGroundTruth",
    "FunnelCandidatePrediction",
    "FunnelSelectionResult",
    "evaluate_candidate_pool_regret",
    "rank_distilled_funnel",
    "select_distilled_funnel",
]

try:
    from .distillation_loss import (
        compute_distillation_loss,
        compute_supervised_loss,
        pairwise_margin_ranking_loss,
    )
    from .film import ResidualFiLMLayer
    from .hetero_backbone import CrossPDKHeteroBackbone, MeanMaxEdgeMPConv, StageImageSpatialFusion
    from .teacher_student import (
        StageHeteroModel,
        StageModelOutputs,
        build_teacher_student_pair,
        predict_funnel_candidates,
    )

    __all__.extend([
        "CrossPDKHeteroBackbone",
        "MeanMaxEdgeMPConv",
        "ResidualFiLMLayer",
        "StageHeteroModel",
        "StageImageSpatialFusion",
        "StageModelOutputs",
        "build_teacher_student_pair",
        "compute_distillation_loss",
        "compute_supervised_loss",
        "pairwise_margin_ranking_loss",
        "predict_funnel_candidates",
    ])
except ImportError:
    pass
