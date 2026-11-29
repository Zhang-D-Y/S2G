"""Cross-PDK four-stage heterograph dataset discovery, outcome parsing, lineage splitting, and collation."""
from .report_outcomes import (
    CheckState,
    SignoffOutcomeRecord,
    StrictSignoffVerdict,
    is_valid_sha256,
    parse_reports_directory,
)

__all__ = [
    "CheckState",
    "SignoffOutcomeRecord",
    "StrictSignoffVerdict",
    "is_valid_sha256",
    "parse_reports_directory",
]

try:
    from .collate import PairedStageBatch, collate_paired_stages
    from .stage_dataset import (
        ALL_PREDICTION_STAGES,
        CrossPDKTransferRegime,
        FourStageSampleRecord,
        PairedStageDataset,
        build_candidate_pool_key,
        discover_four_stage_samples,
        infer_design_family,
        split_by_design_family,
        split_leave_one_pdk_out,
    )

    __all__.extend([
        "ALL_PREDICTION_STAGES",
        "CrossPDKTransferRegime",
        "FourStageSampleRecord",
        "PairedStageBatch",
        "PairedStageDataset",
        "build_candidate_pool_key",
        "collate_paired_stages",
        "discover_four_stage_samples",
        "infer_design_family",
        "split_by_design_family",
        "split_leave_one_pdk_out",
    ])
except ImportError:
    pass
