"""Adapters bridging CrossR2G to `r2g-env` tools, `def-graph` R2G2.0 builders, and `signoff-loop`."""
from .workspace_paths import BoundPaths

__all__ = ["BoundPaths"]

try:
    from .online_stage_probe import (
        BackfillResult,
        OnlineCutoffBundle,
        backfill_post_route_labels,
        export_cutoff_feature_graphs,
    )
    from .signoff_harness import StagedFlowExecutionResult, execute_staged_orfs_and_backfill

    __all__.extend([
        "BackfillResult",
        "OnlineCutoffBundle",
        "StagedFlowExecutionResult",
        "backfill_post_route_labels",
        "execute_staged_orfs_and_backfill",
        "export_cutoff_feature_graphs",
    ])
except ImportError:
    pass
