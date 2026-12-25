"""Controlled, deterministic structural RTL rewrite operators migrated and unified from S2G."""
from .alu_datapath import (
    alu_config_id,
    apply_alu_action,
    enumerate_alu_space,
    load_alu_vocabulary,
    render_alu_verilog,
    validate_alu_ir,
)
from .arithmetic_trees import apply_arithmetic_rewrite, check_arithmetic_block_guard, initial_arithmetic_state
from .mux_arithmetic import (
    ArithmeticRegion, match_arithmetic_regions, render_arithmetic_cone, replace_arithmetic_region,
)
from .mux_shifter import (
    SELECTION_SHIFT_CONFIGS,
    render_selection_shift,
    render_selection_shift_reference,
    selection_shift_oracle,
)
from .mux_shifter_region import (
    MatchedMuxShiftRegion,
    elaborate_to_rtlil_json,
    match_mux_shifter_regions,
    render_mux_shift_cone_verilog,
    render_reference_cone_verilog,
    rewrite_parent_rtlil_inplace,
)
from .shift_sticky_fusion import SHIFT_JAM_CHOICES, render_pre_norm_shift_jam

__all__ = [
    "ArithmeticRegion", "match_arithmetic_regions", "render_arithmetic_cone", "replace_arithmetic_region",
    "initial_arithmetic_state",
    "apply_arithmetic_rewrite",
    "check_arithmetic_block_guard",
    "load_alu_vocabulary",
    "validate_alu_ir",
    "enumerate_alu_space",
    "alu_config_id",
    "apply_alu_action",
    "render_alu_verilog",
    "SELECTION_SHIFT_CONFIGS",
    "selection_shift_oracle",
    "render_selection_shift",
    "render_selection_shift_reference",
    "MatchedMuxShiftRegion",
    "elaborate_to_rtlil_json",
    "match_mux_shifter_regions",
    "render_mux_shift_cone_verilog",
    "render_reference_cone_verilog",
    "rewrite_parent_rtlil_inplace",
    "SHIFT_JAM_CHOICES",
    "render_pre_norm_shift_jam",
]
