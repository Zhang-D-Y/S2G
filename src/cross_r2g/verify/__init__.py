"""Formal and simulation verification gates for combinational and registered-parent RTL."""
from .combinational import (
    prove_combinational_equiv,
    run_yosys_script,
    synthesize_and_prove_mapped,
    verify_combinational_candidate,
)
from .sequential_parent import (
    emit_state_cut_verilog,
    extract_state_bits,
    lower_sequential_module,
    prove_registered_parent_equiv,
)

__all__ = [
    "run_yosys_script",
    "prove_combinational_equiv",
    "verify_combinational_candidate",
    "synthesize_and_prove_mapped",
    "lower_sequential_module",
    "extract_state_bits",
    "emit_state_cut_verilog",
    "prove_registered_parent_equiv",
]
