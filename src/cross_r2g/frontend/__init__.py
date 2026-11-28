"""Frontend netlist analysis, WL deduplication, STA probing, and path-to-RTL provenance."""
from .netlist_graph import CoarseNetlist, MappedNetlist, infer_area_unit, parse_liberty_cells
from .provenance import match_regions_for_refs, trace_routed_paths, validate_bound_regions
from .synthesis_probe import build_mapped_sta_tcl, parse_mapped_sta_output, parse_yosys_stat_area

__all__ = [
    "parse_liberty_cells",
    "infer_area_unit",
    "MappedNetlist",
    "CoarseNetlist",
    "match_regions_for_refs",
    "validate_bound_regions",
    "trace_routed_paths",
    "build_mapped_sta_tcl",
    "parse_mapped_sta_output",
    "parse_yosys_stat_area",
]
