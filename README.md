# CrossR2G: Cross-PDK Stage-Graph Triage & Distilled RTL-to-GDS Closure

`CrossR2G` provides a modular research workflow for Cross-PDK physical risk triage, stage-3 (`3_place`) early stopping, and layout-to-synthesis graph-distilled RTL rewriting toward strict RTL-to-GDS signoff closure.

Only source modules, configuration templates, benchmark fixtures, platform rules, and unit tests are versioned in Git. Local design plans (`docs/`), graph datasets (`data/`), local path bindings (`configs/paths.local.json`), checkpoints, and run artifacts (`runs/`) remain local and excluded from Git.

## Repository Layout

```text
CrossR2G/
├── configs/
│   ├── paths.example.json          # External toolchain & agent-r2g path template (copy to paths.local.json)
│   ├── pdk_tiers.json              # Multi-PDK signoff tiers & reference cell anchors (gf180/sky130hd/sky130hs/nangate45/asap7)
│   └── alu_actions.json            # 4-dimensional typed ALU structural rewrite vocabulary
├── assets/
│   ├── benchmarks/                 # Golden RTL, spec, TB, and SDC fixtures (adder8, mul8, riscv_alu32, kleine_alu32)
│   ├── platforms/nangate45/        # Validated Nangate45 PWELL LVS deck and provenance notices
│   └── tcl/instrument.tcl          # Non-invasive OpenROAD repair-edit instrumentation hook
├── src/cross_r2g/
│   ├── core/                       # Deterministic JSON I/O, process-group runner, spec/RTL contracts, LLM & budget ledger
│   ├── verify/                     # Combinational (TB + Yosys miter SAT) and state-cut sequential parent equivalence gates
│   ├── frontend/                   # Liberty parser, WL netlist deduplication, strict STA parser, path-to-RTL provenance
│   ├── rewrites/                   # Deterministic structural RTL rewrite operators (arithmetic trees, ALU, mux-shifter, shift-jam)
│   ├── pdk/                        # Cross-PDK physical anchor extractor and dimensionless feature scaling + z_PDK conditioning
│   ├── triage/                     # Stage-3 (`3_place`) counterfactual dual-graph early stopping and L1/L2/L3 escalation policy
│   ├── models/                     # Teacher (`cts`) -> Student (`floorplan`) distillation and area-inflation funnel contracts
│   ├── adapters/                   # Workspace binding resolver for user-space r2g-env toolchain and agent-r2g skills
│   └── orchestrator/               # End-to-end flow-cost and strict-signoff accounting ledger
├── scripts/
│   └── doctor.py                   # Environment, asset, and toolchain health check
├── experiments/                    # Self-contained experiment runners and configs
└── tests/                          # Unit and live-toolchain integration test suite
```

## Quick Start

1. Copy `configs/paths.example.json` to `configs/paths.local.json` and point it to your user-space `r2g-env` toolchain and `agent-r2g` checkout.
2. Run environment check and unit tests:

```bash
PYTHONPATH=src python3 scripts/doctor.py
PYTHONPATH=src python3 -m unittest discover -s tests -v
```
