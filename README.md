# CrossR2G: Cross-PDK Stage-Graph Triage & Distilled RTL-to-GDS Closure

`CrossR2G` provides a modular research workflow for Cross-PDK physical risk triage, stage-3 (`3_place`) early stopping, and layout-to-synthesis graph-distilled RTL rewriting toward strict RTL-to-GDS signoff closure.

Only source modules, configuration templates, benchmark fixtures, platform rules, and unit tests are versioned in Git. Local design plans (`docs/`), graph datasets (`data/`), local path bindings (`configs/paths.local.json`), checkpoints, and run artifacts (`runs/`) remain local and excluded from Git.

## Repository Layout

```text
CrossR2G/
├── S2G/                            # Specification workflow, typed rewrite pilot, fixtures and their own tests
├── configs/
│   ├── paths.example.json          # External toolchain & agent-r2g path template (copy to paths.local.json)
│   ├── pdk_tiers.json              # Multi-PDK signoff tiers & reference cell anchors (gf180/sky130hd/sky130hs/nangate45/asap7)
│   ├── pdk_anchors.json            # Closed-loop 5-PDK NLDM FO4 + TechLEF 15-track GCell + wire-RC physical anchors
│   ├── triage_distill_default.json # Default Teacher/Student distillation, intra-pool ranking, and stage-3 triage hyperparameters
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
│   ├── data/                       # Fail-closed report parser, paired 4-stage PyG dataset, disjoint LOPO splits, and collation
│   ├── pdk/                        # Run-bound corner/collateral PDK anchor extractor, tensor de-dimensionalization, and cutoff guards
│   ├── triage/                     # Stage-3 (`3_place`) stage-transition belief shift policy and paired 3-arm empirical evaluator
│   ├── models/                     # Residual-FiLM HeteroGNN Teacher (`cts`) -> Student (`floorplan`), intra-pool ranking, and funnel
│   ├── adapters/                   # Toolchain binding, online `3_place` probe, run-bound backfill, and staged signoff harness
│   └── orchestrator/               # Artifact-bound `SignoffAttestation`, `EquivalenceProofReceipt`, and flow-cost ledger
├── scripts/
│   ├── doctor.py                   # Environment, asset, and toolchain health check
│   ├── extract_all_pdk_anchors.py  # Closed-loop 5-PDK physical anchor extractor (no heuristic fallback)
│   ├── audit_dataset.py            # Fail-closed four-stage dataset & signoff-gate auditor
│   └── train_distill.py            # Disjoint Cross-PDK Teacher/Student training & intra-pool candidate evaluation CLI
├── experiments/                    # Self-contained experiment runners and configs
└── tests/                          # Unit, adversarial P0/P1 regression, and live ORFS/Nangate45 e2e tests
```

## Quick Start

1. Copy `configs/paths.example.json` to `configs/paths.local.json` and point it to your user-space `r2g-env` toolchain and `agent-r2g` checkout.
2. Run environment check and unit/integration tests:

```bash
PYTHONPATH=src python3 scripts/doctor.py
PYTHONPATH=src /path/to/r2g-env/pyenvs/r2g-graph/bin/python -m unittest discover -s tests -v
```

## S2G workflow

The [S2G component](S2G/README.md) includes the spec-to-GDS CLI and the earlier RTL rewrite pilot. Its package and frozen experiment formats stay separate from `cross_r2g`. Run these commands from the CrossR2G root. The launcher keeps paths relative to your working directory.

```bash
python3 scripts/run_s2g.py spec-check S2G/spec2gds/examples/adder8/spec.json
python3 scripts/run_s2g.py doctor --context S2G/spec2gds/configs/local-nangate45.json
(cd S2G/spec2gds && python3 -m unittest discover -s tests)
```

After relocating a checkout, update the explicit tool and project paths in `S2G/spec2gds/configs/local-nangate45.json` before initializing new runs. Preserve the original paths and digests in historical receipts.
