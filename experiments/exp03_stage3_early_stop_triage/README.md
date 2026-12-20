# Five-PDK Stage-3 sampling pilot

This pilot measures whether evidence available at `3_place` can identify trajectories that will fail detailed routing. It also measures which failures actually occur under a fixed budget. All sampling profiles continue through the remaining stages where possible so the offline evaluator has observed outcomes for both proposed stops and proposed continuations.

The v1 cohort measures continuation outcomes. The follow-up protocol adds measured placement STA as a control, paired repair branches from a common state, and randomized continuation audits for any deployed stopping policy. [Follow-up protocol](../../docs/RELATED_WORK_AND_EXPERIMENT_DESIGN.md)

## Cohort and scan

The six sampling families are `matrix_multiplication`, `zipcpu_qspi_flash`, `serv_cpu`, `verilog_axis`, `nandland_spi_master`, and `wb2axip`. Their design tops, clock ports, source hashes, split, and per-platform settings are in [matrix.v1.json](matrix.v1.json). All profiles of a family stay in the same split across platforms. This is a six-family development pilot using locally available RTL, including two families held out from fitting and threshold selection. The existing Nangate45 measurements for these designs have already been inspected, so this is not a confirmation on previously unseen designs.

| Work | Cases | Purpose |
| --- | ---: | --- |
| `sdffe` infrastructure control | 5 | Qualify the toolchain and stage evidence, one per PDK |
| Place-only clock reference | 30 | One timing reference per design and PDK |
| Baseline routed cohort | 30 | Nominal outcomes and cost |
| Stress cohort | 120 | Measure sensitivity under constrained timing and floorplans |

| Profile | Core utilization target | Clock period relative to the design-PDK anchor |
| --- | ---: | ---: |
| `baseline` | 35% | 1.00× |
| `clock_tight` | 35% | 0.85× |
| `floorplan_medium` | 50% | 1.00× |
| `floorplan_tight` | 65% | 1.00× |
| `joint_tight` | 65% | 0.85× |

The utilization setting changes floorplan size. The standard PDN must fit even for tiny designs, so the matrix specifies a per-platform minimum core side and changes to explicit core coordinates when the estimated square core would be smaller. The minimum preserves the platform's PDN recipe. ORFS derives the placer target from its density lower bound and `PLACE_DENSITY_LB_ADDON=0.15`. Log the resulting placement density, realized core dimensions and utilization, and the actual metrics for each profile. If two profiles resolve to the same core, mapped netlist and SDC, count them as one effective configuration when reporting coverage and keep both execution costs. Clock-tight profiles also change the synthesis timing target and can produce different netlists. Save the mapped netlist hash when interpreting profile differences. Keep the baseline and stress cohorts separate when reporting failure rates, and preserve pairs with failed stages in the coverage and cost counts.

Each design-PDK reference uses the matrix's fixed initial clock and a 35% core utilization target. On successful `3_place`, obtain **signed worst setup slack** in explicitly verified units and check nonzero dynamic endpoint count, zero unconstrained endpoints, and a single constrained clock domain. Convert to ps before making the receipt. Use `min(reference_period, ceil(1.2 × (reference_period − worst_setup_slack)))` as the anchor in ps. It is valid only for `0 ≤ worst_setup_slack < reference_period`. Nominal and stressed periods are rounded up to whole ps. I/O delays and uncertainties remain fixed at the reference-based values within each design-PDK pair while the target period changes. These are benchmark constraints. A failed reference blocks its five sampling profiles. Record the reason and version the matrix before changing the reference rule or replacing a design.

Use a maximum of four concurrent runs and four threads per run, with detailed-router seed 17. Record both the requested and the resolved PVT and time units. ASAP7 uses `CORNER=TC` and ps SDC units. The selected RVT TT Liberty headers declare 25°C, while the ORFS platform Makefile exports `TC_TEMPERATURE=0C`. Keep both facts in the receipt and bind the label to the actual libraries used by the run. For other platforms the selected libraries use ns SDC units. ABC always receives ps. Record config, resolved Liberty/LEF, RC files and rule decks, graph and report hashes, and tool versions in each run. DRT outcome coverage can span all five qualified platforms. Report strict signoff coverage only where the corresponding DRC/LVS, extraction, timing, and proof gates are qualified. ASAP7 is in the route-transfer cohort for this pilot.

## Prepare and qualify

From the repository root, prepare the reference and infrastructure configs along with the planned sampling rows.

```bash
python3 experiments/exp03_stage3_early_stop_triage/prepare_matrix.py \
  --out runs/stage3_sampling_v1
```

The output directory must be new. `plan.json` records case IDs, inputs, hashes, and config readiness. The preparer checks RTL bytes and writes the 30 reference and 5 control configs. It does not run EDA tools. After clock references have been measured, run it with `--references <receipt.json>` and a new `--out` to materialize the corresponding five scan configs per pair. Record `matrix_sha256` and `floorplan_hook_sha256` from `plan.json`, and supply a `references` object keyed by the place reference's `case_id`. Each entry contains `stage` (`3_place`), `run_id`, `rtl_sha256`, `sdc_sha256`, `clock_count`, `endpoints_total`, `unconstrained_endpoints`, `worst_setup_slack_ps`, `place_odb_sha256`, `pdk_binding_sha256`, and `sta_report_sha256`. The preparer checks receipt fields and identities. The operator must verify the hashes against archived artifacts, the run identity, active PVT and single-clock coverage before making the receipt.

Before any sampled routing, qualify each platform with its control and snapshot the two input graphs before CTS. The batch runner must record CTS, GRT and DRT separately. In the pinned ORFS, `make route` runs `5_1_grt` before `5_2_route`; use separate targets and persist evidence that `detailed_route` was called. Enforce 600 s for GRT, 1,200 s for DRT and 600 s for finish. The DRT deadline starts with the detailed-routing step after verified GRT completion. Preserve stdout, stderr, stage logs, exit status and termination reason. Initialization, infrastructure failures and forced timeout controls remain visible as execution records and are excluded from binary supervision. Run the baseline cohort first, then the fixed stress profiles. Export the release inventory before computing class balance or fitting.

## Outcome and early-stop calibration

| Observed event | Binary route-failure target |
| --- | --- |
| Completed DRT with explicit final route DRC count of zero | 0 |
| Completed DRT with explicit nonzero final route DRC count | 1 |
| Actual DRT entered and exceeded the fixed 1,200 s budget | 1 |
| Pre-DRT failure, unknown completion, environment failure, artificial timeout or missing evidence | Masked |

A successfully routed design can fail the timing, DRC, LVS or other strict signoff gates. Account for those outcomes separately. Keep timing and final area null unless their measurement evidence exists. The staged harness runs GRT and DRT separately. A timeout label requires a nonempty GRT ODB, matching run IDs in the DRT entry stamp and log, and a matching supervisor record that shows the configured DRT budget was exhausted. The 50 ms regression exercises interrupted-flow backfill and stays outside binary supervision.

Start in observation mode. Fit on development families only. Require verified clean and failed outcomes from at least three distinct families each in the development-and-calibration cohort before using the threshold grid for exploratory calibration, with both classes present in the calibration split. Replay a proposed stop when the placement risk exceeds the grid threshold. Among thresholds with zero route-clean stops in calibration, choose the one with the highest positive net time saved, breaking ties toward the higher threshold. Use continue-all if there is no such threshold. Compare against continue-all and a synthesis-only risk score under the same rule. In leave-one-PDK-out evaluation, that PDK's measurements also stay out of fitting and calibration. Reveal holdout labels once after selection. Report reachable-label coverage, false stops among actually route-clean runs, missed clean families, true failures intercepted, and net stage time saved after graph extraction and inference cost. Report the nominal and stress profiles separately. Keep strict-pass false stops separate where strict signoff is available. Automatic RTL escalation and the causal split between layout and topology are out of scope for this binary replay. Measuring that split requires real actions paired at fixed RTL and SDC or at matched equivalence and SDC when changing RTL.

Deployment requires a one-sided 95% upper bound of at most 5% for the family-level clean miss rate, counted as a family with any measured clean trajectory stopped. Even with zero misses, the exact-binomial bound requires 59 independent clean families in the audit cohort. This pilot can identify label yield and possible operating points. It cannot qualify active early stopping. All platform groups remain in observation mode until an adequately sized independent audit passes.

## Two-platform v2 draft probe

[The draft matrix](matrix.v2_ng45_sky130hd_probe.draft.json) specifies 10 external RTL designs from 9 conservative lineages. The two VTR designs share a split. Each design and platform uses one clock anchor for all three scans. The 40%, 68%, and 80% requested core utilization settings are paired with placement density add-ons of 0.15, 0.20, and 0.28. The scan measures the combined physical stress response. Its purpose is to estimate the yield of verified DRT failures.

Pass the draft matrix to `prepare_matrix.py --matrix` and to the runner. Preparation checks source digests and creates 20 reference jobs and two `sdffe` control jobs. Use `run_stage3_pilot.py --phase place_references` to obtain the anchor receipts. The same matrix, floorplan hook and receipts are required when rendering the 60 routed configs in a new output directory. `--phase controls` qualifies that scan directory. The baseline and stress cohorts run in that order. `--phase yield_summary` reports failures by stage, platform and profile, with unclassified execution errors separate from observed pre-DRT failures. Keep draft preflight outputs outside the v1 and formal v2 datasets.

The [revised draft](matrix.v2_ng45_sky130hd_probe.r1.draft.json) retains the five designs qualified on both platforms and replaces the four incompatible synthesis cases with SHA-256, DES, SD-SPI and CORDIC designs. The AXI crossbar uses the per-design floor `ceil(pin_count / 4)`, or 487 µm for its 1,946 pins. On Sky130HD the recorded pin-placement diagnostic required 2,646.56 µm of die perimeter, so the draft uses a 720 µm core-side floor. The realized floorplan can limit the range of achievable utilization on that case.

The [second revision](matrix.v2_ng45_sky130hd_probe.r2.draft.json) requests 50%, 58%, and 65% core utilization. All three profiles use the same clock multiplier and placement density add-on of 0.15. In r1, Sky130HD reached DRT in six of ten runs at 68% and one of ten at 80%. Eight runs failed in GRT and another failed in placement at 80%. The r1 profiles varied both utilization and placement density. Record realized utilization and the fraction reaching DRT to evaluate the narrower band. Prepare a fresh reference plan and pass the r2 matrix as the third argument to `run_revised_draft.sh`.

`recover_postfinish_drc_timeouts.py --plan-dir <r1-materialized> --out <new-dir>` restores Stage 3 graph evidence from the Nangate45 R1 KLayout DRC timeouts. It verifies each frozen input and the original finish and DRT evidence, runs endpoint checks and graph backfill from the saved route, and writes separate recovery receipts. The recovered samples retain the recorded DRC timeout and cannot qualify for strict signoff. Their backend links resolve to the original run artifacts.

`run_revised_draft.sh <prepared-reference-directory> <graph-python>` runs the revised reference cohort. Once all references qualify, it materializes the 60 sampling configurations, checks the two platform controls and runs the baseline and stress cohorts. Its outputs describe draft stage-failure yield. Threshold calibration requires separate evidence.

## Matched timing-repair cost pilot

`run_timing_cost_pair.py` measures early intervention for timing on the matched Nangate45 `mul8` challenge at 5.4 ns and a nominal control at 10 ns. The finish-first arm uses the completed routed setup report. The placement arm requires a negative signed setup slack in both the same run's zero-wire-load synthesis STA and the detailed-placement STA, together with a localized product endpoint in the placement report. They share the verified balanced sum-tree action, a two-launch cap, and the final strict signoff gate with an 800 µm² area cap. The third arm also evaluates the graph models in observation mode and applies the same measured timing rule.

```bash
path/to/r2g-graph/bin/python experiments/exp03_stage3_early_stop_triage/run_timing_cost_pair.py \
  --out runs/m3_timing_cost_pair_new \
  --checkpoint-dir runs/distill/r2_smoke_none \
  --calibration-report runs/stage3_sampling_v1_scan/calibration_replay_report.json
```

These cases exercise timing repair at a frozen clock and permit a direct check of the physical launch count, detailed route count, end-to-end time, and signed-off PPA. Every arm uses the shared dataset-capable staged harness. A completed attempt therefore includes graph export and label backfill overhead. The pilot has a single design family and its intervention changes RTL, which requires a fresh implementation. It does not qualify a DRT failure classifier or local backend resume.
