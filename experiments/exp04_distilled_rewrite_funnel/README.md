# Measured Top-1 rewrite-pool smoke

`run_mul8.py` compares a synthesis-only selector with the existing Student on a predefined `mul8` pool. The pool contains the golden RTL and three typed sum trees. The experiment requires an explicitly supplied local Student checkpoint. It is a single-design development experiment.

Both selectors share the frozen Nangate45 toolchain inputs, 10 ns virtual clock, 800 µm² area cap, four tool threads, DRT seed 17, and a one-candidate routing query. The common pool requires the independent exhaustive multiplication testbench, RTL and ORFS-netlist SAT proofs, valid synthesis STA, and WL deduplication. The synthesis selector orders by zero-wire-load setup slack. The Student sees only post-synthesis graphs and uses the existing area-and-slack funnel. The route-risk threshold is unrestricted for this diagnostic because the available development checkpoint lacks qualified risk calibration.

The script writes `contract.json` with file hashes and `selection.json` before launching any physical evaluation. It then independently measures the distinct routed pool with the staged checker harness. The larger pool belongs to the evaluator, which uses it to compute the oracle and measure regret. The per-selector query budget stays at one. Failed queries stay in the results. The harness verifies the final attestation against the frozen SDC and reference RTL. An unexpected mapped-netlist identity change invalidates the comparison for that candidate.

```bash
env -u PYTHONHOME /path/to/r2g-graph/bin/python \
  experiments/exp04_distilled_rewrite_funnel/run_mul8.py \
  --checkpoint runs/distill/r2_smoke_none/student.pt \
  --out runs/m4_mul8_top1_smoke
```

The development result isolates selection on an existing candidate pool. Testing whether physical evidence improves the next generated RTL requires a separate, paired generation experiment.

The follow-up evaluates frozen pools from held-out families at the same one-route budget. It compares synthesis STA, matched-input supervision and alternative distillation paths. The `pre_norm` archive provides a previously inspected development case. [Follow-up protocol](../../docs/RELATED_WORK_AND_EXPERIMENT_DESIGN.md)

## Archived `pre_norm` ranking reversal

`replay_pre_norm.py` uses the qualified four-candidate S2G registered-parent archive as a known ranking-reversal case. It checks the preserved RTL, proof, mapped-netlist, and PDK digests. The Student reads synthesis-only graphs. Its Top-1 choice and the synthesis choice are recorded before the evaluator loads routed outcomes.

```bash
path/to/r2g-graph/bin/python experiments/exp04_distilled_rewrite_funnel/replay_pre_norm.py \
  --archive /path/to/fpu_parent_jam_v1-r08 \
  --out runs/pre_norm_placement_replay_new \
  --checkpoint-dir runs/distill/r2_smoke_none \
  --mul8-run runs/m5_mul8_matched_v2
```

The fixed routed area cap is 2077.7875 µm² from the original parent contract. The uncalibrated Student's area screen is active and its risk cap is set to 1.0. The evaluator checks the original S2G circuit acceptance and extracted timing audit for all four candidates. The output includes both Top-1 regrets and a timing comparison between measured `3_place` STA, Teacher predictions, and routed STA.

`placement_ranking.json` records an exploratory selector using measured detailed-placement slack and the synthesis area screen. That selector requires placement for every candidate. Its comparison uses existing placements and routes, so the replay estimates selection quality only. `pre_norm` is a previously inspected case, and one routed pool supplies all four labels.

## Fresh Top-1 confirmation on two ALUs

`run_alu_top1.py` takes the frozen fixture directories for the 32-bit RISC-V and kleine ALUs as data inputs. It uses the original 6 ns timing contract, a 2000 µm² routed area cap, and a common pool of the original RTL and three typed variants per design. All arms share functionally and mapped-proved, deduplicated candidates. Each admitted selection receives one independent physical run. Model abstentions remain in the results. The two Student checkpoints share the development training split, model configuration and input transform. The placement control measures each synthesis-area-eligible candidate, and its stage costs appear in `selection.json`.

```bash
path/to/r2g-graph/bin/python experiments/exp04_distilled_rewrite_funnel/run_alu_top1.py \
  --out runs/m4_alu_top1_pair_new \
  --riscv-fixture /path/to/riscv32/workspace/frozen \
  --kleine-fixture /path/to/kleine32/workspace/frozen \
  --checkpoint-dir runs/distill
```

Use the per-family `qualification.json`, `selection.json`, and `report.json` to audit the decision and confirmation. Earlier research on the same ALU families makes this a development comparison. The experiment measures chosen candidates only and does not require a routed oracle.
