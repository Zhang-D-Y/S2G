# Matched end-to-end closure benchmark

This is the execution and reporting specification for the four arms in [Implementation Plan §6](../../docs/IMPLEMENTATION_PLAN.md#六-顶会级实验评测协议与消融矩阵evaluation--ablation-protocol). The first live dependency is the [M4 Top-1 experiment](../exp04_distilled_rewrite_funnel/README.md).

## Arms

| ID | Policy | Evidence available at a decision |
| --- | --- | --- |
| `reactive_backend` | Run the native `signoff-loop` recipe policy with frozen RTL and full-flow retries | Reports from completed or interrupted own full-flow attempts |
| `synth_guided` | Choose a verified rewrite by constrained zero-wire-load synthesis slack under an area cap | Own candidate RTL, proofs, mapped netlists and synthesis metrics |
| `direct_pnr_to_rtl` | After an observed backend failure, propose a verified RTL rewrite and launch a full flow | Own completed backend reports and candidate validation evidence |
| `crossr2g` | Record the Stage-3 Student and Teacher triage in observation mode, with the registered rewrite selector | Own current-cutoff evidence and previously revealed own outcomes |

### Relationship to published work

| Benchmark arm | Related work and scope |
| --- | --- |
| `reactive_backend` | [ORFS-agent](https://arxiv.org/abs/2506.08332) uses an LLM to tune ORFS parameters. This arm runs the R2G `signoff-loop` rule policy, with a frozen RTL and SDC. |
| `synth_guided` | [RTLRewriter](https://arxiv.org/html/2409.11414v1) uses synthesis and equivalence in an LLM-aided search. [SymRTLO](https://proceedings.nips.cc/paper_files/paper/2025/hash/479922a6341a8035f75bcc11598ae1a9-Abstract-Conference.html) adds symbolic reasoning and an RTL verification pipeline. This arm uses a fixed typed operator pool and Yosys area plus zero-wire-load STA for selection. |
| `direct_pnr_to_rtl` | [TicTacBench](https://arxiv.org/html/2609.23363v1#S3.SS2) releases initial post-PnR reports and gives the agent bounded pre-PnR STA during exploration, then evaluates the submission with a fresh physical implementation. This arm uses the observed post-PnR failure to trigger a local rewrite and reruns the full flow on the chosen candidate. |

These citations establish the methodological relationships. Comparative claims against a published system require running its implementation on a shared contract.

The follow-up action comparison adds an OpenROAD local gate-level restructuring arm, L2.5, from the shared placement checkpoint. The four system rows above cover the existing benchmark. A system-level comparison that evaluates the added value of RTL rewriting also includes a fixed-RTL policy with access to L2.5. [Follow-up protocol](../../docs/RELATED_WORK_AND_EXPERIMENT_DESIGN.md)

The three RTL-changing arms share the frozen operator library and validation gates. Where a model is used, freeze its checkpoint or provider parameters, generation budget and accessible evidence for every arm. Use the same starting RTL, SDC, PDK corner, tool/deck versions, threads, seeds, area cap, route-attempt and time budgets per case. Freeze a common workload before observing predictions. Initial qualification failures remain in a separate preflight table. Include verified initial closure failures as well as a nominal clean cohort. Group variants from the same RTL source in the same family split.

Record a DRT attempt when the supervised flow enters detailed routing, including attempts that time out. Count each physical launch or resume in the shared launch budget, including those terminated before DRT. Record all elapsed wall time from the start of the arm, including candidate validation, graph construction, inference, failed launches and final verification. Every winner needs a fresh bound signoff attestation. A model score or a routed reference used to compute an evaluator oracle cannot confer signoff on an arm.

## Reporting

- **Closure rate:** attested, area-cap-compliant closures divided by all registered cases. Report strict-signoff platforms and route-transfer platforms separately.
- **Detailed routes per closure:** all DRT entries divided by attested closures. Report the raw counts and leave the ratio missing when there are no closures.
- **End-to-end time:** report total wall time over all cases, and the paired geometric mean of baseline / CrossR2G arm wall time over jointly closed cases with the paired count. Include pre-DRT failures and stops in the cost ledger.
- **Final quality:** report routed area and signed routed setup slack at the frozen SDC for jointly closed pairs. Report verified Fmax only for a separately declared period-search experiment.

Keep `signoff-loop` as the implemented prior engineering baseline. Historical S2G runs can locate useful cases and serve as engineering references. Quantitative gain claims against them require rerunning their policies under this benchmark's frozen budget and toolchain. External methods need reproducible implementations and the same candidate information and cost budget for a direct comparison.

`benchmark.py` aggregates complete four-arm, strict-qualified benchmark receipts and checks matched contracts and budget caps. The development runner below produces real receipts for the observation-mode variant. Active triage, local backend resume and multi-family qualification are separate milestones.

## Development timing challenge

`run_baseline_smoke.py` runs the three reference arms on `mul8` with a 5.4 ns virtual clock, an initial 32% core utilization target and an 800 µm² area cap. The period was selected from the earlier development measurements to exercise timing repair. B1 uses native timing recipes eligible under the fixed SDC, B2 uses the existing verified pool, and B3 uses a deterministic local action for a reported failing product endpoint. Each arm has at most two full-flow launches, and each attempt is checked with the shared staged signoff harness. The smoke charges that harness's graph and backfill work to all arms. Wall times describe this smoke and its parallel schedule. The results qualify the baseline entry points and can guide the choice of further controls.

Pass both model options to run the four-arm observation pilot. Launches and DRT entries are limited to two per arm. The aggregator checks the 1200-second arm budget after execution, and the harness supervises individual ORFS stages. The fixed variants are rendered during workload setup.

```bash
path/to/r2g-graph/bin/python experiments/exp05_end2end_signoff_closure/run_baseline_smoke.py \
  --out runs/m5_mul8_matched_new \
  --checkpoint-dir runs/distill/r2_smoke_none \
  --calibration-report runs/stage3_sampling_v1_scan/calibration_replay_report.json
```

CrossR2G evaluates the Student and Teacher on cutoff graphs before CTS. It records the suggested action and preserves the actual input graphs for replay. The calibration selected `continue_all`, so this run completes the parent flow. If strict closure fails on a localized product timing path, the arm verifies the shared typed sum-tree pool, compares mapped fingerprints with the parent and gives the Student one candidate selection. The risk cap is inactive for the development checkpoint. The predicted routed area cap is active, and the selected netlist must receive its own strict signoff attestation. This pilot isolates the practical effect of adding the observation and funnel to the local baselines on one case.

The output includes `plan.json`, `contract.json`, per-arm decisions and attempts, `receipts.json` and `comparison.json`. Per-attempt reports contain verified measurements and a digest for each strict signoff attestation.

The cutoff observer also records `placement_sta` from the same run's ORFS detailed-placement metrics before CTS. It reports setup slack and TNS in ns, setup violation count, and the report digest. `timing_comparison` shows the measured timing signal beside the Teacher's predicted signal. Missing, non-finite, or internally inconsistent metrics are recorded as unavailable. These timing observations leave the applied action in observation mode. The [archived pre_norm replay](../exp04_distilled_rewrite_funnel/README.md#archived-pre_norm-ranking-reversal) adds a paired synthesis-to-placement timing contrast and evaluates the selection against extracted timing.
