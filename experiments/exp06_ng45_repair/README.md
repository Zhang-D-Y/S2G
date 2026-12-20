# Nangate45 strict repair smoke v3

This is a paired development experiment on E005, E004 and E002. The baseline is the
original large strict retry v1. Each case receives a new full flow at each GRT
CAP_MARGIN value (5 and 10 percent). These are six attempts on three sources.
No additional designs are automatically enrolled. Both trials start from
the same hash-checked generic RTL and SDC as the original. Only the GRT
command receives the margin. The executed repair_design call must confirm it.

## Evidence

The live directory is `runs/r2g_ng45_large_repair_smoke_v3`. The original
v1 and v2 snapshots and receipt locations are retained. The pilot pins
its own runtime with an explicit patch on top of the frozen base.
The foreground dispatcher of v2 was drained via a single main-PID interrupt
in its wait loop. Active jobs finish in their existing services.
During this period v2 progress.json can be stale. Use slots.json and
the pilot's progress.json, which count outstanding inherited receipts.
After the v2 executor releases its lock the shared service resumes
the original v2 queue with two slots reserved until the pilot finishes.
The pilot's predecessor_active field only tracks the initial draining
jobs. After the restart read the v2 progress file for the new active set.
The cap of eight counts outer design flows. Each design may use multiple
EDA threads and eligible DRC and LVS jobs run concurrently.

The live progress file includes one selected sample per strictly verified
case. If both margins pass, the lower margin takes precedence. The selected
set is provisional until all six receipts exist. Individual branch stores
are m5 and m10. Verified outputs are in verified/samples, incomplete
signoff is kept separate, and scratch is compacted after each attempt.
The existing strict closure gate, graph validation and proof evidence
binding still apply. No data is promoted into the original cohorts.

Refresh the comparison from the project root with the following command.

```bash
S=runs/r2g_ng45_large_repair_smoke_v3
python3 experiments/exp06_ng45_repair/table.py "$S" > "$S/summary.csv"
```

Use the final extracted area and worst slacks, both DRV counters, proof
state, phase costs, DRC, LVS and strict closure together. Empty cells
mean unknown. The EQY probe uses one invocation, timing the transition
to the partition make job from stdout (polling at 200 ms). A setup
timeout has no solve time. The prior unsupported-cell diagnostics select
a normalized EQY strategy with memory lowering, clock-event modeling
on both sides, and lightweight gate preparation. All cases have memory.
The asynchronous case uses the same explicit edge model without a
single-clock assumption. Controls check reset, clock, data and RAM
address mutations. The strategy requires a positive EQY verdict and
nonempty partition coverage.

The final DRV screen requires matching final PPA and 6_finish report
counts, completed extraction and a matching SPEF hash. Positive counts
or incomplete evidence keep both expensive checks unmeasured, blocking
strict acceptance. EQY still runs for diagnosis. DRC and LVS use unchanged
rules on the same GDS. A separate KLayout microbenchmark in checker/
tested merging conductors before global extraction. Marker sets matched
on both controls, but times increased, so this option is excluded.

The handoff script is specific to the original scheduler PID and plan.
Do not interrupt a second dispatcher or manually run duplicate queues.
