# CrossR2G memory-aware continuation on /data1

The user service `crossr2g-ng45-mem4-v1.service` coordinates the Nangate45 V3
pilot and the original 96-case strict retry cohort. Its live report is
`runs/ng45_mem4_v1/progress.json`. The V3 progress file is also refreshed.
The original V2 dispatcher is draining its executor and its own progress
file stays stale until the new coordinator obtains its lock. The first
17 unique source receipts include the 13 previously linked into V2.

## Admission policy

- Count all designs across both queues, including older workers finishing
  under the V2 lock. Allow four in total and at most two V3 branches.
  Dispatch V3 first, starting with E005 at 5% GRT margin.
- Poll the account cgroup every 10 seconds. Allow 60 seconds at startup and
  at least 180 seconds between new launches. An increase in high or OOM kill
  events delays new admissions by 300 seconds. A 10-second pressure average
  of at least 1% some or 0.2% full delays admission by 120 seconds.
- Use the lower of the detected and configured high (75 GiB) and max (80 GiB).
  Subtract only clean inactive file cache from current usage to estimate
  the working set, bounded below by anonymous memory. Reserve 18 GiB for a
  new design, plus unused growth room up to 14 GiB of anonymous memory for
  each running design. Treat the inherited workers as one pooled service.
  Projected demand must fit below both high minus 6 GiB and max minus 10 GiB.
  While designs are active, also pause near high (within 2 GiB). Keep the
  existing 100 GiB disk admission floor.
- These are scheduling estimates. A design can grow after launch. A pressure
  event pauses admissions and leaves current attempts intact. The
  coordinator and new workers use separate user services. They still
  share the same account limits. No system memory setting was changed.

## Recovery and retention

The coordinator checks both frozen input manifests and the dataset identities.
Each worker loads its own builder and the original condition hashes. An
attempt with a terminal receipt is never rerun. Recover a sample moved into
place without a receipt before considering another run. After a worker
exit with no receipt, allow one further launch after a 10-minute cooldown.
Repeated lost attempts are shown under blocked_attempts for review.
The original interrupted E005 run was recorded under
`runs/ng45_mem4_v1/interruptions/`. It has no completed DRT outcome.
Its partial work was removed and the new attempt starts at the frontend
with a new run ID.

The frozen builders delete their own scratch after writing receipts.
Preserve compact stage graphs and their attestation inputs, including
the GDS, DEF, SPEF, compressed GRT evidence, mapped netlist and reports
needed for validation. Non-strict graphs remain separate. An accepted
case requires the original full strict gate. Count V3 cases once even
when both margins pass. No new V3 designs are enrolled.

## Read-only checks

From the repository root:

```bash
systemctl --user status crossr2g-ng45-mem4-v1.service --no-pager
cat runs/ng45_mem4_v1/progress.json
python3 experiments/exp06_ng45_repair/table.py runs/r2g_ng45_large_repair_smoke_v3
python3 -B -m unittest discover -s experiments/exp07_memory_queue -p test_scheduler.py
```

The coordinator verifies its own code and the worker file against state.json
at restart and before dispatch. The previous eight-worker entry points
are incompatible with this admission policy. Do not start a second dispatcher.
