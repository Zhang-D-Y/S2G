# Nangate45 checker replay

This batch rechecks retained data from the three 10% V3 trials. It leaves all
existing datasets, gates, proof logs and receipts unchanged. The regular 96-case
queue continues under its original manifest. The supervisor runs as
`crossr2g-ng45-mem4-v2.service`. It extends the original dispatcher under the
same locks and adopts existing workers. Never run both dispatchers together.
One isolated service, `crossr2g-checker-v4.service`, consumes one of the four
slots and has a 14 GiB hard cap. Normal flow launches still reserve 18 GiB.
A checker plan is claimed once. An interrupted checker or failed control
requires review before a new plan. Check the worker log and service state
if the progress entry stops changing. The queue heartbeat updates every ten
seconds. The checker progress file changes only on transitions.

## Evidence and limits

* The EQY trial splits internal buses after memory mapping on both sides.
  The FIFO word bits now have the same spelling as the mapped gate signals.
  Each of 41 groups covers at most 100 words. The other control and data
  partitions remain mandatory. Temporary numeric wires under a hierarchy
  are excluded as match points. Clock-event semantics are preserved.
  EQY runs two PDR jobs with a 150 s partition limit and the original
  1800 s total. The latter includes setup. The four negative controls and
  two positives must give their expected results. Only a complete PASS,
  positive and matching partition names, per-partition PASS files and the
  EQY final summary qualify. Counts include partial progress on timeout.
  A failed partition may reflect a poor internal match. No automatic claim
  of a top-level RTL mismatch is made.
* KLayout is run only on E005 and E004. E002 still violates max capacitance.
  A temporary layout expands leaf VIA_ instances, retaining the standard cells
  and their instance properties. An independent native flatten operation
  checks the GDS readback at zero tolerance. The full original DRC and LVS
  decks run sequentially, including all ten global antenna checks. The
  checker first compares C02209 and C03079 against saved marker sets and
  clean LVS outcomes, and removes a logic gate in one disposable schematic
  to require a real LVS mismatch. A timed-out, missing or malformed report
  cannot pass. Original checker budgets remain 10800 and 7200 seconds.
  Compare wall time including preparation, CDL generation and checking.
* The compact samples lack the final ODB. The schematic is rebuilt with
  OpenROAD from the retained DEF, LEFs and master CDL. The checked GDS has
  a different byte hash. These are diagnostic results only. Qualification
  for strict admission requires a separately frozen end-to-end flow using
  the original final ODB, checker provenance, graph validation and all gates.
  V4 results never overwrite V3 evidence. Normal exit cleans temporary
  proof directories, expanded GDS, CDL, extracted netlists and databases.
  A force-killed worker can leave scratch that needs inspection.

## Monitoring

From the repository root use these commands.

```sh
python3 -B experiments/exp08_signoff/status.py
cat runs/ng45_mem4_v1/progress.json
systemctl --user list-units 'crossr2g*' --state=running
```

`runs/ng45_signoff_v4/v3_baseline.csv` is rendered from final V3 receipts.
Each sibling trial directory has its own plan, controls, progress and case
results. Run tests with the project's graph Python and the pinned KLayout
pymod directory on PYTHONPATH.

```sh
TOOLS=/data1/zhangdy/Tools/r2g-env
K=$(dirname "$(python3 -c 'import json;print(json.load(open("runs/r2g_ng45_large_repair_smoke_v3/m10/graph_only/E005/reports/drc.json"))["timeout_evidence"]["command"][0])')")
PYTHONPATH="$K/pymod" "$TOOLS/pyenvs/r2g-graph/bin/python" -B -m unittest discover -s experiments/exp08_signoff
python3 -B -m unittest discover -s experiments/exp07_memory_queue
```
