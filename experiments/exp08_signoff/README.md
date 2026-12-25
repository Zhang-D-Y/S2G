# Nangate45 checker replay

This batch rechecks retained data from the three 10% V3 trials. It leaves all
existing datasets, gates, proof logs and receipts unchanged. The regular 96-case
queue continues under its original manifest. The supervisor runs as
`crossr2g-ng45-mem4-v3.service` using `parallel.py`. It adopts the original
workers under the same locks. Run only one dispatcher at a time. Each of
`crossr2g-checker-v4.service` and `crossr2g-checker-v4b.service` occupies one
of the four total slots and has a 14 GiB hard cap. Normal flow launches
still reserve 18 GiB. The 180-second stagger and memory gates cover both
types of work. In a fresh queue publish both additional plans before
starting the dispatcher. Run `register.py eco` followed by `register.py fifo`
using the graph Python. Each label can be registered only once. The dispatcher
reads unclaimed plans in lexical order. The existing `layout_v1` plan stays
unchanged. Plans can overlap when capacity permits.
A checker plan is claimed once. An interrupted checker or failed control
requires review before a new plan. Check the worker log and service state
if the progress entry stops changing. The queue heartbeat updates every ten
seconds. The checker progress file changes only on transitions.

## Additional experiments

* `eco_v1` loads a fresh copy of the E002 10% GRT checkpoint for each
  arm. The control retains the original cells. The alternatives upsize
  AOI221_X2 to X4 or isolate four southern loads with BUF_X2. Validate the
  exact driver and load set before changing connectivity. Prove both local
  Boolean identities in the same Liberty. Check placement and rerun detailed
  routing with seed 17, antenna repair, fill, OpenRCX and STA. Compare the
  three replay arms together. A control discrepancy from the historical
  flow must be disclosed. The separately logged fixed-SPEF estimate in
  `eco_preflight_v1` omits changed route geometry. Neither the cell proof
  nor the local route replay establishes end-to-end equivalence or GDS signoff.
* `fifo_v1` compares the recorded E005 PDR run (100 words per group) with
  two new runs sharing 200-word groups and a joint depth-output group.
  The grouped PDR arm allows 150 s per partition. The other uses SMTBMC
  with Bitwuzla for 45 s and PDR for 105 s on unresolved partitions.
  A definitive failure stays a failure. Each arm gets two jobs and 1800 s
  including setup, plus the same six small controls outside that budget.
  Count dispatched partitions from the EQY log separately from passes.
  The historical run started 67 of 103 partitions and never dispatched
  the 26 depth-output partitions. Use design-level proof completion for
  comparisons across partitionings. The two grouping changes are bundled.
* `geometry_check_v1` records zero-tolerance geometry checks only. The
  separate `layout_v1` plan repeats expansion and runs both frozen decks.
  Progress and partial results remain diagnostic. Do not add any of these
  samples to the strict dataset without a separate end-to-end qualification.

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

## Follow-up diagnostics

The same controller accepts three new plans. Each label is immutable. Use
the graph Python to run `next_batch.py netprobe`, `next_batch.py fifo_chain`
and `next_batch.py eco_batch` once in a new experiment root with the recorded
parents available. The dispatcher uses the order below, admits at most two
diagnostics and counts them against the four design slots.

| Plan | What changes | Required evidence |
|---|---|---|
| a_netprobe_v2 | Whole-chip flat antenna extraction after the original local checks. LVS uses a temporary spatial hierarchy with identity transforms, keeping every original shape and instance. | Exact layout comparison after flattening the helper level, all ten antenna calls, matching small-control markers, both clean LVS controls and a rejected mutated CDL. |
| b_fifo_chain_v2 | Reuse the 100-word RAM groups and exact E005 partition names. RAM proceeds to PDR directly. Other partitions use 12 s SMT and 138 s PDR on unresolved results. | Two workers, 1800 s wall budget including setup. Require EQY PASS, the entire native partition summary, 40,960 RAM matches and matching status files. |
| c_eco_batch_v2 | E002 provides the measured reference for local gate edits. C00399 and C01162 are the two transfer cases, each with two earlier cap violations and positive setup and hold. | Reproduce two violations from the same GRT database, check driver and sinks, prove cell identities, reroute and extract SPEF for each legal edit. |

The connectivity probe counts contacts per connected component in a separate
flat reconstruction of the DRC connectivity. It also tests a variant with
poly removed from the diode diffusion. The variant is strictly diagnostic.
The full DRC replay keeps the original diode expression, connectivity and
ratios. The LVS deck remains unchanged. Helper bins never clip geometry or
perform separate local LVS checks. For each large run, inspect both
`original` and `cut` in the result, extraction time, peak component size,
the DRC and LVS outcomes and the total cost. No change to the platform deck
or existing dataset is implied.

In the EQY run a private make launcher schedules two final partition targets
at a time. Each inner make uses the original EQY strategy recipes for one
partition and can run its fallback immediately. The native summary still
checks the complete target list. Two extra controls force UNKNOWN with the
EQY dummy strategy on both a correct and a faulty memory design. They must
actually dispatch PDR. An SMT FAIL remains a failure. Counts of completed
fallbacks include failed and timed-out attempts.

The ECO comparisons use the same routing seed as E002. Each new case records
its own source run under `E002/<case>`. The script selects the lowest
available stronger drive with matching pin roles and at least 10% capacitance
headroom in the screened families. The alternative buffers the farthest
half of the sinks by Manhattan distance. A missing replacement, failed
precondition, timeout or missing measurement is recorded separately. Only a
nonnegative setup and hold result with zero reported electrical, antenna
and detailed-route violations clears the diagnostic physical screen. Strict
admission still requires the original end-to-end verification contract.

## Temporary files and memory

Normal checker exits remove scratch databases, SPEF copies, expanded layouts
and solver work directories. Keep sample receipts and the retained GRT
checkpoints, final DEF, GDS, SPEF, proof logs and graph files together.
`trim_cache.py` advises the OS to release clean file pages without unlinking
files or dropping system-wide caches. The user service
`crossr2g-ng45-cache-v1.service` is bound to the queue supervisor. It
checks every 15 minutes while the heartbeat is live, under memory admission
pressure or at 65 GiB and above. It considers only old graph-only samples
with matching receipt paths and completed routing stages with PPA and RCX
reports. It excludes files open or mapped by queue services, recent files,
hard links and symlinks. Consult `runs/ng45_mem4_v1/cache.log` for measured
resident bytes before and after each pass. File pages can return on later
reads. This operation does not reclaim disk blocks.
