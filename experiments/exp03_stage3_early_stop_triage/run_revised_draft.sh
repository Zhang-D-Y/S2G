#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname -- "${BASH_SOURCE[0]}")/../.."
run_dir="${1:?Expected a prepared placement-reference directory}"
graph_python="${2:?Expected the pinned graph Python executable}"
exp=experiments/exp03_stage3_early_stop_triage
matrix="${3:-$exp/matrix.v2_ng45_sky130hd_probe.r1.draft.json}"
routed="$run_dir/materialized"

"$graph_python" "$exp/run_stage3_pilot.py" --phase place_references --plan-dir "$run_dir" --matrix "$matrix"
"$graph_python" "$exp/prepare_matrix.py" --matrix "$matrix" --out "$routed" \
  --references "$run_dir/place_reference_receipts.json"
for phase in controls sampling_baseline sampling_stress yield_summary inventory; do
  "$graph_python" "$exp/run_stage3_pilot.py" --phase "$phase" --plan-dir "$routed" --matrix "$matrix"
done
