"""Create an isolated source overlay and bind the paired branches to their parents."""
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(REPO/"src"), str(REPO/"scripts")]
from cross_r2g.core.utils import files_manifest, read_json, require, verify_manifest, write_json
import repair

CASES = ("E005", "E004", "E002")


def snapshot(root):
    runtime = root / "runtime"
    runtime.mkdir(exist_ok=False)
    for path in (REPO/"src/cross_r2g").rglob("*.py"):
        out = runtime/path.relative_to(REPO)
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, out)
    for path in ("scripts/build_training_dataset.py", "scripts/reprove_training_signoff.py",
                 "configs/paths.local.json","experiments/exp03_stage3_early_stop_triage/min_pdn_core.tcl"):
        (runtime/path).parent.mkdir(exist_ok=True, parents=True)
        shutil.copy2(REPO/path, runtime/path)
    (runtime/"assets").symlink_to(REPO/"assets", target_is_directory=True)
    shutil.copy2(HERE/"repair.py", runtime/"scripts/repair.py")
    subprocess.run(["patch","--batch","-F0","-p0","-i",HERE/"pilot.patch"],cwd=runtime,check=True)
    for p in runtime.rglob("*.py"):
        compile(p.read_text(),str(p),"exec")
    return runtime


def freeze(root):
    parent = REPO/"runs/r2g_ng45_large_v2_strict_retry_v1"
    require(not (root/"plan.json").exists(), "already frozen")
    plan = read_json(parent/"plan.json")
    verify_manifest(plan["frozen_files"])
    policy = plan["large_design_policy"]
    proof = policy.pop("proof_retry")
    repair.controls(root/"controls",proof)
    rows = {r["id"]:r for r in plan["queue"]}
    inputs = [parent/"plan.json", *HERE.glob("*.py"), HERE/"pilot.patch", *sorted((root/"controls").rglob("*"))]
    evidence = {}
    for cid in CASES:
        s = parent/"graph_only"/cid
        raw = read_json(s/"sample_receipt.json")
        require(raw["case"]==rows[cid] and not read_json(parent/"receipts"/f"{cid}.json")["strict_pass"],
                "unexpected source")
        files = ["generic.v","constraints/constraint.sdc","reports/equivalence_proof.log","reports/ppa.json"]
        verify_manifest({str(s/k):raw["artifacts_sha256"][k] for k in files})
        inputs.extend([s/"sample_receipt.json",*(s/k for k in files)])
        require(raw["artifacts_sha256"]["constraints/constraint.sdc"]==policy["prior_sdc_sha256"][cid],"SDC drift")
        log=(s/"reports/equivalence_proof.log").read_text()
        require("No SAT model available" in log and ("$adff" in log or "$mem_v2" in log),"unexpected proof")
        require("mem [" in (s/"generic.v").read_text() or "$mem_v2" in log, "memory profile changed")
        evidence[cid]=dict(proof, gold_sha256=raw["artifacts_sha256"]["generic.v"],
                           memory=True, async_ff="$adff" in log, baseline_run=raw["run_id"],
                           baseline_ppa=read_json(s/"reports/ppa.json")["summary"]["timing"])
    runtime=snapshot(root)
    plan.update(schema="cross_r2g.ng45.repair_smoke.v3",target=3,queue=[rows[c] for c in CASES],
                family_count=len({rows[c]["family"] for c in CASES}),smoke=evidence,
                margins=[5,10], max_smoke_workers=2,
                repair=dict(parent=str(parent),stage="grt",expansion="manual_only_after_strict",
                            selection="first strict pass per case by ascending margin"))
    policy["max_workers"]=2
    plan["frozen_files"].update(files_manifest([*inputs,*runtime.rglob("*")]))
    write_json(root/"plan.json",plan)


if __name__=="__main__":
    freeze(Path(sys.argv[1]).resolve())
