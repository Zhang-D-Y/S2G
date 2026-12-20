"""One isolated worker per design. Never mix the two frozen Python packages."""
import sys
from contextlib import ExitStack
from pathlib import Path

from scheduler import (CONTROL, HERE, REPO, V2, V3, Task, digest, lock, preflight, read, receipt,
                       require, verify, write)


def prepare(task, plan):
    repo = V3/"runtime" if task.margin else REPO
    sys.path[:0] = [str(repo/"scripts"),str(repo/"src")]
    import build_training_dataset as b
    import torch
    torch.set_num_threads(1)
    require(b.ROOT==repo, "wrong builder")
    row=next(r for r in plan["queue"] if r["id"]==task.cid)
    if task.margin:
        profile=dict(plan["smoke"][task.cid],margin=task.margin)
        plan=dict(plan,smoke={task.cid:profile})
    return b,row,plan


def recover(b, task, row):
    """Recover a completed atomic dataset rename before attempting any scratch cleanup."""
    found=[(s,p) for s,p in task.destinations().items() if p.exists()]
    if not found:
        return False
    require(len(found)==1,"conflicting destinations")
    status,sample=found[0]
    require(not sample.is_symlink(),"unexpected symlink")
    raw=read(sample/"sample_receipt.json")
    require(raw["case"]==row, "different sample")
    verify({str(sample/k):v for k,v in raw["artifacts_sha256"].items()})
    strict=status=="accepted"
    if strict:
        ok,reasons=b.retained_attestation(sample,raw["run_id"]).verify_strict_closure()
        require(ok and raw["original_attestation"] and (sample/"strict_attestation.json").is_file(),
                f"strict recovery failed: {reasons}")
        generated=sample/"cutoff/generated"
        require(read(generated/"four_stage.validation.json")["status"]=="PASS" and
                all((generated/"stages"/s/"heterograph.pt").is_file() for s in b.STAGES),
                "missing graph validation")
        if task.margin:
            margin=read(sample/"reports/margin.json")
            require(margin["confirmed"] and margin["margin"]==task.margin
                    and read(sample/"reports/drv_screen.json")["decision"]=="run", "branch mismatch")
    write(task.receipt,dict(case_id=task.cid,status=status,sample=str(sample),strict_pass=strict,recovered=True))
    return True


def run(key):
    state=read(CONTROL/"state.json")
    verify(state["code"])
    require(key in state["units"],"not admitted")
    tasks,_,_=preflight()
    task=next(t for t in tasks if t.name==key)
    require(state["units"][key] in Path("/proc/self/cgroup").read_text(), "wrong worker service")
    with ExitStack() as stack:
        lock(stack,CONTROL/f"{key}.lock")
        if task.receipt.is_file():
            return
        parent=V3 if task.margin else V2
        require(digest(parent/"plan.json")==state["v3_sha256" if task.margin else "v2_sha256"],
                "plan changed")
        b,row,plan=prepare(task,read(parent/"plan.json"))
        if recover(b,task,row):
            return
        if task.work.exists():
            require(not task.work.is_symlink() and not (task.work/"retained/sample_receipt.json").exists(),
                    "uncommitted sample needs inspection")
            require(read(task.work/"owner.json")==dict(batch=str(task.root),case=task.cid),"foreign workspace")
            # Retain interruption cost, never turn an external kill into a DRT timeout.
            for p in task.work.glob("backend/RUN_*/substage_log.jsonl"):
                path=CONTROL/"interruptions"/(p.parent.name+".json")
                if not path.exists():
                    write(path,dict(task=key,run_id=p.parent.name,reason="no terminal receipt",
                                    qualified_drt_timeout=False,substage_log=p.read_text()))
        bound=b.BoundPaths.load()
        b.execute(row,task.root,task.dataset,plan,bound,bound.resolve_pinned_tools())
        doc=receipt(task.receipt)
        print(key,doc["status"],doc.get("wall_s"),doc.get("error",""),flush=True)


if __name__=="__main__":
    run(sys.argv[1])
