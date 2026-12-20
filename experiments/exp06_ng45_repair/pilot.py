"""Run the six paired attempts with separate receipts and strict, deduplicated admission."""
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import fcntl
from pathlib import Path
import shutil
import os
import sys
import time

ROOT = Path(sys.argv[1]).resolve()
REPO = ROOT.parents[1]
sys.path[:0] = [str(ROOT/"runtime/scripts"),str(ROOT/"runtime/src")]
import build_training_dataset as b
from cross_r2g.core.utils import read_json, require, sha256_file, verify_manifest, write_json


def verify_sample(row, sample, strict):
    raw = read_json(sample/"sample_receipt.json")
    require(raw["case"]==row, "sample mismatch")
    verify_manifest({str(sample/k):v for k,v in raw["artifacts_sha256"].items()})
    if strict:
        ok, reasons = b.retained_attestation(sample,raw["run_id"]).verify_strict_closure()
        require(ok and raw["original_attestation"] and (sample/"strict_attestation.json").is_file(),
                f"strict closure failed {reasons}")
        require(read_json(sample/"reports/margin.json")["confirmed"] and
                read_json(sample/"reports/drv_screen.json")["decision"]=="run","invalid precheck")
        require(read_json(sample/"cutoff/generated/four_stage.validation.json")["status"]=="PASS"
                and all((sample/"cutoff/generated/stages"/s/"heterograph.pt").is_file() for s in b.STAGES),
                "missing stage graph")
    return raw


def read_completed(branch, dataset, row):
    cid=row["id"]
    path=branch/"receipts"/f"{cid}.json"
    if not path.exists():
        for status, folder in (("accepted",dataset/"samples"),("graph_only",branch/"graph_only"),
                               ("route_label_only",branch/"route_label_only")):
            sample=folder/cid
            if (sample/"sample_receipt.json").exists():
                verify_sample(row,sample,status=="accepted")
                write_json(path,dict(case_id=cid,status=status,strict_pass=status=="accepted",
                                     recovered=True,sample=str(sample)))
                break
        else:
            return None
    doc=read_json(path)
    require(doc["case_id"]==cid,"receipt mismatch")
    if doc["status"]=="accepted":
        require(doc.get("strict_pass") and Path(doc["sample"])==dataset/"samples"/cid,"bad admission")
        verify_sample(row,Path(doc["sample"]),True)
    return doc


def stage(branch,cid):
    work=branch/"work"/cid
    reports=work/"reports"
    if (reports/"equivalence_proof.log").exists():
        return "eqy"
    if (reports/"drv_screen.json").exists():
        return "post_route_checks"
    for run in (work/"backend").glob("RUN_*"):
        files=list((run/"substage_stdio").glob("*.stdout.log"))
        if files:
            return max(files,key=lambda p:p.stat().st_mtime).name.split(".")[0]
        return "orfs"
    return "frontend"


def main():
    import torch
    torch.set_num_threads(1)
    plan=read_json(ROOT/"plan.json")
    verify_manifest(plan["frozen_files"])
    require(b.ROOT==ROOT/"runtime" and plan["target"]==3 and plan["margins"]==[5,10], "bad snapshot")
    bound=b.BoundPaths.load()
    pins=bound.resolve_pinned_tools()
    identity=dict(plan_sha256=sha256_file(ROOT/"plan.json"),batch_root=str(ROOT))
    jobs={}
    completed={}
    for row in plan["queue"]:
        cid=row["id"]
        for margin in plan["margins"]:
            name=f"{cid}_m{margin}"
            branch=ROOT/f"m{margin}"
            dataset=branch/"verified"
            for folder in (branch/"receipts",branch/"work",dataset):
                folder.mkdir(parents=True,exist_ok=True)
            marker=dataset/"batch_identity.json"
            if not marker.exists():
                require(not any(dataset.iterdir()),"unowned dataset")
                write_json(marker,dict(identity,margin=margin))
            require(read_json(marker)==dict(identity,margin=margin),"marker mismatch")
            jobs[name]=(row,branch,dataset,dict(plan,smoke={cid:dict(plan["smoke"][cid],margin=margin)}))
            value=read_completed(branch,dataset,row)
            if value is not None:
                completed[name]=value
    active={}
    with ThreadPoolExecutor(max_workers=2) as pool:
        while True:
            for f in list(active):
                if f.done():
                    key=active.pop(f)
                    f.result()
                    completed[key]=read_completed(*[jobs[key][i] for i in (1,2,0)])
                    print(key,completed[key]["status"],flush=True)
            # The predecessor drains in-flight jobs. Count unfinished receipts directly.
            state=read_json(ROOT/"slots.json")
            held=[cid for cid,receipt in state["draining"].items() if not Path(receipt).is_file()]
            capacity=max(0,min(2,8-len(held)))
            free=shutil.disk_usage(ROOT).free/2**30
            for key,args in jobs.items():
                if len(active)>=capacity or free<plan["large_design_policy"]["min_free_gib"]:
                    break
                if key in completed or key in active.values():
                    continue
                active[pool.submit(b.execute,*args,bound,pins)]=key
                print("Started",key,flush=True)
            live={}
            for key in active.values():
                try:
                    live[key]=stage(jobs[key][1],jobs[key][0]["id"])
                except FileNotFoundError:
                    live[key]="retaining"
            strict={}
            for key in jobs:
                doc=completed.get(key,{})
                if doc.get("strict_pass") is True and doc.get("status")=="accepted":
                    strict.setdefault(doc["case_id"],doc["sample"])
            done=len(completed)==len(jobs)
            status="complete" if done else "running" if live else "waiting_for_slot" if capacity==0 else "low_disk"
            write_json(ROOT/"progress.json",dict(identity,status=status,pid=os.getpid(),active=live,
                       completed={k:v["status"] for k,v in completed.items()},predecessor_active=held,
                       pending=[k for k in jobs if k not in completed and k not in live],
                       target=len(jobs),strict_unique=len(strict),strict_samples=strict,
                       free_gib=round(free,2),updated_epoch=time.time()))
            if done:
                return
            if active:
                wait(active,timeout=10,return_when=FIRST_COMPLETED)
            else:
                time.sleep(10)


if __name__=="__main__":
    with (ROOT/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
