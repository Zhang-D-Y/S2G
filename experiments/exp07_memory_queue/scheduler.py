"""Bounded admission for the existing v2 cohort and the frozen v3 paired pilot.

The coordinator stays small. Each design runs in a separate systemd service
and loads only its own snapshot. Receipts remain the commit point.
"""
from collections import Counter
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
import fcntl
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
RUNS = REPO / "runs"
V2 = RUNS / "r2g_ng45_large_v2_strict_retry_v2_8w"
V3 = RUNS / "r2g_ng45_large_repair_smoke_v3"
CONTROL = RUNS / "ng45_mem4_v1"
GRAPH_PYTHON = REPO.parent / "Tools/r2g-env/pyenvs/r2g-graph/bin/python"
ACCOUNT = Path(f"/sys/fs/cgroup/user.slice/user-{os.getuid()}.slice")
PREFIX = "crossr2g-m4-job-"
GIB = 1024**3
CAP = 4
DELAY = 180
POLL = 10
RESERVE = 18
OLD_INTERRUPT = "RUN_2026-12-19_01-38-04_3117656_4919"


def require(value, why):
    if not value:
        raise RuntimeError(why)


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify(files):
    for name, expected in files.items():
        require(digest(Path(name)) == expected, f"manifest mismatch: {name}")


def lock(stack, path, *, optional=False):
    handle = stack.enter_context(path.open("a"))
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        if optional:
            return False
        raise
    return True


@dataclass(frozen=True)
class Task:
    cid: str
    margin: int = 0

    @property
    def name(self):
        return f"{self.cid}_m{self.margin}" if self.margin else self.cid

    @property
    def root(self):
        return V3 / f"m{self.margin}" if self.margin else V2

    @property
    def dataset(self):
        return self.root / "verified" if self.margin else REPO / "data/raw" / V2.name

    @property
    def receipt(self):
        return self.root / "receipts" / f"{self.cid}.json"

    @property
    def work(self):
        return self.root / "work" / self.cid

    def destinations(self):
        return {"accepted": self.dataset / "samples" / self.cid,
                "graph_only": self.root / "graph_only" / self.cid,
                "route_label_only": self.root / "route_label_only" / self.cid}


def preflight():
    plans = {root: read(root/"plan.json") for root in (V2, V3)}
    all_files = {}
    for root, plan in plans.items():
        require(plan["large_design_policy"]["strict_only"], "strict admission disabled")
        for k, v in plan["frozen_files"].items():
            require(all_files.setdefault(k, v) == v, "inconsistent frozen inputs")
        for m in ([5,10] if root == V3 else [0]):
            identity = dict(plan_sha256=digest(root/"plan.json"), batch_root=str(root))
            if m:
                identity["margin"] = m
            require(read(Task("E005",m).dataset/"batch_identity.json")==identity, "wrong dataset")
    verify(all_files)
    p2, p3 = plans[V2], plans[V3]
    require(p3["margins"] == [5,10] and [r["id"] for r in p3["queue"]]==["E005","E004","E002"],
            "unexpected smoke queue")
    require(p3["max_smoke_workers"] == 2 and p2["large_design_policy"]["max_workers"]>=CAP,
            "worker budget mismatch")
    parent = Path(p2["handoff"]["parent"])
    require(p2["queue"] == read(parent/"plan.json")["queue"], "v2 queue drift")
    tasks = [Task(row["id"],m) for row in p3["queue"] for m in p3["margins"]]
    tasks += [Task(row["id"]) for row in p2["queue"]]
    require(len(set(tasks))==len(tasks)==102 and all(re.fullmatch(r"[CE]\d+",t.cid) for t in tasks),
            "unexpected task identity")
    return tasks, p2["handoff"], max(p["large_design_policy"]["min_free_gib"] for p in plans.values())


def memory(path=ACCOUNT):
    def number(field):
        s=(path/field).read_text().strip()
        return int(s)/GIB if s!="max" else float("inf")
    def values(field):
        return {k: int(v) for k,v in (line.split() for line in (path/field).read_text().splitlines())}
    stats = values("memory.stat")
    events = values("memory.events")
    psi = {line.split()[0]:float(line.split()[1].split("=")[1])
           for line in (path/"memory.pressure").read_text().splitlines()}
    # Discount only cold, clean cache. Keep a buffer below both account limits.
    cold = max(0, stats["inactive_file"]-stats["file_dirty"]-stats["file_writeback"])/GIB
    used = number("memory.current")
    high, hard = min(75,number("memory.high")), min(80,number("memory.max"))
    return dict(current_gib=round(used,3), high_gib=high, max_gib=hard,
                working_gib=round(max(used-cold,stats["anon"]/GIB),3),
                cold_file_gib=round(cold,3), high_events=events["high"],
                oom_kills=events["oom_kill"], some_avg10=psi["some"], full_avg10=psi["full"])


def admission(mem, busy, free, min_free, cooldown, reservations):
    reasons=[]
    if busy >= CAP:
        reasons.append("worker_limit")
    if free < min_free:
        reasons.append("disk_reserve")
    if cooldown > 0:
        reasons.append("cooldown")
    if mem["some_avg10"] >= 1 or mem["full_avg10"] >= 0.2:
        reasons.append("pressure")
    budget=min(mem["high_gib"]-6,mem["max_gib"]-10)
    # Prevent an idle page cache from blocking the queue forever.
    if busy and mem["current_gib"] >= mem["high_gib"]-2:
        reasons.append("near_memory_high")
    if mem["working_gib"]+reservations+RESERVE > budget:
        reasons.append("memory_reserve")
    return reasons


def commands(*args):
    return subprocess.run(args, check=True, capture_output=True, text=True, timeout=30).stdout


def live_units():
    text=commands("systemctl","--user","list-units","--all","--plain","--no-legend",
                  "--no-pager","--full",PREFIX+"*.service")
    result=set()
    for line in text.splitlines():
        name,_,active,*_=line.split()
        if active not in ("inactive","failed"):
            result.add(name)
    return result


def launch(key, unit):
    commands("systemd-run", "--user", "--collect", "--unit="+unit,
             "--working-directory="+str(REPO), "--property=KillMode=control-group",
             "--property=StandardOutput=append:"+str(CONTROL/(key+".log")),
             "--property=StandardError=inherit", "/usr/bin/env","-u","PYTHONHOME","-u","PYTHONPATH",
             "PYTHONDONTWRITEBYTECODE=1","PYTHONUNBUFFERED=1",str(GRAPH_PYTHON),
             str(HERE/"worker.py"),key)


def stage(work):
    try:
        reports=work/"reports"
        if (work/"retained").is_dir():
            return "retain"
        if (work/"cutoff/_full_backfill_build").is_dir():
            return "graph_backfill"
        if (reports/"equivalence_proof.log").is_file():
            return "proof_finished"
        if (reports/"endpoint_coverage.json").is_file():
            return "equivalence"
        if (reports/"ppa.json").is_file():
            return "post_route_checks"
        logs=list(work.glob("backend/RUN_*/substage_stdio/*.stdout.log"))
        return max(logs,key=lambda f:f.stat().st_mtime_ns).name.split(".")[0] if logs else "frontend"
    except FileNotFoundError:
        return "retaining"


def receipt(path):
    doc=read(path)
    require(doc["case_id"]==path.stem, "case mismatch")
    if doc["status"]=="accepted":
        sample=Path(doc["sample"])
        require(doc["strict_pass"] is True and (sample/"strict_attestation.json").is_file()
                and read(sample/"sample_receipt.json")["case"]["id"]==path.stem,"unbound admission")
    return doc


def parent_receipts(handoff):
    parent=Path(handoff["parent"])
    files={p.stem:p for p in (parent/"receipts").glob("*.json")}
    require(set(files)==set(handoff["completed"]+handoff["in_flight"]), "incomplete parent receipts")
    docs={}
    for cid,path in files.items():
        original=receipt(path)
        original.update(source_receipt=str(path),source_sha256=digest(path))
        docs[cid]=original
    return docs


def archive_interrupt(task):
    """Only the confirmed OOM interruption in this pilot, before starting a new run."""
    scratch=task.work
    if not scratch.exists():
        return
    require(task==Task("E005",5) and not scratch.is_symlink() and
            read(scratch/"owner.json")==dict(batch=str(task.root),case=task.cid),
            "foreign scratch")
    run=scratch/"backend"/OLD_INTERRUPT
    require(read(scratch/".signoff_record.json")["run_tag"]==OLD_INTERRUPT,"changed run")
    require(not task.receipt.exists() and not (scratch/"retained").exists() and
            not any(p.exists() for p in task.destinations().values()),"recover a completed sample first")
    res=scratch/"orfs/results/nangate45/axis_fifo/batch"
    entry=read(res/"5_2_drt_entry_stamp.json")
    require(entry["run_id"]==OLD_INTERRUPT and entry["called"] and
            not (res/"5_2_route.odb").exists(),"unexpected DRT state")
    stages=[json.loads(line) for line in (run/"substage_log.jsonl").read_text().splitlines()]
    require([s["substage"] for s in stages]==["synth","floorplan","place","cts","grt"] and
            all(s["status"]==0 and s["run_id"]==OLD_INTERRUPT for s in stages),"unexpected stage record")
    p=CONTROL/"interruptions"/(OLD_INTERRUPT+".json")
    doc=dict(task=task.name,run_id=OLD_INTERRUPT,reason="systemd-oomd",stage="drt",
             service="crossr2g-ng45-repair-smoke-v3.service",end="2026-12-19T02:17:59-06:00",
             qualified_drt_timeout=False,strict=False,entry=entry,stages=stages,
             driver_tail=(run/"substage_stdio/drt.stdout.log").read_text(errors="replace")[-2048:],
             grt_sha256=digest(res/"5_1_grt.odb"),margin=read(scratch/"smoke.json")["margin"],
             generic_sha256=digest(scratch/"generic.v"),sdc_sha256=digest(scratch/"constraints/constraint.sdc"))
    write(p,doc)
    require(read(p)==doc,"interruption not recorded")
    quarantine=task.root/("interrupted-"+OLD_INTERRUPT)
    require(not quarantine.exists(),"interruption archive exists")
    scratch.rename(quarantine)
    shutil.rmtree(quarantine)


def reservations(inherited, units):
    """Allow for simultaneous growth after light frontend phases."""
    base=ACCOUNT/f"user@{os.getuid()}.service/app.slice"
    charges={u:1 for u in units}
    if inherited:
        charges["crossr2g-ng45-strict-v2-8w.service"]=len(inherited)
    extra=0
    for unit, num in charges.items():
        try:
            lines=(base/unit/"memory.stat").read_text().splitlines()
            anon=int(dict(line.split() for line in lines)["anon"])/GIB
        except FileNotFoundError:
            anon=0
        extra+=max(0,14*num-anon)
    return round(extra,3)


def choose(tasks, known, active, paused, owned):
    smoke_active=sum(t.margin>0 for t in active)
    for t in tasks:
        if t in known or t in active or t in paused:
            continue
        if (t.margin and smoke_active<2) or (not t.margin and owned):
            return t
    return None


def publish(tasks, known, owned, inherited, running, paused, state, mem, free, reasons, extra, cooldown):
    active=set(running)|inherited
    stages={t.name:stage(t.work) for t in sorted(active,key=lambda t:t.name)}
    pilot=[t for t in tasks if t.margin]
    batch=[t for t in tasks if not t.margin]
    pending=[t for t in tasks if t not in active and t not in known]
    now=time.time()
    status="complete" if not pending and not active else (
        "running" if active else "needs_review" if all(t in paused for t in pending) else "waiting")
    shared=dict(status=status,pid=os.getpid(),updated_epoch=now,max_workers=CAP,active_count=len(active),
                free_gib=round(free,2),memory=mem,admission_blockers=reasons,
                extra_gib=extra,new_worker_gib=RESERVE,cooldown_s=round(max(0,cooldown)))
    vdone={t.name:known[t]["status"] for t in pilot if t in known}
    strict={}
    for t in pilot:
        if t in known and known[t]["status"]=="accepted":
            strict.setdefault(t.cid,known[t]["sample"])
    live={t.name:stages[t.name] for t in pilot if t in active}
    vp=[t.name for t in pending if t.margin]
    vstatus="complete" if len(vdone)==len(pilot) else "running" if live else (
        "needs_review" if all(t in paused for t in pending if t.margin)
        else "waiting_for_slot" if len(active)>=CAP else "waiting_for_memory_or_cooldown")
    vdoc=dict(shared,batch_root=str(V3),plan_sha256=state["v3_sha256"],target=len(pilot),
              active=live,completed=vdone,pending=vp,strict_unique=len(strict),strict_samples=strict,
              predecessor_active=sorted(t.cid for t in inherited),queue_progress=str(CONTROL/"progress.json"))
    vdoc["status"]=vstatus
    write(V3/"progress.json",vdoc)
    bactive=sorted(t.cid for t in batch if t in active)
    counts=Counter(known[t]["status"] for t in batch if t in known)
    bdoc=dict(shared,target=len(batch),allowed_attempts=len(batch),queue_size=len(batch),
              active=bactive,completed=sum(counts.values()),counts=dict(counts),
              pending=sum(t in pending for t in batch),inherited_active=sorted(t.cid for t in inherited),
              parent_drained=True,dataset=str(batch[0].dataset),queue_progress=str(CONTROL/"progress.json"))
    if owned:
        if bdoc["completed"]==len(batch):
            bdoc["status"]="queue_exhausted"
        write(V2/"progress.json",bdoc)
    write(CONTROL/"progress.json",dict(shared,active=stages,awaiting_v2_lock=not owned,
          inherited=sorted(t.name for t in inherited),running_units={t.name:u for t,u in running.items()},
          blocked_attempts=sorted(t.name for t in paused),next_in_order=[t.name for t in pending[:8]],
          v3=dict(status=vstatus,completed=vdone,strict_unique=len(strict),pending=vp),
          v2=dict(counts=dict(counts),completed=bdoc["completed"],pending=bdoc["pending"],active=bactive)))
    return status


def coordinate(stack):
    lock(stack,V3/".handoff.lock")
    lock(stack,V3/".lock")
    tasks,handoff,min_free=preflight()
    parent=Path(handoff["parent"])
    lock(stack,parent/".lock")
    originals=parent_receipts(handoff)
    saved=read(V3/"slots.json")
    initial={Task(cid) for cid in saved["draining"] if cid not in originals}
    require(len(initial)==4 and initial.issubset(tasks),"unexpected handoff")
    require(all(saved["draining"][t.cid]==str(t.receipt) for t in initial),"wrong receipt paths")
    identity=dict(v2_sha256=digest(V2/"plan.json"),v3_sha256=digest(V3/"plan.json"),
                  code={str(p):digest(p) for p in (Path(__file__).resolve(), HERE/"worker.py")})
    statefile=CONTROL/"state.json"
    if statefile.exists():
        state=read(statefile)
        require(all(state[k]==v for k,v in identity.items()),"queue or scheduler changed")
    else:
        state=dict(identity,units={},tries={},last_launch=0,hold_until=0)
        write(statefile,state)
    by_key={t.name:t for t in tasks}
    owned=False
    prior=None
    hold=max(state["hold_until"],time.time()+60)
    while True:
        now=time.time()
        units=live_units()
        require(units<=set(state["units"].values()),"unexpected active service")
        if not owned:
            # Do not retain failed nonblocking lock handles across polls.
            acquired=ExitStack()
            if lock(acquired,V2/".lock",optional=True):
                stack.enter_context(acquired)
                owned=True
                for cid,doc in originals.items():
                    dest=V2/"receipts"/f"{cid}.json"
                    if not dest.exists():
                        write(dest,doc)
                first=read(parent/"progress.json")
                first.update(status="handed_off",active=[],pending=0,completed=len(originals),
                             updated_epoch=now,successor=str(CONTROL/"progress.json"),
                             counts=dict(Counter(d["status"] for d in originals.values())))
                write(parent/"progress.json",first)
                print("Acquired v2 lock",flush=True)
            else:
                acquired.close()
                old=read(V2/"progress.json")
                require(old["pid"]==saved["pid"] and old["updated_epoch"]==saved["heartbeat"],
                        "unrecognized dispatcher holding v2 lock")
        inherited=set() if owned else {t for t in initial if not t.receipt.exists() or t.work.exists()}
        running={by_key[k]:u for k,u in state["units"].items() if u in units}
        require(not inherited.intersection(running),"duplicate job")
        require(len(inherited)+len(running)<=CAP,"worker limit exceeded")
        known={Task(cid):item for cid,item in originals.items()}
        for t in tasks:
            if t in running or t in inherited or not t.receipt.exists():
                continue
            doc=receipt(t.receipt)
            require(doc["case_id"]==t.cid,"receipt key mismatch")
            if t in known:
                require(doc["source_sha256"]==known[t]["source_sha256"],"source receipt changed")
            known[t]=doc
        for key in list(state["units"]):
            t=by_key[key]
            if t in running:
                continue
            unit=state["units"].pop(key)
            if t not in known:
                print("Interrupted without receipt:",key,unit,flush=True)
                hold=max(hold,now+600)
                state["hold_until"]=hold
            else:
                print("Completed",key,known[t]["status"],flush=True)
            write(statefile,state)
        paused={t for t in tasks if state["tries"].get(t.name,0)>=2 and t not in known and t not in running}
        mem=memory()
        if prior and (mem["high_events"]>prior["high_events"] or mem["oom_kills"]>prior["oom_kills"]):
            hold=max(hold,now+300)
        if mem["some_avg10"]>=1 or mem["full_avg10"]>=0.2:
            hold=max(hold,now+120)
        prior=mem
        free=shutil.disk_usage(RUNS).free/GIB
        extra=reservations(inherited,running.values())
        cooldown=max(hold,state["last_launch"]+DELAY)-now
        active=set(running)|inherited
        reasons=admission(mem,len(active),free,min_free,cooldown,extra)
        task=choose(tasks,known,active,paused,owned)
        if task is None and len(known)<len(tasks):
            reasons.append("awaiting_worker_or_handoff")
        status=publish(tasks,known,owned,inherited,running,paused,state,mem,free,reasons,extra,cooldown)
        if status=="complete" and owned:
            return
        if task is not None and not reasons:
            verify(state["code"])
            count=state["tries"].get(task.name,0)+1
            unit=f"{PREFIX}{task.name}-{count}.service"
            state["units"][task.name]=unit
            state["tries"][task.name]=count
            state["last_launch"]=time.time()
            write(statefile,state)
            print("Starting",task.name,"attempt",count,mem,flush=True)
            launch(task.name,unit)
            continue
        time.sleep(POLL)


if __name__=="__main__":
    CONTROL.mkdir(exist_ok=True)
    with ExitStack() as stack:
        lock(stack,CONTROL/".lock")
        coordinate(stack)
