"""Admit a single capped checker beside the unmodified, resumable Exp07 queue."""
from contextlib import ExitStack
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"exp07_memory_queue"))
import scheduler as q

ROOT = q.RUNS/"ng45_signoff_v4"
UNIT = "crossr2g-checker-v4.service"
BASE_ADMIT, BASE_PUBLISH = q.admission, q.publish
LIMIT = 14


def decide(mem, busy, free, minimum, cooldown, reserved, live, ready):
    if live:
        extra = q.reservations([], [UNIT])
        return False, BASE_ADMIT(mem,busy+1,free,minimum,cooldown,reserved+extra)
    # The isolated checker has a hard 14 GiB service cap. Flow reservations
    # remain at 18 GiB. Keep exactly the same pressure and safety buffers.
    if ready and not BASE_ADMIT(mem,busy,free,minimum,cooldown,reserved+LIMIT-q.RESERVE):
        return True, ["checker_dispatch"]
    return False, BASE_ADMIT(mem,busy,free,minimum,cooldown,reserved)


def live_service():
    result=q.commands("systemctl","--user","list-units","--all","--plain","--no-legend",
                      "--no-pager","--full",UNIT)
    return any(r[0]==UNIT and r[2] not in ("failed","inactive")
               for r in map(str.split,result.splitlines()) if r)


def pending():
    for plan in sorted(ROOT.glob("*/plan.json")):
        if not (plan.parent/"started.json").exists():
            return plan


def launch(plan):
    spec=q.read(plan)
    q.verify(spec["code"])
    q.write(plan.parent/"started.json",dict(epoch=time.time(),plan_sha256=q.digest(plan)))
    q.commands("systemd-run","--user","--collect","--unit="+UNIT,
               "--working-directory="+str(q.REPO), "--property=KillMode=control-group",
               f"--property=MemoryMax={LIMIT}G",
               "--property=StandardOutput=append:"+str(plan.parent/"worker.log"),
               "--property=StandardError=inherit",str(q.GRAPH_PYTHON),"-B","-u",
               str(HERE/"run.py"),str(plan))


class Extension:
    def __init__(self):
        self.live=False
        self.last=max([q.read(p)["epoch"] for p in ROOT.glob("*/started.json")]+[0])

    def admit(self,mem,busy,free,minimum,cooldown,reserved):
        self.live=live_service()
        plan=pending()
        cooldown=max(cooldown,self.last+q.DELAY-time.time())
        start,reasons=decide(mem,busy,free,minimum,cooldown,reserved,self.live,plan is not None)
        if start:
            self.last=time.time()
            launch(plan)
            self.live=True
        return reasons

    def publish(self,*args):
        status=BASE_PUBLISH(*args)
        path=q.CONTROL/"progress.json"
        progress=q.read(path)
        if self.live:
            progress["active_count"]+=1
            progress["active"]["checker_v4"]="rechecking"
            progress["running_units"]["checker_v4"]=UNIT
            progress["status"]="running"
            progress["extra_gib"]=round(progress["extra_gib"]+q.reservations([], [UNIT]),3)
        progress["checker_v4"]={p.parent.name:q.read(p.parent/"progress.json")
            if (p.parent/"progress.json").exists() else {"stage":"pending"}
            for p in sorted(ROOT.glob("*/plan.json"))}
        q.write(path,progress)
        if self.live or pending():
            return "running"
        return status


if __name__=="__main__":
    with ExitStack() as stack:
        q.lock(stack,q.CONTROL/".lock")
        ext=Extension()
        q.admission=ext.admit
        q.publish=ext.publish
        q.coordinate(stack)
