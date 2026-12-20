"""Drain just the predecessor dispatcher, then restart it with two slots reserved during the pilot."""
import fcntl
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[1]
ROOT=Path(sys.argv[1]).resolve()
V2=REPO/"runs/r2g_ng45_large_v2_strict_retry_v2_8w"
sys.path.insert(0,str(REPO/"src"))
from cross_r2g.core.utils import read_json,require,verify_manifest,write_json


def handoff():
    conf=read_json(V2/"plan.json")
    verify_manifest(conf["frozen_files"])
    parent=Path(conf["handoff"]["parent"])
    state=read_json(V2/"progress.json")
    pid=state["pid"]
    require(pid==2931221 and state["status"]=="running" and state["max_workers"]==8,"scheduler changed")
    require((Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")[1]==os.fsencode(V2/"resume.py")),
            "scheduler identity changed")
    require((Path(f"/proc/{pid}/wchan").read_text().startswith("futex")) and
            time.time()-state["updated_epoch"]<8, "wait for a fresh dispatcher heartbeat")
    draining={cid:str((parent if cid in state["inherited_active"] else V2)/"receipts"/f"{cid}.json")
              for cid in state["active"]}
    require(len(draining)==8 and not any(Path(p).exists() for p in draining.values()),"jobs changed")
    saved=dict(draining=draining,pid=pid,heartbeat=state["updated_epoch"])
    # Only the Python main thread receives KeyboardInterrupt. Its executor context
    # waits for every worker. No signal goes to a process group or an EDA worker.
    os.kill(pid,signal.SIGINT)
    time.sleep(15)
    require(read_json(V2/"progress.json")["updated_epoch"]==saved["heartbeat"],"scheduler still dispatching")
    write_json(ROOT/"slots.json",saved)


def main():
    verify_manifest(read_json(ROOT/"plan.json")["frozen_files"])
    if not (ROOT/"slots.json").exists():
        while time.time()-read_json(V2/"progress.json")["updated_epoch"]>3:
            time.sleep(0.5)
        handoff()
    pilot=subprocess.Popen([sys.executable,HERE/"pilot.py",ROOT],cwd=REPO)
    # The predecessor holds this lock until its executor has joined all workers.
    with (V2/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        # Use the same frozen scheduler and job executor. The only change is
        # reserving capacity until all six pilot attempts have receipts.
        src=(V2/"resume.py").read_text()
        token="len(busy) >= cap:"
        require(src.count(token)==1,"unexpected scheduling loop")
        def reserve():
            return 2 if pilot.poll() is None else 0
        ns=dict(__name__="shared_admission",__file__=str(V2/"resume.py"),reserved_slots=reserve)
        exec(compile(src.replace(token,"len(busy) >= cap - reserved_slots():"),str(V2/"resume.py"),"exec"),ns)
        ns["main"]()
    sys.exit(pilot.wait())


if __name__=="__main__":
    with (ROOT/".handoff.lock").open("a") as fd:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
