"""Release clean pages of closed NG45 outputs only while this queue is live."""
import json
import os
from pathlib import Path
import stat
import subprocess
import time

from coordinate import q

MIN_AGE = 1800
MIN_BYTES = 262144


def opened_paths():
    opened = set()
    prefix = str(q.REPO)+"/"
    # Inspect only the queue's services. An inaccessible worker must block trimming.
    base = q.ACCOUNT/f"user@{os.getuid()}.service/app.slice"
    workers = {pid for f in base.glob("crossr2g-*.service/cgroup.procs")
               for pid in f.read_text().splitlines()}
    if not workers or "0" in workers:
        raise RuntimeError("cannot inspect the queue's processes")
    for pid in workers:
        proc = Path("/proc")/pid
        try:
            if proc.stat().st_uid != os.getuid():
                raise RuntimeError("foreign worker")
            for fd in (proc/"fd").iterdir():
                try:
                    name = os.readlink(fd)
                except FileNotFoundError:
                    continue
                if name.startswith(prefix):
                    opened.add(Path(name))
            for line in (proc/"maps").read_text().splitlines():
                if prefix in line:
                    opened.add(Path(line.split(None, 5)[-1]))
        except (FileNotFoundError, ProcessLookupError):
            continue
    return opened


def eligible(folder, extensions, cutoff):
    for path in folder.rglob("*"):
        if path.suffix not in extensions:
            continue
        try:
            info = path.lstat()
            if (stat.S_ISREG(info.st_mode) and info.st_uid == os.getuid() and
                    info.st_size >= MIN_BYTES and info.st_mtime < cutoff and
                    info.st_nlink == 1 and path.resolve() == path):
                yield path, info
        except FileNotFoundError:
            continue


def candidates(progress):
    cutoff = time.time()-MIN_AGE
    for r in (q.V2/"receipts").glob("*.json"):
        sample = q.V2/"graph_only"/r.stem
        doc = q.read(r)
        if (doc.get("sample")==str(sample) and doc.get("status")=="graph_only"
                and r.stat().st_mtime < cutoff and (sample/"sample_receipt.json").is_file()):
            yield from eligible(sample, {".pt",".v",".gz",".spef",".def",".gds"}, cutoff)
    for cid,stage in progress["active"].items():
        if stage not in ("post_route_checks","equivalence","proof_finished"):
            continue
        work = q.V2/"work"/cid
        if not (work/"reports/rcx.json").is_file() or not (work/"reports/ppa.json").is_file():
            continue
        for d in [work/"orfs/results",work/"rcx",*work.glob("backend/RUN_*/results")]:
            yield from eligible(d, {".def",".odb",".spef"}, cutoff)


def resident(files):
    for offset in range(0,len(files),96):
        names = files[offset:offset+96]
        output = subprocess.check_output(["/usr/bin/fincore","-bnr","-o","RES",*names],text=True)
        sizes = list(map(int,output.split()))
        if len(sizes)!=len(names):
            raise RuntimeError("incomplete cache measurement")
        yield from zip(names,sizes)


def trim(progress):
    if not Path("/proc",str(progress["pid"])).is_dir():
        raise RuntimeError("queue not visible in this PID namespace")
    files = dict(candidates(progress))
    cached = {p:n for p,n in resident(list(files)) if n}
    opened = opened_paths()
    selected = []
    for path in cached:
        if path in opened:
            continue
        try:
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
        except FileNotFoundError:
            continue
        try:
            old, now = files[path], os.fstat(fd)
            if ((old.st_dev,old.st_ino,old.st_mtime_ns,old.st_size) !=
                    (now.st_dev,now.st_ino,now.st_mtime_ns,now.st_size)):
                continue
            os.posix_fadvise(fd,0,0,os.POSIX_FADV_DONTNEED)
            selected.append(path)
        finally:
            os.close(fd)
    return dict(files=len(selected), before_bytes=sum(cached[p] for p in selected),
                after_bytes=sum(n for _,n in resident(selected)))


def main():
    while True:
        state = q.read(q.CONTROL/"progress.json")
        if state["status"] not in ("running","waiting") or time.time()-state["updated_epoch"] > 120:
            return
        if "memory_reserve" in state["admission_blockers"] or state["memory"]["current_gib"]>=65:
            try:
                print(json.dumps(dict(epoch=time.time(),**trim(state))),flush=True)
            except (OSError, RuntimeError, subprocess.CalledProcessError) as error:
                print("Skipped cache pass",str(error)[:200],flush=True)
        time.sleep(900)


if __name__=="__main__":
    main()
