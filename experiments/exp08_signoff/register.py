"""Publish additional diagnostics atomically to the existing capped queue."""
import importlib
import sys
from pathlib import Path

import run
from coordinate import HERE, ROOT, q


def publish(label, kind, case):
    module = importlib.import_module(kind)
    sample = q.V3 / "m10/graph_only" / case
    cfg = q.read(sample/"smoke.json")
    files = [sample/"sample_receipt.json", sample/"smoke.json", q.V3/f"m10/receipts/{case}.json",
             *module.dependencies(sample, cfg)]
    if kind == "eco":
        files.append(module.checkpoint(sample, sample/"backend"/q.read(sample/"sample_receipt.json")["run_id"]))
    code = [Path(__file__).resolve(), HERE/"run.py", HERE/"coordinate.py", Path(q.__file__),
            Path(module.__file__), q.REPO/"src/cross_r2g/core/utils.py"]
    spec = dict(kind=kind, cases=[case], strict_admission=False,
                code={str(f):q.digest(f) for f in code}, inputs={str(f):q.digest(f) for f in files})
    dest = ROOT/label
    dest.mkdir()
    q.write(dest/"plan.json", spec)
    print(dest)


if __name__ == "__main__":
    if sys.argv[1:] == ["eco"]:
        publish("eco_v1", "eco", "E002")
    elif sys.argv[1:] == ["fifo"]:
        publish("fifo_v1", "fifo", "E005")
    else:
        raise SystemExit("choose eco or fifo")
