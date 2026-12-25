"""Freeze diagnostics in new directories without changing a registered input."""
import importlib
from pathlib import Path
import sys

import run
from coordinate import HERE, ROOT, q

TRIALS = {
    "netprobe": ("a_netprobe_v2", ["E005", "E004"]),
    "fifo_chain": ("b_fifo_chain_v2", ["E005"]),
    "eco_batch": ("c_eco_batch_v2", ["E002"]),
}


def publish(kind):
    label, cases = TRIALS[kind]
    dest = ROOT/label
    mod = importlib.import_module(kind)
    inputs = set()
    for case in cases:
        src = q.V3/"m10/graph_only"/case
        receipt = q.read(src/"sample_receipt.json")
        q.require(receipt["case"]["id"] == case, "sample mismatch")
        inputs.update([src/"sample_receipt.json", src/"smoke.json", q.V3/f"m10/receipts/{case}.json",
                       *mod.dependencies(src, q.read(src/"smoke.json"))])
    code = [Path(__file__).resolve(), HERE/"run.py", HERE/"coordinate.py", Path(q.__file__),
            Path(mod.__file__), q.REPO/"src/cross_r2g/core/utils.py"]
    plan = dict(kind=kind, cases=cases, strict_admission=False,
                code={str(f):q.digest(f) for f in code}, inputs={str(f):q.digest(f) for f in sorted(inputs)})
    dest.mkdir()
    q.write(dest/"plan.json", plan)
    print(dest)


if __name__=="__main__":
    publish(sys.argv[1])
