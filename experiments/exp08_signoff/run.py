"""Isolated post-run checker trials. No writes to a parent sample or gate."""
import re
import sys
import time
from pathlib import Path

from coordinate import HERE, ROOT, q

sys.path[:0]=[str(q.REPO/"src"),str(q.REPO/"scripts"),str(HERE.parent/"exp06_ng45_repair")]


def record(root,stage,**data):
    q.write(root/"progress.json",dict(stage=stage,updated=time.time(),**data))
    print(stage,data,flush=True)


def freeze(label,kind,cases):
    q.require(re.fullmatch("[a-z0-9_-]+",label) and kind in ("formal","layout"),"invalid plan")
    q.require(cases and len(set(cases))==len(cases) and set(cases)<={"E005","E004","E002"},"bad cases")
    root=ROOT/label
    module=__import__(kind)
    code=[Path(__file__),HERE/"coordinate.py",Path(module.__file__),Path(q.__file__),
          q.REPO/"src/cross_r2g/core/utils.py"]
    if kind=="formal":
        code.extend([HERE.parent/"exp06_ng45_repair/repair.py",q.REPO/"scripts/reprove_training_signoff.py"])
    inputs={}
    for case in cases:
        sample=q.V3/"m10/graph_only"/case
        cfg=q.read(sample/"smoke.json")
        files=[sample/"sample_receipt.json",sample/"smoke.json",q.V3/f"m10/receipts/{case}.json",
               *module.dependencies(sample,cfg)]
        inputs.update({str(f):q.digest(f) for f in files})
    root.mkdir(parents=True)
    q.write(root/"plan.json",dict(kind=kind,cases=cases,inputs=inputs,
            code={str(f):q.digest(f) for f in code},strict_admission=False))


def run(plan):
    root=plan.parent
    q.require(q.digest(plan)==q.read(root/"started.json")["plan_sha256"],"plan drift")
    spec=q.read(plan)
    q.verify(spec["code"])
    q.verify(spec["inputs"])
    module=__import__(spec["kind"])
    record(root,"controls")
    module.controls(root)
    for case in spec["cases"]:
        q.verify(spec["code"])
        q.verify(spec["inputs"])
        sample=q.V3/"m10/graph_only"/case
        raw=q.read(sample/"sample_receipt.json")
        q.require(raw["case"]["id"]==case and str(sample)==q.read(q.V3/f"m10/receipts/{case}.json")["sample"],
                  "wrong parent")
        run=sample/"backend"/raw["run_id"]
        for filename in ("1_2_yosys.v","6_final.gds","6_final.def"):
            f=run/"results"/filename
            q.require(q.digest(f)==raw["artifacts_sha256"][str(f.relative_to(sample))],"artifact drift")
        dest=root/case
        dest.mkdir()
        record(root,spec["kind"],case=case)
        result=module.trial(sample,run,dest,raw["case"]["top"])
        q.verify(spec["code"])
        q.verify(spec["inputs"])
        q.write(dest/"result.json",dict(result,source_run=run.name,strict_admission=False))
    record(root,"complete",cases=spec["cases"])


if __name__=="__main__":
    if sys.argv[1]=="freeze":
        freeze(sys.argv[2],sys.argv[3],sys.argv[4:])
    else:
        path=Path(sys.argv[1])
        try:
            run(path)
        except Exception as e:
            record(path.parent,"error",error=str(e)[:400])
            raise
