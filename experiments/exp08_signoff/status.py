"""Read-only live diagnostics for V4. Never infer a pass from partial progress."""
from collections import Counter
from pathlib import Path
from time import time
from coordinate import ROOT,q


def status(root):
    plan=q.read(root/"plan.json")
    state=q.read(root/"progress.json") if (root/"progress.json").exists() else {}
    print(root.name, state.get("stage","queued"),state.get("case",""),state.get("error",""))
    for case in plan["cases"]:
        d=root/case
        if (d/"result.json").exists():
            result=q.read(d/"result.json")
            if plan["kind"]=="formal":
                print(case,result["status"],result["states"],result["phases"])
            else:
                print(case,result["drc"],result["lvs"],result["wall_s"])
        elif (d/"stage.json").exists():
            s=q.read(d/"stage.json")
            print(case,s["stage"],round(time()-s["start"]),"of",s["budget"],"seconds")
        elif d.exists() and plan["kind"]=="formal":
            for work in d.glob("tmp*/eqy"):
                parts=len(list(work.glob("partitions/*.json")))
                states=Counter()
                for f in work.glob("strategies/*/pdr/status"):
                    states[f.read_text().strip()]+=1
                ids=work/"matched.ids"
                n=sum("mem[" in line for line in ids.open()) if ids.exists() else None
                print(case, "RAM matches", n, "partitions written",parts,
                      "intermediate solver statuses",dict(states))


if __name__=="__main__":
    p=q.read(q.CONTROL/"progress.json")
    print("Queue heartbeat age",round(time()-p["updated_epoch"]),"seconds",p["active"])
    for f in sorted(ROOT.glob("*/plan.json")):
        try:
            status(f.parent)
        except FileNotFoundError:
            print(f.parent.name, "files changed while reading")
