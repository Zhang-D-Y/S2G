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
            if plan["kind"] in ("formal","fifo_chain"):
                print(case,result["status"],result["states"],result["phases"])
                if plan["kind"]=="fifo_chain":
                    print("PDR fallbacks started / finished",len(result["fallback_started"]),
                          len(result["fallback_finished"]))
            elif plan["kind"]=="eco_batch":
                for cid, run in result["transfers"].items():
                    print(cid, run.get("blocked",""), {name:(a["status"],a.get("cap"))
                                                      for name,a in run["arms"].items()})
            elif plan["kind"] in ("fifo", "eco"):
                for name, arm in result["arms"].items():
                    print(case, name, arm if plan["kind"]=="eco" else
                          (arm["status"],arm["states"],arm["phases"]))
            else:
                print(case,result["drc"],result["lvs"],result["wall_s"])
                if plan["kind"]=="netprobe":
                    for mode in ("original","cut"):
                        r=result[mode]
                        print(mode,r.get("error") or (r["nets"], r["largest_by_contacts"][0]["contacts"]))
        elif (d/"stage.json").exists():
            if (d/"partial.json").exists() and plan["kind"] in ("fifo", "eco"):
                for key, r in q.read(d/"partial.json").items():
                    print(case, key, r.get("states", r))
            if plan["kind"]=="fifo_chain":
                for log in d.glob("equivalence_proof.log"):
                    lines=log.read_text(errors="replace").splitlines()
                    print("Dispatched",dict(Counter(l.split("Running strategy '")[1].split("'")[0]
                          for l in lines if "Running strategy '" in l)))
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
