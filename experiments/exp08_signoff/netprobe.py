"""Retain the frozen deck; profile diffusion sensitivity independently of signoff."""
import json
import re
import tempfile
import time
from pathlib import Path

import layout as base
from coordinate import HERE, q
from cross_r2g.core.utils import clean_tool_env

PROBE = HERE/"connectivity_probe.py"


def dependencies(sample, cfg):
    return [*base.dependencies(sample,cfg), HERE/"layout.py", PROBE]


def flat_deck(text):
    # Reload source layers after leaving tiled evaluation. The global checks still
    # see the entire chip, with the original diode expression and ten ratios.
    anchor = "deep\n# Antenna checks"
    assert text.count(anchor) == 1
    layers = re.findall(r"^\w+\s*= polygons\(\d+, 0\)$",text,re.M)
    if len(layers)!=29 or text.count("antenna_check(gate,")!=10:
        raise ValueError("unexpected antenna rules")
    return text.replace(anchor,"flat\n"+"\n".join(layers)+"\ngate = poly &amp; active\n# Antenna checks")


def check_drc(folder,tmp,gds,limit):
    deck=tmp/base.DECK.name
    deck.write_text(flat_deck(base.DECK.read_text()))
    db=tmp/"result.lyrdb"
    cmd=[base.K,"-b","-rd",f"in_gds={gds}","-rd",f"input={gds}",
         "-rd",f"report_file={db}","-rd",f"report={db}","-r",deck]
    job,log=base.measure(folder,tmp,"drc",cmd,limit)
    ok=job["exit_code"]==0 and db.is_file() and base.antenna_complete(log.read_text())
    result=dict(status="timeout" if job["timed_out"] else "unverified",elapsed_s=job["elapsed_s"],
                deck_sha256=q.digest(deck),violations=None)
    if ok:
        items=base.markers(db)
        q.write(folder/"markers.json",items)
        result.update(status="markers" if items else "clean",violations=len(items),report_sha256=q.digest(db))
    return result


def profile(folder,tmp,gds,mode,limit):
    cmd=[q.GRAPH_PYTHON,"-B",PROBE,mode,gds]
    if mode=="group":
        cmd.append(tmp/"grouped.gds")
    job,log=base.measure(folder,tmp,mode,cmd,limit,
                        clean_tool_env({"PYTHONPATH":str(base.K.parent/"pymod")}))
    if job["exit_code"]!=0:
        return dict(error="timeout" if job["timed_out"] else "tool_error")
    return json.loads(log.read_text().strip().splitlines()[-1])


def run_checks(folder,run,expected=None):
    started=time.monotonic()
    gds=run/"results/6_final.gds"
    design=run/"results/6_final.def"
    result=dict(gds_sha256=q.digest(gds),def_sha256=q.digest(design),strict_admission=False,
                rule_sha256=q.digest(base.RULE),reference_deck_sha256=q.digest(base.DECK),
                cdl_source="retained_def")
    small=expected is not None
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        tmp=Path(temp)
        for mode in ("original","cut"):
            result[mode]=profile(folder,tmp,gds,mode,120 if small else 900)
            q.write(folder/"partial.json",result)
        if small:
            q.require(result["original"]["contacts"]==result["cut"]["contacts"]>0,"contact inventory drift")
        result["drc"]=check_drc(folder,tmp,gds,180 if small else base.DRC["timeout_s"])
        q.write(folder/"partial.json",result)
        result["geometry"]=profile(folder,tmp,gds,"group",600)
        q.require(result["geometry"].get("exact_compare"),"grouped GDS differs")
        grouped=tmp/"grouped.gds"
        result["grouped_sha256"]=q.digest(grouped)
        cdl=base.reconstruct(folder,tmp,design)
        result["lvs"]=base.check_lvs(folder,tmp,grouped,cdl,"lvs",180 if small else base.LVS["timeout_s"])
        if small:
            result["markers_equal"]=(result["drc"]["violations"]==len(expected) and
                                     q.read(folder/"markers.json")==expected)
            if folder.name==base.CONTROLS[0]:
                text,n=re.subn(r"(?im)^[ \t]*x\S+[ \t]+[^\n]*[ \t](?:NAND|NOR|XOR|AND|OR)\d+_X\d+[ \t]*$",
                               "",cdl.read_text(),count=1)
                q.require(n==1,"no gate to mutate")
                bad=tmp/"negative.cdl"
                bad.write_text(text)
                result["negative"]=base.check_lvs(folder,tmp,grouped,bad,"negative",180)
        q.require(result["gds_sha256"]==q.digest(gds) and result["def_sha256"]==q.digest(design),
                  "parent changed")
    result["wall_s"]=round(time.monotonic()-started,3)
    return result


def controls(root):
    for cid in base.CONTROLS:
        control=q.read(q.V3/f"checker/{cid}.json")
        old=q.read(base.SMALL/cid/"cutoff/generated/reports/lvs.json")
        run=base.SMALL/cid/"backend"/old["run_tag"]
        q.require(q.digest(run/"results/6_final.def")==old["provenance"]["def_sha256"] and
                  q.digest(run/"results/6_final.gds")==old["gds_sha256"]==control["gds"] and
                  q.digest(base.DECK)==control["frozen"]["deck"] and old["status"]=="clean" and
                  q.digest(base.RULE)==old["rule_sha256"],"reference mismatch")
        folder=root/"controls"/cid
        folder.mkdir(parents=True)
        r=run_checks(folder,run,control["frozen"]["markers"])
        q.write(folder/"result.json",r)
        q.require(r["markers_equal"] and r["lvs"]["status"]=="match","positive control mismatch")
        if cid==base.CONTROLS[0]:
            q.require(r["negative"]["status"]=="mismatch","bad CDL escaped")


def trial(sample,run,dest,top):
    screen=q.read(sample/"reports/drv_screen.json")
    q.require(screen["decision"]=="run" and screen["run_tag"]==run.name,"DRV gate closed")
    for name,rule,key in [("drc",base.DECK,"deck_sha256"),("lvs",base.RULE,"rule_sha256")]:
        prev=q.read(sample/f"reports/{name}.json")
        q.require(prev["run_tag"]==run.name and prev["status"]=="timeout" and
                  prev[key]==q.digest(rule) and prev["gds_sha256"]==q.digest(run/"results/6_final.gds")
                  and prev["provenance"]["def_sha256"]==q.digest(run/"results/6_final.def"),
                  "mismatched layout inputs")
    return run_checks(dest,run)
