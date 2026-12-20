"""Replay original KLayout decks. A DEF-derived CDL stays diagnostic only."""
import json
import re
import tempfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path

from coordinate import HERE, q
from cross_r2g.core.utils import run_job, clean_tool_env

CONTROLS=("C02209","C03079")
SMALL=q.REPO/"data/raw/r2g_ng45_1000_v2/samples"
BASE=q.V3/"m10/graph_only/E005/reports"
DRC=q.read(BASE/"drc.json")
LVS=q.read(BASE/"lvs.json")
K=Path(DRC["timeout_evidence"]["command"][0])
ORD=K.parents[1]/"openroad/bin/openroad"
DECK=Path(DRC["deck_path"])
RULE=Path(LVS["rule_path"])
PDK=RULE.parents[1]
LIB=PDK/"cdl/NangateOpenCellLibrary.cdl"
LEFS=[PDK/"lef"/("NangateOpenCellLibrary."+name+".lef") for name in ("tech","macro.mod")]


def dependencies(sample,cfg):
    files=[HERE/"vias.py",DECK,RULE,LIB,*LEFS,K,K.with_suffix(".bin"),ORD,ORD.with_suffix(".bin"),
           sample/"reports/drc.json",sample/"reports/lvs.json",sample/"reports/drv_screen.json"]
    for cid in CONTROLS:
        files.extend([q.V3/f"checker/{cid}.json",SMALL/cid/"cutoff/generated/reports/lvs.json"])
    return files


def markers(path):
    report=ET.parse(path).getroot()
    q.require(report.tag=="report-database" and report.find("items") is not None
              and report.find("categories/category") is not None,"incomplete marker database")
    return sorted([i.findtext("category"),i.findtext("cell"),
                   sorted(v.text for v in i.findall("values/value"))]
                  for i in report.findall("items/item"))


def measure(folder,scratch,stage,cmd,budget,env=None):
    start=time.time()
    q.write(folder/"stage.json",dict(stage=stage,start=start,budget=budget))
    log=folder/(stage+".log")
    job=run_job(cmd,scratch,log,budget,env)
    q.write(folder/(stage+".json"),job)
    print(folder.name,stage,job["elapsed_s"],job["exit_code"],flush=True)
    return job,log


def reconstruct(folder,scratch,def_file):
    tcl=scratch/"read.tcl"
    tcl.write_text("".join(f"read_lef {{{p}}}\n" for p in LEFS)
                   +f"read_def {{{def_file}}}\nwrite_cdl -masters {{{LIB}}} extracted.cdl\n")
    job,log=measure(folder,scratch,"cdl",[ORD,"-no_init","-exit","-threads","2",tcl],300)
    q.require(job["exit_code"]==0 and "[ERROR" not in log.read_text(),"DEF reconstruction failed")
    text=(scratch/"extracted.cdl").read_text()
    q.require(re.search(r"(?im)^\s*x\S+\s+",text) and ".subckt" in text.lower(),"no CDL circuit")
    cdl=scratch/"concat.cdl"
    cdl.write_text(text+"\n"+LIB.read_text())
    return cdl


def check_lvs(folder,scratch,gds,cdl,name,budget):
    db=scratch/(name+".lvsdb")
    cmd=[K,"-b","-rd",f"in_gds={gds}","-rd",f"cdl_file={cdl}","-rd",f"report_file={db}",
         "-rd",f"target_netlist={scratch/name}.sp","-r",RULE]
    job,log=measure(folder,scratch,name,cmd,budget)
    text=log.read_text(errors="replace")
    status="timeout" if job["timed_out"] else "unverified"
    if (job["exit_code"]==0 and db.is_file() and db.stat().st_size and
            "LVS finished at" in text and "compare raised" not in text and "report_lvs failed" not in text):
        if "CONGRATULATIONS! Netlists match." in text and "ERROR :" not in text:
            status="match"
        elif "Netlists don't match" in text:
            status="mismatch"
    return dict(status=status,elapsed_s=job["elapsed_s"],cdl_sha256=q.digest(cdl),
                report_sha256=q.digest(db) if db.exists() else None)


def antenna_complete(text):
    # KLayout logs the first call twice when initializing connectivity.
    lines=set(re.findall(r'"antenna_check" in: FreePDK45\.lydrc:(\d+)',text))
    return len(lines)==10 and "Writing report database:" in text and "Total elapsed:" in text


def check_drc(folder,scratch,gds,budget):
    db=scratch/"result.lyrdb"
    cmd=[K,"-b","-rd",f"in_gds={gds}","-rd",f"input={gds}","-rd",f"report_file={db}",
         "-rd",f"report={db}","-r",DECK]
    job,log=measure(folder,scratch,"drc",cmd,budget)
    result=dict(status="timeout" if job["timed_out"] else "unverified",
                elapsed_s=job["elapsed_s"],violations=None)
    if job["exit_code"]==0 and db.is_file() and antenna_complete(log.read_text()):
        items=markers(db)
        result.update(status="markers" if items else "clean",violations=len(items),report_sha256=q.digest(db))
        q.write(folder/"markers.json",items)
    return result


def replay(folder,run,control=None):
    started=time.monotonic()
    src=run/"results/6_final.gds"
    design=run/"results/6_final.def"
    result=dict(gds_sha256=q.digest(src),def_sha256=q.digest(design),deck_sha256=q.digest(DECK),
                rule_sha256=q.digest(RULE),cdl_source="retained_def",strict_admission=False)
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        scratch=Path(tmp)
        gds=scratch/"expanded.gds"
        job,log=measure(folder,scratch,"prepare",[q.GRAPH_PYTHON,"-B",HERE/"vias.py",src,gds],600,
                        clean_tool_env({"PYTHONPATH":str(K.parent/"pymod")}))
        q.require(job["exit_code"]==0,"via expansion failed")
        geom=json.loads(log.read_text().strip().splitlines()[-1])
        q.require(geom["exact_compare"] and geom["via_instances"]>0,"unverified geometry")
        result.update(geometry=geom,expanded_sha256=q.digest(gds))
        result["drc"]=check_drc(folder,scratch,gds,180 if control else DRC["timeout_s"])
        q.write(folder/"partial.json",result)
        cdl=reconstruct(folder,scratch,design)
        result["lvs"]=check_lvs(folder,scratch,gds,cdl,"lvs",180 if control else LVS["timeout_s"])
        if control:
            expected=control["frozen"]["markers"]
            q.require(expected is not None and result["drc"]["violations"]==len(expected) and
                      q.read(folder/"markers.json")==expected,"changed DRC markers")
            q.require(result["lvs"]["status"]=="match","control LVS failed")
            if folder.name==CONTROLS[0]:
                # Remove a signal-bearing gate only in a disposable negative-control schematic.
                text,n=re.subn(r"(?im)^[ \t]*x\S+[ \t]+[^\n]*[ \t](?:NAND|NOR|XOR|AND|OR)\d+_X\d+[ \t]*$",
                               "",cdl.read_text(),count=1)
                q.require(n==1,"no logical gate to mutate")
                bad=scratch/"bad.cdl"
                bad.write_text(text)
                result["negative"]=check_lvs(folder,scratch,gds,bad,"negative",180)
                q.require(result["negative"]["status"]=="mismatch","negative LVS control was not rejected")
        q.require(q.digest(src)==result["gds_sha256"] and q.digest(gds)==result["expanded_sha256"],
                  "input changed during checks")
    result["wall_s"]=round(time.monotonic()-started,3)
    return result


def controls(root):
    for cid in CONTROLS:
        control=q.read(q.V3/f"checker/{cid}.json")
        lvs=q.read(SMALL/cid/"cutoff/generated/reports/lvs.json")
        run=SMALL/cid/"backend"/lvs["run_tag"]
        q.require(q.digest(run/"results/6_final.def")==lvs["provenance"]["def_sha256"] and
                  q.digest(run/"results/6_final.gds")==control["gds"]==lvs["gds_sha256"] and
                  q.digest(DECK)==control["frozen"]["deck"] and q.digest(RULE)==lvs["rule_sha256"]
                  and lvs["status"]=="clean","control binding failure")
        folder=root/"controls"/cid
        folder.mkdir(parents=True)
        q.write(folder/"result.json",replay(folder,run,control))


def trial(sample,run,dest,top):
    screen=q.read(sample/"reports/drv_screen.json")
    q.require(screen["decision"]=="run" and screen["run_tag"]==run.name,"DRV gate closed")
    for name,rule,key in [("drc",DECK,"deck_sha256"),("lvs",RULE,"rule_sha256")]:
        prev=q.read(sample/f"reports/{name}.json")
        q.require(prev["run_tag"]==run.name and prev["status"]=="timeout" and
                  prev[key]==q.digest(rule) and prev["gds_sha256"]==q.digest(run/"results/6_final.gds")
                  and prev["provenance"]["def_sha256"]==q.digest(run/"results/6_final.def"),
                  "mismatched layout inputs")
    return replay(dest,run)
