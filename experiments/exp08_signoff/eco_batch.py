"""Transfer the E002 local actions to independent, receipt-bound NG45 designs."""
import gzip
import re
import shutil
import tempfile
import time
from pathlib import Path

import eco
from coordinate import HERE, ROOT, q
from cross_r2g.core.utils import clean_tool_env, run_job

CASES = ("C00399", "C01162")
EDIT = HERE/"local_edit.tcl"
REFERENCE = ROOT/"eco_v1/E002/result.json"
BUDGET = 10800


def parent(cid):
    sample = q.V2/"graph_only"/cid
    doc = q.read(sample/"sample_receipt.json")
    receipt = q.read(q.V2/f"receipts/{cid}.json")
    q.require(doc["case"]["id"] == cid and receipt["sample"] == str(sample) and
              receipt["status"] == "graph_only", "unexpected transfer source")
    return sample, sample/"backend"/doc["run_id"], doc


def dependencies(sample,cfg):
    files = [*eco.dependencies(sample,cfg), HERE/"eco.py", EDIT, REFERENCE]
    for cid in CASES:
        s,run,_ = parent(cid)
        files.extend([q.V2/f"receipts/{cid}.json",s/"sample_receipt.json",s/"reports/ppa.json",
                      s/"reports/route.json",s/"constraints/constraint.sdc",s/"constraints/config.mk",
                      run/"results/5_1_grt.odb.gz",run/"logs/5_2_route.log"])
    return files


def script():
    # Reuse precisely the original routing, antenna repair and RC extraction.
    base = eco.TCL.read_text()
    prefix, rest = base.split("set driver [$block findInst _111032_]")
    suffix = rest[rest.index("proc route_once"):]
    q.require(suffix.count("report_net -digits 5 _028263_")==1, "unexpected base replay")
    return prefix+EDIT.read_text()+suffix.replace("report_net -digits 5 _028263_",
        'if {$arm eq "control"} {snapshot_drivers}')


def library():
    cells = {}
    for block in eco.LIB.read_text().split("\n  cell (")[1:]:
        name = block.split(")",1)[0]
        if not re.fullmatch(r"(?:BUF|CLKBUF|INV|N?AND\d|N?OR\d|X[N]?OR\d|AOI\d+|OAI\d+|MUX2)_X\d+",name):
            continue
        pins = re.findall(r"\n\s*pin\s*\((\w+)\)\s*\{\s*direction\s*:\s*(input|output);",block)
        cap = re.search(r"max_capacitance\s*:\s*([\d.]+)",block)
        if cap and pins and sum(d=="output" for p,d in pins)==1 and any(d=="input" for p,d in pins):
            cells[name] = (float(cap[1]),sorted(pins))
    return cells


def choose(rows,cells,arm):
    loads = {}
    for row in rows.splitlines():
        inst,pin,master,load,net,sinks = row.split(maxsplit=5)
        loads[master] = max(loads.get(master,0),float(load))
    mapping = {}
    for old,load in loads.items():
        if arm=="upsize" and old not in cells:
            return {}
        family,drive = old.rsplit("_X",1) if arm=="upsize" else ("", "0")
        def eligible(new):
            if arm=="split":
                return new.startswith("BUF_X")
            return (old in cells and new.startswith(family+"_X") and
                    int(new.rsplit("_X",1)[1])>int(drive) and cells[new][1]==cells[old][1])
        options=[(cap,n) for n,(cap,_) in cells.items() if eligible(n) and cap>=load*1.10]
        if not options:
            return {}
        mapping[old]=min(options)[1]
    return mapping


def cell_proof(folder,arm,mapping,cells):
    # Prove every distinct transfer using this Liberty, including BUF identity.
    code=[]
    for i,(old,new) in enumerate(mapping.items()):
        pins=cells[new][1]
        inputs=[p for p,d in pins if d=="input"]
        out=next(p for p,d in pins if d=="output")
        args=",".join(f".{p}({p})" for p in inputs)
        code.append(f"module m{i}(input {','.join(inputs)},output bad);wire a0,b0;")
        if arm=="split":
            q.require(inputs==["A"] and out=="Z","unexpected buffer ports")
            code.append("assign a0=A;")
        else:
            code.append(f"{old} a({args},.{out}(a0));")
        code.append(f"{new} b({args},.{out}(b0));assign bad=a0!=b0;endmodule")
    src=folder/f"{arm}.v"
    src.write_text("\n".join(code)+"\n")
    for i in range(len(mapping)):
        log=folder/f"{arm}_{i}.sat.log"
        cmd=f'read_liberty -ignore_miss_func "{eco.LIB}"; read_verilog {src.name}; prep -top m{i} -flatten; check -assert; sat -verify -prove bad 0'
        job=run_job([eco.YOSYS,"-p",cmd],folder,log,60)
        q.require(job["exit_code"]==0 and "no model found: SUCCESS" in log.read_text(),"cell proof failed")


def replay(s,top,odb,folder,arm,mapping,drivers,probe=False):
    count=len(drivers.splitlines())
    env=clean_tool_env(dict(ECO_LIB=str(eco.LIB),ECO_PDK=str(eco.PDK),
          ECO_SDC=str(s/"constraints/constraint.sdc"),ECO_ARM=arm,ECO_PROBE=str(int(probe)),
          ECO_TOP=top,ECO_MAP=" ".join(f"{a} {b}" for a,b in mapping.items()),ECO_COUNT=str(count)))
    log=folder/(arm+".log")
    with tempfile.TemporaryDirectory(dir=folder) as td:
        tmp=Path(td)
        with gzip.open(odb,"rb") as src,(tmp/"parent.odb").open("wb") as dst:
            shutil.copyfileobj(src,dst)
        route=q.read(s/"reports/route.json")
        q.require(q.digest(tmp/"parent.odb")==route["grt_odb_sha256"],"checkpoint changed")
        (tmp/"drivers.txt").write_text(drivers)
        (tmp/"run.tcl").write_text(script())
        job=run_job([eco.ORD,"-no_init","-exit","-threads","2" if probe else "8",tmp/"run.tcl"],
                    tmp,log,120 if probe else BUDGET,env)
        q.write(folder/(arm+".job.json"),job)
        if job["exit_code"]!=0:
            return dict(status="timeout" if job["timed_out"] else "tool_error",wall_s=job["elapsed_s"])
        text=log.read_text(errors="replace")
        q.require(f"ECO_READY {arm} " in text and len(re.findall(r"^EDIT ",text,re.M))==count,"edit drift")
        if probe:
            return dict(status="probe_only")
        metrics=eco.parse(text,arm)
        metrics["physical_screen_clean"]=(all(metrics[k]==0 for k in ("drt","antenna","cap","slew","fanout"))
                                          and min(metrics["setup_ns"],metrics["hold_ns"])>=0)
        if arm=="control":
            shutil.copyfile(tmp/"drivers.txt",folder/"drivers.txt")
            shutil.copyfile(tmp/"caps.rpt",folder/"control.rpt")
        q.require((tmp/"post.spef").stat().st_size>0 and (tmp/"route.drc").is_file(),"missing reports")
        return dict(metrics,status="measured",mapping=mapping,wall_s=job["elapsed_s"],
                    spef_sha256=q.digest(tmp/"post.spef"),log_sha256=q.digest(log))


def controls(root):
    eco.controls(root)
    cells=library()
    for arm in ("upsize","split"):
        mapping=choose("_111032_ ZN AOI221_X2 28.93601 n {a/A b/A}",cells,arm)
        q.require(mapping and (arm=="split" or mapping["AOI221_X2"]=="AOI221_X4"),"anchor selection drift")
        cell_proof(root/"controls",arm,mapping,cells)


def transfer(cid,dest):
    s,run,doc=parent(cid)
    folder=dest/cid
    folder.mkdir()
    odb=run/"results/5_1_grt.odb.gz"
    route=q.read(s/"reports/route.json")
    timing=q.read(s/"reports/ppa.json")["summary"]["timing"]
    for path in (odb,s/"constraints/constraint.sdc",s/"constraints/config.mk",run/"logs/5_2_route.log",
                 s/"reports/route.json",s/"reports/ppa.json"):
        q.require(q.digest(path)==doc["artifacts_sha256"][str(path.relative_to(s))],"receipt mismatch")
    q.require(route["run_tag"]==run.name and route["status"]=="clean" and
              timing["max_cap_violations"]==2 and min(timing["setup_wns"],timing["hold_wns"])>0 and
              "-or_seed 17 -droute_end_iter 64" in (run/"logs/5_2_route.log").read_text(),"parent drift")
    cells=library()
    drivers=""
    result=dict(case_id=cid,top=doc["case"]["top"],source_run=run.name,strict_admission=False,
                source_sha256=q.digest(odb), historical=timing, arms={})
    for arm in ("control","upsize","split"):
        q.write(dest/"stage.json",dict(stage=cid+" "+arm,start=time.time(),budget=BUDGET))
        mapping={}
        if arm!="control":
            mapping=choose(drivers,cells,arm)
            if not mapping:
                result["arms"][arm]=dict(status="no_legal_cell")
                continue
            cell_proof(folder,arm,mapping,cells)
        metrics=replay(s,result["top"],odb,folder,arm,mapping,drivers)
        result["arms"][arm]=metrics
        q.write(folder/"partial.json",result)
        if arm=="control":
            if metrics["status"]!="measured" or metrics["cap"]!=2 or metrics["drt"]!=0:
                result["blocked"]="historical cap or route not reproduced"
                break
            drivers=(folder/"drivers.txt").read_text()
            q.require(len(drivers.splitlines())==2,"incomplete driver list")
    q.write(folder/"result.json",result)
    return result


def trial(sample,run,dest,top):
    anchor=q.read(REFERENCE)
    q.require(anchor["source_run"]==run.name and top=="bgm" and
              [anchor["arms"][a]["cap"] for a in eco.ARMS]==[1,0,0],"anchor mismatch")
    results={}
    for cid in CASES:
        try:
            results[cid]=transfer(cid,dest)
        except (OSError,RuntimeError,ValueError) as exc:
            results[cid]=dict(case_id=cid,status="diagnostic_error",error=str(exc)[:300],strict_admission=False)
            print(cid,results[cid],flush=True)
        q.write(dest/"partial.json",results)
    q.require(all("error" not in r for r in results.values()), "see partial.json for diagnostic errors")
    return dict(anchor="E002",transfers=results)
