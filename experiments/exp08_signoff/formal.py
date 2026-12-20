"""EQY trials with bit-level correspondence and bounded groups of RAM words."""
import re
import tempfile
from collections import Counter
from pathlib import Path

import repair
from coordinate import q


def dependencies(sample,cfg):
    eqy=Path(cfg["eqy"])
    return [eqy,eqy.parent.parent/"libexec/eqy",eqy.parent/"yosys",Path(cfg["liberty"]),
            sample/"generic.v",sample/"reports/equivalence_proof.json", *sorted((q.V3/"controls").glob("*/*.v"))]


def configuration(gold,mapped,top,cfg):
    base=repair.configuration(gold,mapped,Path(cfg["liberty"]),top,cfg["memory"],cfg["async_ff"])
    prep=base.split("[strategy pdr]")[0]
    # Mapped bus bits are scalar escaped identifiers. Do not split interface ports.
    prep=prep.replace("memory_map\nclk2fflogic","memory_map\nsplitnets\nclk2fflogic")
    # Avoid correspondence on synthesis-generated temporary names in submodules.
    groups=[r"[match *]","nodefault",r"gold-nomatch /.*\._[0-9]+_(\[.*\])?/",r"gate-nomatch /.*\._[0-9]+_(\[.*\])?/",
            "gold-match *", "", "[collect *]"]
    if top in ("axis_fifo","axis_async_fifo_adapter"):
        # Both frozen FIFOs have 4096 words of 10 bits. Each group must be proved.
        for i in range(41):
            pat=r"[0-9]{1,2}" if i==0 else str(i)+r"[0-9]{2}"
            groups.append(r"group /.*mem\["+pat+r"\]\[[0-9]+\]/")
    return prep+"\n".join(groups)+"\n\n[strategy pdr]\nuse sby\nengine abc pdr\ntimeout 150\n"


def classify(work,log,job,dest):
    parts={p.stem for p in (work/"partitions").glob("*.json")}
    plist=work/"partition.list"
    size=len(plist.read_text().splitlines()) if plist.exists() else 0
    text=log.read_text(errors="replace")
    summary=set(re.findall(r"Successfully proved equivalence of partition (\S+)",text))
    states={}
    examples={}
    for part in sorted(parts):
        d=work/"strategies"/part/"pdr"
        s=(d/"status").read_text().strip() if (d/"status").exists() else "INCOMPLETE"
        states[part]=s
        detail=d/part/"logfile.txt"
        if s!="PASS" and s not in examples and detail.exists():
            with detail.open("rb") as fp:
                fp.seek(max(0,detail.stat().st_size-4096))
                examples[s]=dict(partition=part,tail=fp.read().decode(errors="replace"))
    counts=Counter(states.values())
    passed=(not job["timed_out"] and job["exit_code"]==0 and (work/"PASS").exists()
            and job["solve_s"] is not None and size==len(parts)==counts["PASS"]>0 and summary==parts
            and "Successfully proved designs equivalent" in text)
    if passed:
        status="PASS"
    elif job["timed_out"]:
        status="SETUP_TIMEOUT" if job["solve_s"] is None else "SOLVE_TIMEOUT"
    elif counts["ERROR"] or (work/"ERROR").exists():
        status="TOOL_ERROR"
    elif counts["FAIL"]:
        status="PARTITION_FAILED"
    elif counts["TIMEOUT"]:
        status="PARTITION_TIMEOUT"
    else:
        status="UNPROVEN"
    ids=work/"matched.ids"
    matched=sum("mem[" in s for s in ids.read_text().splitlines()) if ids.exists() else 0
    q.write(dest/"partitions.json",dict(states=states,examples=examples))
    return dict(proven=passed,status=status,phases=job,partitions=size,states=dict(counts),
                partitions_proved=counts["PASS"],summary_proved=len(summary),memory_matches=matched,
                proof_artifact_sha256=q.digest(log))


def prove(gold,mapped,top,cfg,dest,budget):
    script=dest/"proof.eqy"
    script.write_text(configuration(gold,mapped,top,cfg))
    log=dest/"equivalence_proof.log"
    with tempfile.TemporaryDirectory(dir=dest) as scratch:
        work=Path(scratch)/"eqy"
        job=repair.timed_eqy([cfg["eqy"],"-k","-j","2","-d",work,script],dest,log,budget)
        result=classify(work,log,job,dest)
        for p in work.glob("*.log"):
            with p.open("rb") as fp:
                fp.seek(max(0,p.stat().st_size-4096))
                (dest/(p.name+".tail")).write_bytes(fp.read())
    return dict(result,config_sha256=q.digest(script),reference_rtl_sha256=q.digest(gold),
                verified_netlist_sha256=q.digest(mapped),timeout_s=budget)


def controls(root):
    cfg=q.read(q.V3/"m10/graph_only/E005/smoke.json")
    for name in ("async","memory","bad_data","bad_reset","bad_clock","bad_addr"):
        src=q.V3/"controls"/name
        d=root/"controls"/name
        d.mkdir(parents=True)
        ram=name in ("memory","bad_addr")
        a=prove(src/"gold.v",src/"gate.v","top",dict(cfg,memory=ram,async_ff=not ram),d,45)
        q.write(d/"result.json",a)
        q.require(a["status"]==("PARTITION_FAILED" if name.startswith("bad") else "PASS"),name+str(a))


def trial(sample,run,dest,top):
    cfg=q.read(sample/"smoke.json")
    gold=sample/"generic.v"
    gate=run/"results/1_2_yosys.v"
    prev=q.read(sample/"reports/equivalence_proof.json")
    q.require(q.digest(gold)==cfg["gold_sha256"]==prev["reference_rtl_sha256"] and
              q.digest(gate)==prev["verified_netlist_sha256"] and
              q.digest(Path(cfg["liberty"]))==prev["liberty_sha256"],"proof binding mismatch")
    return prove(gold,gate,top,cfg,dest,cfg["timeout_s"])
