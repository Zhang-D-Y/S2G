"""Per-partition EQY fallback under a single end-to-end wall clock."""
from pathlib import Path
import shutil
import tempfile
import time

import fifo
import formal
import repair
from coordinate import HERE, q


def dependencies(sample,cfg):
    return [*fifo.dependencies(sample,cfg), HERE/"fifo.py", HERE/"chain_make.py", Path("/usr/bin/make")]


def configuration(gold,gate,top,cfg,force=False):
    prep=formal.configuration(gold,gate,top,cfg).split("[strategy pdr]")[0]
    smt="use dummy" if force else "use sby\nengine smtbmc bitwuzla\ndepth 3\ntimeout 12"
    pins=""
    if top=="axis_fifo":
        pins="".join(f"pin axis_fifo.mem.{i}.0\n" for i in range(0,4096,100))
    return prep+f"[strategy smt]\n{smt}\n\n[strategy pdr]\nuse sby\nengine abc pdr\ntimeout 138\n{pins}"


def audit(detail):
    fallbacks=[]
    for name, states in detail.items():
        first=states.get("smt")
        final=states.get("pdr")
        if first in ("UNKNOWN","TIMEOUT") and final:
            fallbacks.append(name)
        if first in ("PASS","FAIL") and final is not None:
            q.require(final==first+" (cached)", "contradictory solver state")
        if final=="PASS":
            q.require(first in ("UNKNOWN","TIMEOUT") or (first is None and name.startswith("axis_fifo.mem.")),
                      "unaccounted PDR result")
    return fallbacks


def prove(gold,gate,top,cfg,dest,budget,force=False):
    script=dest/"proof.eqy"
    script.write_text(configuration(gold,gate,top,cfg,force))
    log=dest/"equivalence_proof.log"
    with tempfile.TemporaryDirectory(dir=dest) as temp:
        home=Path(temp)
        work=home/"eqy"
        shim=home/"make"
        shutil.copyfile(HERE/"chain_make.py",shim)
        shim.chmod(0o700)
        path=f"{home}:/usr/bin:/bin"
        cmd=["/usr/bin/env","PATH="+path,cfg["eqy"],"-k","-j","2","-d",work,script]
        job=repair.timed_eqy(cmd,dest,log,budget)
        result=fifo.classify(work,dest,job,"grouped_pdr")
        if job["solve_s"] is not None:
            q.require((work/"chains.mk").is_file(), "per-partition scheduler did not run")
            shutil.copyfile(work/"chains.mk",dest/"chains.mk")
        record=q.read(dest/"partitions.json")
        attempts=record["strategies"]
        fallback=audit(attempts)
        if top=="axis_fifo" and job["solve_s"] is not None:
            old=q.read(fifo.BASE/"partitions.json")["states"]
            q.require(set(attempts)==set(old) and result["memory_matches"]==40960,"partition coverage drift")
        dispatch=record["dispatch"]
        result.update(fallback_finished=fallback,
                      fallback_started=[p for engine,p in dispatch if engine=="pdr" and
                                        attempts[p].get("smt") in ("UNKNOWN","TIMEOUT")],
                      timeout_s=budget, strict_admission=False, reference_rtl_sha256=q.digest(gold),
                      verified_netlist_sha256=q.digest(gate))
        q.write(dest/"chain_result.json",result)
        return result


def controls(root):
    cfg=q.read(q.V3/"m10/graph_only/E005/smoke.json")
    for name in ("async","memory","bad_data","bad_reset","bad_clock","bad_addr","fallback","fallback_bad"):
        force=name.startswith("fallback")
        src=q.V3/"controls"/({"fallback":"memory","fallback_bad":"bad_addr"}.get(name,name))
        ram=force or name in ("memory","bad_addr")
        dest=root/"controls"/name
        dest.mkdir(parents=True)
        result=prove(src/"gold.v",src/"gate.v","top",dict(cfg,memory=ram,async_ff=not ram),dest,60,force)
        negative=name.startswith("bad_") or name=="fallback_bad"
        q.require(result["status"]==("PARTITION_FAILED" if negative else "PASS"),f"{name}: {result}")
        if force:
            q.require(len(result["fallback_finished"])==result["partitions"]>0,"fallback skipped")
        print(name,result["status"],result["engines"],flush=True)


def trial(sample,run,dest,top):
    cfg=q.read(sample/"smoke.json")
    old=q.read(fifo.BASE/"result.json")
    gold=sample/"generic.v"
    gate=run/"results/1_2_yosys.v"
    q.require(top=="axis_fifo" and old["source_run"]==run.name and
              q.digest(gold)==cfg["gold_sha256"]==old["reference_rtl_sha256"] and
              q.digest(gate)==old["verified_netlist_sha256"] and
              formal.configuration(gold,gate,top,cfg)==(fifo.BASE/"proof.eqy").read_text() and
              cfg["timeout_s"]==old["timeout_s"]==1800,"baseline mismatch")
    q.write(dest/"stage.json",dict(stage="EQY",start=time.time(),budget=1800))
    return prove(gold,gate,top,cfg,dest,1800)
