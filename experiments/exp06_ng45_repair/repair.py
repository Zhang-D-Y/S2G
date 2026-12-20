"""Isolated Nangate45 pilot hooks. No changes to the frozen production harness."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import re
import signal
import subprocess
import tempfile
import time

from cross_r2g.core.utils import clean_tool_env, read_json, require, sha256_file, write_json
from reprove_training_signoff import eqy_config


def screen(run, ppa, rcx):
    """Require positive final, same-run evidence for both DRV counters."""
    timing = ppa.get("summary", {}).get("timing", {})
    counts = [timing.get(k) for k in ("max_cap_violations", "max_slew_violations")]
    final = run / "reports_orfs/6_finish.rpt"
    spef = run / "results/6_final.spef"
    if (ppa.get("run_dir") != str(run) or ppa.get("orfs_status") != "complete"
            or ppa.get("orfs_last_stage") != "finish"
            or not all(type(n) is int and n >= 0 for n in counts)
            or not final.is_file() or not spef.is_file() or not spef.stat().st_size
            or rcx.get("status") != "complete"
            or rcx.get("execution", {}).get("spef_sha256") != sha256_file(spef)):
        return "unverified"
    report = final.read_text(errors="replace")
    for kind, count in zip(("cap", "slew"), counts):
        values = re.findall(rf"^max {kind} violation count\s+(\d+)\s*$", report, re.M)
        if not values or any(int(v) != count for v in values):
            return "unverified"
    return "defer_drv" if sum(counts) else "run"


def dispatch(project, run, drc, lvs):
    reports = project / "reports"
    ppa = read_json(reports / "ppa.json")
    rcx = reports / "rcx.json"
    decision = screen(run, ppa, read_json(rcx) if rcx.is_file() else {})
    record = dict(run_tag=run.name, decision=decision, timing=ppa.get("summary", {}).get("timing"))
    write_json(reports / "drv_screen.json", record)
    if decision != "run":
        for name in ("drc", "lvs"):
            write_json(reports / f"{name}.json", dict(status="unmeasured", reason=decision, run_tag=run.name))
        return
    # Both consumers use the same immutable layout, separate scratch and reports.
    def measure(name, fn):
        start = time.monotonic()
        try:
            fn()
        finally:
            write_json(reports / f"{name}_cost.json", dict(run_tag=run.name, elapsed_s=time.monotonic()-start))
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(measure, name, fn) for name, fn in (("drc", drc), ("lvs", lvs))]
        for future in futures:
            future.result()


def configuration(gold, mapped, liberty, top, memory, async_ff):
    raw = eqy_config(gold, mapped, liberty, top)
    rtl, gate = raw.split("[gate]\n")
    # Keep both sides in the same clock-event semantics, including mapped FFs.
    # Memory lowering on both sides covers inferred RAM and constant ROM.
    if not memory:
        rtl = rtl.replace("memory_map\n", "")
    if async_ff:
        require(rtl.count("clk2fflogic") == gate.count("clk2fflogic") == 1, "clock lowering missing")
    gate = gate.replace(f"prep -top {top} -flatten", "proc\nflatten\nopt_clean")
    return rtl + "[gate]\n" + gate


def timed_eqy(command, dest, log, budget):
    """Track one EQY process. Running --continue separately would repeat preparation."""
    start = time.monotonic()
    solver = None
    expired = False
    with log.open("wb") as out, log.open("rb") as reader:
        proc = subprocess.Popen(command, cwd=dest, env=clean_tool_env(), stdout=out,
                                stderr=subprocess.STDOUT, start_new_session=True)
        pending = b""
        try:
            while True:
                if solver is None:
                    pending += reader.read()
                    if b'] run: starting process "make' in pending:
                        solver = time.monotonic()
                    pending = pending[-64:]
                if proc.poll() is not None:
                    break
                if time.monotonic()-start >= budget:
                    expired = True
                    break
                time.sleep(0.2)
        finally:
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            proc.wait()
    end = time.monotonic()
    return dict(exit_code=proc.returncode, timed_out=expired, elapsed_s=round(end-start,3),
                setup_s=round((solver or end)-start,3),
                solve_s=None if solver is None else round(end-solver,3))


def prove(gold, mapped, liberty, top, eqy, dest, budget, memory, async_ff):
    dest.mkdir(exist_ok=True, parents=True)
    cfg = dest / "proof.eqy"
    cfg.write_text(configuration(gold, mapped, liberty, top, memory, async_ff))
    log = dest / "equivalence_proof.log"
    with tempfile.TemporaryDirectory(prefix="part-", dir=dest) as tmp:
        work = Path(tmp) / "eqy"
        cmd = [eqy, "-j", "2", "-d", work, cfg]
        job = timed_eqy(cmd, dest, log, budget)
        plist = work / "partition.list"
        count = sum(bool(s.strip()) for s in plist.read_text().splitlines()) if plist.is_file() else 0
        found = sum(1 for _ in (work / "partitions").glob("*.json"))
        with log.open(errors="replace") as stream:
            proved = {s.split("Successfully proved equivalence of partition ",1)[1].strip()
                      for s in stream if "Successfully proved equivalence of partition " in s}
        passed = (not job["timed_out"] and job["exit_code"] == 0 and (work/"PASS").is_file()
                  and count > 0 and count == found == len(proved) and job["solve_s"] is not None)
        if passed:
            status = "PASS"
        elif job["timed_out"]:
            status = "SETUP_TIMEOUT" if job["solve_s"] is None else "SOLVE_TIMEOUT"
        elif (work/"FAIL").is_file() and job["exit_code"] == 2:
            status = "PARTITION_FAILED"
        else:
            status = "UNPROVEN"
        for src in work.glob("*.log"):
            with src.open("rb") as stream:
                stream.seek(max(0,src.stat().st_size-4096))
                (dest / ("eqy_"+src.name+".tail")).write_bytes(stream.read())
        doc = dict(status=status, proven=passed, method="eqy_partitioned_pdr_v3",
                   timeout_s=budget, phases=job, partitions=count, partitions_proved=len(proved),
                   memory_map=memory, async_ff=async_ff, clk2fflogic=True,
                   reference_rtl_sha256=sha256_file(gold), candidate_rtl_sha256=sha256_file(gold),
                   verified_netlist_sha256=sha256_file(mapped), liberty_sha256=sha256_file(liberty),
                   eqy_sha256=sha256_file(eqy), config_sha256=sha256_file(cfg),
                   proof_log_path="reports/equivalence_proof.log", proof_artifact_sha256=sha256_file(log))
        write_json(dest / "equivalence_proof.json",doc)
        return doc


def controls(root, policy):
    clk = "module top(input clk,rst,d,output reg q); always @(posedge clk or posedge rst) if(rst) q<=0;else q<=d; endmodule\n"
    ram = ("module top(input clk, a, we, d, output q); reg mem[0:1]; "
           "always @(posedge clk) if(we) mem[a]<=d; assign q=mem[a]; endmodule\n")
    cases = {"async": (clk,clk), "bad_reset": (clk,clk.replace("q<=0","q<=1")),
             "bad_clock": (clk,clk.replace("posedge clk","negedge clk")),
             "bad_data": (clk,clk.replace("q<=d","q<=~d")),
             "memory": (ram,ram), "bad_addr": (ram,ram.replace("q=mem[a]","q=mem[~a]"))}
    results = {}
    for name,(rtl,gate) in cases.items():
        dest = root / name
        dest.mkdir(exist_ok=True,parents=True)
        gold, mapped = dest/"gold.v", dest/"gate.v"
        gold.write_text(rtl)
        mapped.write_text(gate)
        result = prove(gold,mapped,Path(policy["liberty"]),"top",Path(policy["eqy"]),
                       dest,45,rtl==ram,rtl==clk)
        results[name] = result["status"]
        print(name,results[name],flush=True)
    write_json(root/"results.json", results)
    require(all(v == ("PARTITION_FAILED" if k.startswith("bad") else "PASS")
                for k,v in results.items()), "proof control failure")


def proof_for_run(project, run, top, liberty_files, parent_files, candidate_files):
    policy = read_json(project/"smoke.json")
    gold = project/"generic.v"
    liberty = Path(policy["liberty"])
    require(list(parent_files) == list(candidate_files) == [gold] and
            sha256_file(gold) == policy["gold_sha256"], "unbound RTL")
    require(len(liberty_files)==1 and sha256_file(liberty_files[0])==sha256_file(liberty),
            "inconsistent proof library")
    return prove(gold,run/"results/1_2_yosys.v",liberty,top,Path(policy["eqy"]),
                 project/"reports",policy["timeout_s"],policy["memory"],policy["async_ff"])


def margin_evidence(project, run):
    policy = read_json(project/"smoke.json")
    margin = policy["margin"]
    require(margin in (5,10), "unexpected margin")
    log = run/"logs/5_1_grt.log"
    text = log.read_text(errors="replace") if log.is_file() else ""
    calls = re.findall(r"^repair_design [^\n]+", text, re.M)
    valid = bool(calls) and all(re.search(rf"-cap_margin\s+{margin}(?:\.0+)?(?:\s|$)", s) for s in calls)
    write_json(project/"reports/margin.json", dict(margin=margin, confirmed=valid, calls=calls,
               run_tag=run.name, log_sha256=sha256_file(log) if log.is_file() else None))
    require(valid, "no evidence of requested GRT margin")
