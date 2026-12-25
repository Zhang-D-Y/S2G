"""Paired E002 ECO replay from the identical, unmodified 10% GRT checkpoint."""
import gzip
import math
import re
import shutil
import tempfile
import time
from pathlib import Path

from coordinate import HERE, q
from cross_r2g.core.utils import clean_tool_env, run_job

SAMPLE = q.V3 / "m10/graph_only/E002"
CFG = q.read(SAMPLE / "smoke.json")
LIB = Path(CFG["liberty"])
PDK = LIB.parents[1]
ORD = Path(q.read(q.V3 / "m10/graph_only/E005/reports/drc.json")
           ["timeout_evidence"]["command"][0]).parents[1] / "openroad/bin/openroad"
YOSYS = Path(CFG["eqy"]).with_name("yosys")
TCL = HERE / "eco.tcl"
ARMS = ("control", "upsize", "split")


def dependencies(sample, cfg):
    return [TCL, LIB, ORD, ORD.with_suffix(".bin"), YOSYS, YOSYS.parents[1]/"libexec/yosys",
            PDK/"rcx_patterns.rules", PDK/"setRC.tcl", PDK/"fastroute.tcl",
            sample/"reports/drv_screen.json", sample/"constraints/constraint.sdc",
            q.V3/"m10/graph_only/E005/reports/drc.json"]


def checkpoint(sample, run):
    receipt = q.read(sample/"sample_receipt.json")
    odb = run/"results/5_1_grt.odb.gz"
    screen = q.read(sample/"reports/drv_screen.json")
    q.require(sample == SAMPLE and CFG["margin"] == 10 and
              run.name == receipt["run_id"] == screen["run_tag"] and
              screen["timing"]["max_cap_violations"] == 1, "unexpected parent")
    for path in (odb, sample/"constraints/constraint.sdc"):
        q.require(q.digest(path) == receipt["artifacts_sha256"][str(path.relative_to(sample))],
                  "E002 artifact drift")
    return odb


def controls(root):
    # All 32 binary input assignments. This proves the *cell* substitution only.
    d = root/"controls"
    d.mkdir()
    (d/"cell.v").write_text("""module check(input a,b,c,d,e, output mismatch);
wire x,y,z;
AOI221_X2 orig(.A(a),.B1(b),.B2(c),.C1(d),.C2(e),.ZN(x));
AOI221_X4 swap(.A(a),.B1(b),.B2(c),.C1(d),.C2(e),.ZN(y));
BUF_X2 buf2(.A(x),.Z(z));
assign mismatch=(x!=y) | (x!=z);
endmodule
""")
    cmd = f'read_liberty -ignore_miss_func "{LIB}"; read_verilog cell.v; prep -top check -flatten; check -assert; sat -verify -prove mismatch 0'
    job = run_job([YOSYS, "-p", cmd], d, d/"cell.log", 60)
    q.write(d/"cell.json", job)
    q.require(job["exit_code"] == 0 and "no model found: SUCCESS" in (d/"cell.log").read_text(),
              "cell identity not proven")


def parse(text, arm):
    matches = re.findall(r"^ECO_FINAL (.+)$", text, re.M)
    drt = re.findall(r"Number of violations = (\d+)\.", text)
    area = re.findall(r"Design area ([\d.]+) um\^2", text)
    q.require(len(matches) == 1 and drt and area and f"ECO_READY {arm} " in text and
              "[ERROR" not in text, "missing ECO evidence")
    label, cap, slew, fan, ant, setup, hold = matches[0].split()
    q.require(label == arm and all(math.isfinite(float(v)) and abs(float(v)) < 1e6
              for v in (setup, hold)), "bad timing")
    return dict(cap=int(cap), slew=int(slew), fanout=int(fan), antenna=int(ant),
                drt=int(drt[-1]), setup_ns=float(setup), hold_ns=float(hold),
                area_um2_rounded=float(area[-1]))


def replay(dest, tmp, arm, probe=False):
    env = clean_tool_env(dict(ECO_LIB=str(LIB), ECO_SDC=str(SAMPLE/"constraints/constraint.sdc"),
                              ECO_PDK=str(PDK), ECO_ARM=arm, ECO_PROBE=str(int(probe))))
    log = dest/(arm+".log")
    job = run_job([ORD, "-no_init", "-exit", "-threads", "8", TCL], tmp, log, 7200, env)
    q.write(dest/(arm+".job.json"), job)
    q.require(job["exit_code"] == 0, f"{arm} failed, inspect {log}")
    text = log.read_text(errors="replace")
    if probe:
        q.require(f"ECO_READY {arm} " in text, "incomplete connectivity check")
        return
    spef = tmp/"post.spef"
    q.require(spef.stat().st_size > 0 and (tmp/"route.drc").is_file(), "missing RCX or DRT report")
    return dict(parse(text, arm), wall_s=job["elapsed_s"], spef_sha256=q.digest(spef),
                drt_report_sha256=q.digest(tmp/"route.drc"), log_sha256=q.digest(log))


def trial(sample, run, dest, top):
    odb = checkpoint(sample, run)
    results = {}
    for arm in ARMS:
        q.write(dest/"stage.json", dict(stage=arm, start=time.time(), budget=7200))
        with tempfile.TemporaryDirectory(dir=dest) as scratch:
            tmp = Path(scratch)
            with gzip.open(odb, "rb") as src, (tmp/"parent.odb").open("wb") as out:
                shutil.copyfileobj(src, out)
            results[arm] = replay(dest, tmp, arm)
        q.write(dest/"partial.json", results)
    return dict(arms=results, parent_sha256=q.digest(odb), scope="DRT, RCX and STA only")
