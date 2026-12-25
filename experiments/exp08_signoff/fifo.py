"""Matched FIFO diagnostics. Record solver dispatch independently of proof status."""
import re
import tempfile
import time
from collections import Counter
from pathlib import Path

import formal
import repair
from coordinate import HERE, ROOT, q

BASE = ROOT/"eqy_v1/E005"
ARMS = ("grouped_pdr", "grouped_multi")


def dependencies(sample, cfg):
    suite = Path(cfg["eqy"]).parents[1]
    tools = [suite/sub/tool for sub in ("bin", "libexec")
             for tool in ("sby", "yosys", "yosys-smtbmc", "yosys-abc")]
    return [*formal.dependencies(sample, cfg), *tools, suite/"bin/bitwuzla", HERE/"formal.py",
            Path(repair.__file__), q.REPO/"scripts/reprove_training_signoff.py",
            *(BASE/name for name in ("proof.eqy", "result.json", "partitions.json", "equivalence_proof.log"))]


def configuration(gold, gate, top, cfg, arm):
    q.require(arm in ARMS, "unknown arm")
    base = formal.configuration(gold, gate, top, cfg)
    pre = base.split("[collect *]")[0]
    groups = ["[collect *]"]
    if top == "axis_fifo":
        # Same bit matches. Merge adjacent hundred-word groups to amortize setup.
        for i in range(0, 41, 2):
            prefix = r"([0-9]{1,2}|1[0-9]{2})" if i == 0 else f"({i}|{i+1})[0-9]{{2}}"
            groups.append(r"group /.*mem\[" + prefix + r"\]\[[0-9]+\]/")
        groups.append("group /status_depth(_commit)?/")
    strategies = []
    if arm == "grouped_multi":
        strategies.append("[strategy smt]\nuse sby\nengine smtbmc bitwuzla\ndepth 3\ntimeout 45")
    strategies.append("[strategy pdr]\nuse sby\nengine abc pdr\ntimeout " +
                      ("150" if arm == "grouped_pdr" else "105"))
    return pre+"\n".join(groups)+"\n\n"+"\n\n".join(strategies)+"\n"


def dispatch(log):
    return re.findall(r"Running strategy '([^']+)' on '([^']+)'", log)


def resolve(records, started):
    # EQY writes cached statuses for subsequent strategies after a definitive answer.
    first, last = records.get("smt"), records.get("pdr")
    if "FAIL" in records.values():
        return "FAIL"
    if "ERROR" in records.values():
        return "ERROR"
    if first in ("PASS", "FAIL"):
        if last != first+" (cached)":
            return "INCOMPLETE" if last is None else "ERROR"
        return first
    if last is None:
        return "INCOMPLETE" if started else "NOT_STARTED"
    return last if last in ("PASS", "TIMEOUT", "UNKNOWN", "FAIL") else "ERROR"


def classify(work, dest, job, arm):
    log = dest/"equivalence_proof.log"
    text = log.read_text(errors="replace")
    started = dispatch(text)
    seen = {p for _, p in started}
    summary = set(re.findall(r"Successfully proved equivalence of partition (\S+)", text))
    plist = work/"partition.list"
    listed = [line.split()[1] for line in plist.read_text().splitlines()
              if len(line.split()) >= 2] if plist.exists() else []
    parts = sorted(p.stem for p in (work/"partitions").glob("*.json"))
    states, detail = {}, {}
    for name in parts:
        folder = work/"strategies"/name
        statuses = {s.parent.name:s.read_text().strip() for s in folder.glob("*/status")}
        state = resolve(statuses, name in seen)
        if state == "PASS" and (name not in seen or
                (arm == "grouped_multi" and statuses.get("smt") not in ("PASS","TIMEOUT","UNKNOWN"))):
            state = "ERROR"
        states[name] = state
        detail[name] = statuses
    counts = Counter(states.values())
    passed = (job["exit_code"] == 0 and not job["timed_out"] and job["solve_s"] is not None
              and (work/"PASS").is_file() and sorted(listed) == parts and summary == set(parts)
              and len(parts) == counts["PASS"] > 0 and "Successfully proved designs equivalent" in text)
    status = ("PASS" if passed else "PARTITION_FAILED" if counts["FAIL"] else
              "TOOL_ERROR" if counts["ERROR"] or (work/"ERROR").exists() else
              ("SETUP_TIMEOUT" if job["solve_s"] is None else "SOLVE_TIMEOUT") if job["timed_out"]
              else "UNPROVEN")
    ids = work/"matched.ids"
    matched = sum("mem[" in s for s in ids.read_text().splitlines()) if ids.exists() else 0
    q.write(dest/"partitions.json", dict(states=states, strategies=detail, dispatch=started))
    for filename in ("partition.list", "partition.ids"):
        f = work/filename
        if f.exists():
            (dest/filename).write_bytes(f.read_bytes())
    return dict(proven=passed, status=status, states=dict(counts), partitions=len(parts),
                engines=dict(Counter(k for k, _ in started)), memory_matches=matched, phases=job,
                proof_artifact_sha256=q.digest(log), config_sha256=q.digest(dest/"proof.eqy"))


def prove(gold, gate, top, cfg, arm, dest, budget):
    script = dest/"proof.eqy"
    script.write_text(configuration(gold, gate, top, cfg, arm))
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        work = Path(tmp)/"eqy"
        job = repair.timed_eqy([cfg["eqy"], "-k", "-j", "2", "-d", work, script], dest,
                               dest/"equivalence_proof.log", budget)
        result = classify(work, dest, job, arm)
    if top == "axis_fifo" and result["proven"]:
        q.require(result["memory_matches"] == 40960, "RAM coverage changed")
    result.update(reference_rtl_sha256=q.digest(gold), verified_netlist_sha256=q.digest(gate),
                  timeout_s=budget, strict_admission=False)
    q.write(dest/"result.json", result)
    return result


def controls(root):
    cfg = q.read(q.V3/"m10/graph_only/E005/smoke.json")
    for arm in ARMS:
        for name in ("async", "memory", "bad_data", "bad_reset", "bad_clock", "bad_addr"):
            src = q.V3/"controls"/name
            d = root/"controls"/arm/name
            d.mkdir(parents=True)
            ram = name in ("memory", "bad_addr")
            res = prove(src/"gold.v", src/"gate.v", "top", dict(cfg, memory=ram, async_ff=not ram),
                        arm, d, 60)
            q.require(res["status"] == ("PARTITION_FAILED" if name.startswith("bad") else "PASS"),
                      f"{arm} {name} {res}")


def trial(sample, run, dest, top):
    cfg = q.read(sample/"smoke.json")
    gold, gate = sample/"generic.v", run/"results/1_2_yosys.v"
    prev = q.read(sample/"reports/equivalence_proof.json")
    old = q.read(BASE/"result.json")
    q.require(top == "axis_fifo" and old["source_run"] == run.name and
              old["timeout_s"] == cfg["timeout_s"] == 1800 and
              q.digest(gold) == cfg["gold_sha256"] == old["reference_rtl_sha256"] == prev["reference_rtl_sha256"] and
              q.digest(gate) == old["verified_netlist_sha256"] == prev["verified_netlist_sha256"] and
              q.digest(Path(cfg["liberty"])) == prev["liberty_sha256"] and
              formal.configuration(gold, gate, top, cfg) == (BASE/"proof.eqy").read_text() and
              q.digest(BASE/"equivalence_proof.log") == old["proof_artifact_sha256"], "baseline drift")
    seen = {p for _, p in dispatch((BASE/"equivalence_proof.log").read_text())}
    old_states = q.read(BASE/"partitions.json")["states"]
    q.require(seen <= set(old_states), "unknown baseline partition")
    old["not_started"] = sorted(set(old_states)-seen)
    results = {"historical_pdr": old}
    q.write(dest/"partial.json", results)
    for arm in ARMS:
        q.write(dest/"stage.json", dict(stage=arm, start=time.time(), budget=cfg["timeout_s"]))
        folder = dest/arm
        folder.mkdir()
        results[arm] = prove(gold, gate, top, cfg, arm, folder, cfg["timeout_s"])
        q.write(dest/"partial.json", results)
    return dict(arms=results)
