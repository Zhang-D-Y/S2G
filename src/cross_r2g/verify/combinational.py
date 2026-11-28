"""Combinational RTL simulation and exhaustive symbolic Yosys miter SAT equivalence checking."""
from __future__ import annotations

from pathlib import Path
import re
from typing import Any, Dict

from ..core.contracts import check_rtl_policy_violation, extract_module_names, resolve_rtl_policy
from ..core.utils import read_json, require, run_checked_job, sha256_file, yosys_quote


def run_yosys_script(
    yosys_exe: str | Path,
    folder: str | Path,
    name: str,
    script: str,
    timeout_s: int = 600,
    marker: str | None = None,
) -> Dict[str, Any]:
    out_dir = Path(folder)
    out_dir.mkdir(parents=True, exist_ok=True)
    ys_file = out_dir / f"{name}.ys"
    ys_file.write_text(script + "\n", encoding="utf-8")
    return run_checked_job([yosys_exe, "-s", ys_file], out_dir, out_dir / f"{name}.log", timeout=timeout_s, evidence=marker)


def prove_combinational_equiv(
    yosys_exe: str | Path,
    run_dir: str | Path,
    name: str,
    golden_verilog: str | Path,
    candidate_verilog: str | Path,
    top: str,
    liberty_path: str | Path | None = None,
    mapped: bool = False,
    timeout_s: int = 600,
) -> Dict[str, Any]:
    """Exhaustive symbolic two-state combinational equivalence check via Yosys miter + SAT."""
    if mapped:
        require(liberty_path is not None, "liberty_path required when mapped=True")

    def _stash_side(path: str | Path, label: str, load_cell_lib: bool = False) -> str:
        s = "design -reset\n"
        if load_cell_lib and liberty_path is not None:
            s += f"read_liberty -ignore_miss_func {yosys_quote(liberty_path)}\n"
        s += f"read_verilog -sv {yosys_quote(path)}\nhierarchy -top {top}\nproc\nflatten\nopt\n"
        s += f"rename {top} {label}\ndesign -stash {label}\n"
        return s

    script = _stash_side(golden_verilog, "gold", False) + _stash_side(candidate_verilog, "gate", mapped)
    script += "design -reset\ndesign -copy-from gold -as gold gold\ndesign -copy-from gate -as gate gate\n"
    script += "miter -equiv -flatten gold gate miter\nhierarchy -top miter\nopt_clean\n"
    script += "sat -verify -prove trigger 0 -show-inputs -show-outputs miter\n"
    run_yosys_script(
        yosys_exe,
        run_dir,
        name,
        script,
        timeout_s=timeout_s,
        marker="SAT proof finished - no model found: SUCCESS!",
    )
    return {"status": "PASS", "method": "exhaustive symbolic combinational equivalence", "two_state": True}


def verify_combinational_candidate(
    *,
    run_dir: str | Path,
    candidate_rtl: str | Path,
    reference_rtl: str | Path,
    tb_verilog: str | Path,
    spec: Dict[str, Any],
    tools: Dict[str, str],
    rtl_policy: Dict[str, Any] | None = None,
    timeout_s: int = 600,
) -> Dict[str, Any]:
    """Full combinational verification gate: static policy + interface + TB simulation + RTL SAT."""
    require(
        not spec["clocks"] and not spec["resets"] and spec["latency_cycles"] == 0,
        "sequential contract requires sequential_parent verifier",
    )
    run_path = Path(run_dir)
    top = spec["top"]
    pol = resolve_rtl_policy({"rtl_policy": rtl_policy} if rtl_policy else None)
    reserved = extract_module_names(Path(tb_verilog).read_text(encoding="utf-8"))

    for label, vpath in (("candidate", candidate_rtl), ("reference", reference_rtl)):
        why = check_rtl_policy_violation(Path(vpath).read_text(encoding="utf-8"), top, pol, reserved)
        require(why is None, f"{label} RTL outside policy ({pol['version']}): {why}")
        run_yosys_script(
            tools["yosys"],
            run_path,
            f"lint_{label}",
            f"read_verilog -sv {yosys_quote(vpath)}\nhierarchy -check -top {top}\nproc\nflatten\nopt\n"
            f"check -assert\nwrite_json {yosys_quote(run_path / (label + '.json'))}",
            timeout_s=timeout_s,
        )
        mod = read_json(run_path / f"{label}.json")["modules"][top]
        actual_ports = {
            k: {"direction": p["direction"], "width": len(p["bits"]), "signed": bool(p.get("signed", 0))}
            for k, p in mod["ports"].items()
        }
        require(actual_ports == spec["ports"], f"{label} interface differs from spec")
        require(
            not any(any(x in cell["type"].lower() for x in ("dff", "latch", "mem", "$ff")) for cell in mod["cells"].values()),
            f"state element inferred in combinational {label} RTL",
        )
        sim_bin = run_path / f"{label}.vvp"
        run_checked_job(
            [tools["iverilog"], "-g2012", "-s", spec["verification"]["tb_top"], "-o", sim_bin, vpath, tb_verilog],
            run_path,
            run_path / f"{label}_compile.log",
            timeout=timeout_s,
        )
        sim_log = run_path / f"{label}_sim.log"
        run_checked_job([tools["vvp"], sim_bin], run_path, sim_log, timeout=timeout_s)
        text = sim_log.read_text(encoding="utf-8", errors="replace")
        ver = spec["verification"]
        matches = re.findall(re.escape(ver["pass_marker"]) + r" checks=(\d+) failures=(\d+)", text)
        require(
            matches
            and all(int(n) >= ver["minimum_checks"] and int(f) == 0 for n, f in matches)
            and not re.search(r"\b(?:FATAL|ERROR|S2G_FAIL)\b", text),
            f"{label} TB lacks positive passing evidence",
        )

    prove_combinational_equiv(tools["yosys"], run_path, "rtl_equivalence", reference_rtl, candidate_rtl, top, timeout_s=timeout_s)
    return {"status": "PASS", "domain": "all binary inputs, combinational", "reference_also_tested": True}


def synthesize_and_prove_mapped(
    *,
    run_dir: str | Path,
    candidate_rtl: str | Path,
    reference_rtl: str | Path,
    top: str,
    yosys_exe: str | Path,
    liberty_path: str | Path,
    tiehi: tuple[str, str],
    tielo: tuple[str, str],
    buffer_cell: tuple[str, str],
    dont_use: tuple[str, ...] = (),
    timeout_s: int = 600,
) -> Dict[str, Any]:
    """Two-stage Yosys synthesis preserving `coarse.json` (`src` provenance) + mapped SAT proof."""
    run_path = Path(run_dir)
    mapped_v = run_path / "mapped.v"
    excludes = " ".join("-dont_use " + n for n in dont_use)
    script = (
        f"read_verilog -sv {yosys_quote(candidate_rtl)}\n"
        f"synth -top {top} -flatten -run begin:fine\n"
        f"write_json {yosys_quote(run_path / 'coarse.json')}\n"
        f"synth -top {top} -flatten -run fine:\n"
        f"dfflibmap -liberty {yosys_quote(liberty_path)}\n"
        f"abc -liberty {yosys_quote(liberty_path)} {excludes}\n"
        f"hilomap -singleton -hicell {' '.join(tiehi)} -locell {' '.join(tielo)}\n"
        f"insbuf -buf {' '.join(buffer_cell)}\n"
        f"clean\nread_liberty -lib {yosys_quote(liberty_path)}\ncheck -assert\n"
        f"tee -q -o stat.json stat -json -liberty {yosys_quote(liberty_path)}\n"
        f"write_verilog -noattr -noexpr {yosys_quote(mapped_v)}\n"
    )
    run_yosys_script(yosys_exe, run_path, "synthesis", script, timeout_s=timeout_s)
    run_yosys_script(
        yosys_exe,
        run_path,
        "canonical_netlist",
        f"read_liberty -lib {yosys_quote(liberty_path)}\nread_verilog {yosys_quote(mapped_v)}\n"
        f"hierarchy -check -top {top}\nwrite_json {yosys_quote(run_path / 'mapped.json')}",
        timeout_s=timeout_s,
    )
    prove_combinational_equiv(
        yosys_exe,
        run_path,
        "mapped_equivalence",
        reference_rtl,
        mapped_v,
        top,
        liberty_path=liberty_path,
        mapped=True,
        timeout_s=timeout_s,
    )
    mod = read_json(run_path / "mapped.json")["modules"][top]
    return {"status": "PASS", "netlist_sha256": sha256_file(mapped_v), "cells": len(mod["cells"]), "mapped_proof": "PASS"}
