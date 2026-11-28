"""Restricted unchanged-state sequential parent equivalence proof (state-cut SAT)."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Dict, List, Tuple

from ..core.utils import read_json, require, write_json, yosys_quote
from .combinational import prove_combinational_equiv, run_yosys_script

ADAPTER_VERSION = "cross_r2g.registered-parent.v1"


def lower_sequential_module(
    yosys_exe: str | Path,
    folder: str | Path,
    label: str,
    verilog_path: str | Path,
    top: str,
    liberty_path: str | Path | None = None,
    mapped: bool = False,
    timeout_s: int = 600,
) -> Dict[str, Any]:
    out_dir = Path(folder)
    out_dir.mkdir(parents=True, exist_ok=True)
    script = ""
    if mapped:
        require(liberty_path is not None, "liberty_path required when mapped=True")
        script += f"read_liberty -ignore_miss_func {yosys_quote(liberty_path)}\n"
    checkpoint = out_dir / f"{label}_before_rom.json"
    script += (
        f"read_verilog -sv {yosys_quote(verilog_path)}\nhierarchy -check -top {top}\nproc\nflatten\nopt\n"
        f"check -assert\nwrite_json {yosys_quote(checkpoint)}\n"
    )
    run_yosys_script(yosys_exe, out_dir, f"{label}_prepare", script, timeout_s=timeout_s)
    before = read_json(checkpoint)["modules"][top]
    for cell in before["cells"].values():
        require(not cell["type"].startswith("$memwr"), "writable memory unsupported in state-cut proof")
        if cell["type"].startswith("$memrd"):
            require(int(cell["parameters"]["CLK_ENABLE"], 2) == 0, "clocked memory read unsupported")
    run_yosys_script(
        yosys_exe,
        out_dir,
        label,
        f"read_json {yosys_quote(checkpoint)}\nmemory_map\nopt\ndffunmap\nopt_clean\n"
        f"check -assert\nwrite_json {yosys_quote(out_dir / (label + '.json'))}\n",
        timeout_s=timeout_s,
    )
    return read_json(out_dir / f"{label}.json")["modules"][top]


def extract_state_bits(
    module: Dict[str, Any],
    expected: List[Tuple[str, int]] | None = None,
    allow_constants: bool = False,
) -> Tuple[List[Tuple[str, int]], List[Any], List[Any]]:
    clock = module["ports"].get("clk")
    require(clock and clock["direction"] == "input" and len(clock["bits"]) == 1, "single clk input required")
    require(not any("init" in n.get("attributes", {}) for n in module["netnames"].values()), "initialization unsupported")
    q_to_d: Dict[int, Any] = {}
    for cell in module["cells"].values():
        typ = cell["type"]
        if typ in ("$dff", "$_DFF_P_"):
            positive = typ == "$_DFF_P_" or int(cell["parameters"]["CLK_POLARITY"], 2) == 1
            clock_pin = "C" if typ == "$_DFF_P_" else "CLK"
            require(positive and cell["connections"][clock_pin] == clock["bits"], "register clock/edge changed")
            qs, ds = cell["connections"]["Q"], cell["connections"]["D"]
            require(len(qs) == len(ds), "register width mismatch")
            for q, d in zip(qs, ds):
                require(type(q) is int and q not in q_to_d, "ambiguous register Q")
                q_to_d[q] = d
        else:
            require(not any(x in typ.lower() for x in ("dff", "latch", "mem", "$ff")), f"unsupported state element: {typ}")
    require(q_to_d, "registered parent has no state")

    if expected is None:
        aliases: Dict[int, List[Tuple[str, int]]] = {}
        for name, net in module["netnames"].items():
            if name.startswith("$") or "." in name:
                continue
            for index, bit in enumerate(net["bits"]):
                if bit in q_to_d:
                    aliases.setdefault(bit, []).append((name, index))
        require(all(q in aliases for q in q_to_d), "register lacks stable top-level identity")
        keys = sorted(min(aliases[q], key=lambda p: (len(p[0]), p)) for q in q_to_d)
    else:
        keys = [tuple(x) for x in expected]

    require(len(set(keys)) == len(keys), "duplicate register identities")
    if not allow_constants:
        require(len(keys) == len(q_to_d), "register count or identity changed")

    qbits: List[Any] = []
    dbits: List[Any] = []
    for name, index in keys:
        net = module["netnames"].get(name)
        require(net and index < len(net["bits"]), f"register identity missing: {name}")
        q = net["bits"][index]
        if allow_constants and q in ("0", "1"):
            qbits.append(q)
            dbits.append(q)
        else:
            require(q in q_to_d and q not in qbits, f"register correspondence changed: {name}")
            qbits.append(q)
            dbits.append(q_to_d[q])
    require({q for q in qbits if type(q) is int} == set(q_to_d), "extra or unmatched register state")
    return keys, qbits, dbits


def emit_state_cut_verilog(
    yosys_exe: str | Path,
    folder: str | Path,
    label: str,
    module: Dict[str, Any],
    top: str,
    keys: List[Tuple[str, int]],
    allow_constants: bool = False,
    timeout_s: int = 600,
) -> Path:
    _, qs, ds = extract_state_bits(module, keys, allow_constants)
    m = copy.deepcopy(module)
    require("s2g_state" not in m["ports"] and "s2g_next_state" not in m["ports"], "cut port collision")
    m["cells"] = {n: c for n, c in m["cells"].items() if c["type"] not in ("$dff", "$_DFF_P_")}
    next_for = {q: d for q, d in zip(qs, ds) if type(q) is int}
    for name, port in m["ports"].items():
        if port["direction"] == "output":
            require(all(b in next_for or b in ("0", "1") for b in port["bits"]), "only directly registered outputs supported")
            port["bits"] = [next_for.get(b, b) for b in port["bits"]]
            m["netnames"][name]["bits"] = port["bits"]
    allbits = [b for n in m["netnames"].values() for b in n["bits"] if type(b) is int]
    fresh = max(allbits + [1]) + 1
    inputs: List[int] = []
    for q in qs:
        if type(q) is int:
            inputs.append(q)
        else:
            inputs.append(fresh)
            fresh += 1
    m["ports"]["s2g_state"] = {"direction": "input", "bits": inputs}
    m["ports"]["s2g_next_state"] = {"direction": "output", "bits": ds}
    m["netnames"]["s2g_state"] = {"bits": inputs, "attributes": {}}
    m["netnames"]["s2g_next_state"] = {"bits": ds, "attributes": {}}
    cut_json = Path(folder) / f"{label}_cut.json"
    write_json(cut_json, {"creator": ADAPTER_VERSION, "modules": {top: m}})
    out_v = Path(folder) / f"{label}_cut.v"
    run_yosys_script(
        yosys_exe,
        folder,
        f"{label}_emit",
        f"read_json {yosys_quote(cut_json)}\nhierarchy -top {top}\ncheck -assert\nwrite_verilog -noattr {yosys_quote(out_v)}\n",
        timeout_s=timeout_s,
    )
    return out_v


def prove_registered_parent_equiv(
    *,
    yosys_exe: str | Path,
    run_dir: str | Path,
    name: str,
    reference_verilog: str | Path,
    candidate_verilog: str | Path,
    top: str,
    liberty_path: str | Path | None = None,
    mapped: bool = False,
    timeout_s: int = 600,
) -> Dict[str, Any]:
    folder = Path(run_dir) / name
    folder.mkdir(parents=True, exist_ok=True)
    gold = lower_sequential_module(yosys_exe, folder, "gold_lower", reference_verilog, top, timeout_s=timeout_s)
    gate = lower_sequential_module(
        yosys_exe, folder, "gate_lower", candidate_verilog, top, liberty_path=liberty_path, mapped=mapped, timeout_s=timeout_s
    )

    def _iface(mod: Dict[str, Any]) -> Dict[str, Tuple[Any, ...]]:
        return {n: (p["direction"], len(p["bits"]), p.get("signed", 0)) for n, p in mod["ports"].items()}

    require(_iface(gold) == _iface(gate), "registered parent interface changed")
    keys, _, _ = extract_state_bits(gold)
    _, gqs, _ = extract_state_bits(gate, keys, allow_constants=mapped)
    gold_cut = emit_state_cut_verilog(yosys_exe, folder, "gold", gold, top, keys, timeout_s=timeout_s)
    gate_cut = emit_state_cut_verilog(yosys_exe, folder, "gate", gate, top, keys, allow_constants=mapped, timeout_s=timeout_s)
    prove_combinational_equiv(yosys_exe, folder, "all_transition_and_outputs", gold_cut, gate_cut, top, timeout_s=timeout_s)
    result = {
        "status": "PASS",
        "adapter": ADAPTER_VERSION,
        "register_bits": len(keys),
        "state_identity": keys,
        "constant_state_bits_removed": [list(k) for k, q in zip(keys, gqs) if q in ("0", "1")],
    }
    write_json(folder / "proof.json", result)
    return result
