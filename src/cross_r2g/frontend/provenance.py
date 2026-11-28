"""Physical-to-RTL path provenance tracing (surviving instances, 3-stage named signals, coarse cones)."""
from __future__ import annotations

import math
from pathlib import Path
import re
from typing import Any, Dict, Iterable, List

from ..core.utils import require
from .netlist_graph import CoarseNetlist, get_top_module

TRACE_SCHEMA = "cross_r2g.provenance.v1"


def _named(items: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for name, value in items.items():
        key = name.lstrip("\\")
        require(key not in out, f"normalized identifier collision: {key}")
        out[key] = value
    return out


def _finite(value: Any) -> bool:
    return type(value) in (float, int) and math.isfinite(value) and abs(value) < 1e20


def match_regions_for_refs(refs: Iterable[str], regions: Iterable[Dict[str, Any]]) -> List[str]:
    found: set[str] = set()
    for ref in refs:
        m = re.search(r"([^:|]+):(\d+)\.\d+(?:-(\d+)\.\d+)?$", ref)
        if not m:
            continue
        start, end = int(m.group(2)), int(m.group(3) or m.group(2))
        for region in regions:
            if (
                Path(m.group(1).split("@")[-1]).name == region.get("file", "rtl.v")
                and start <= region["last_line"]
                and end >= region["first_line"]
            ):
                found.add(region["id"])
    return sorted(found)


def validate_bound_regions(document: Dict[str, Any], rtl_sha256: str) -> List[Dict[str, Any]]:
    require(document.get("rtl_sha256") == rtl_sha256, "region annotation belongs to another RTL")
    regions = document.get("regions", [])
    require(len({r["id"] for r in regions}) == len(regions), "duplicate region identities")
    require(
        all(
            type(r["first_line"]) is int
            and type(r["last_line"]) is int
            and 1 <= r["first_line"] <= r["last_line"]
            for r in regions
        ),
        "invalid region line range",
    )
    return regions


def trace_routed_paths(
    paths: List[Dict[str, Any]],
    mapped_json: Dict[str, Any],
    final_json: Dict[str, Any],
    coarse_json: Dict[str, Any],
    candidate_json: Dict[str, Any],
    top: str,
    regions: Iterable[Dict[str, Any]] = (),
) -> Dict[str, Any]:
    """Associate physical timing-path pins with surviving cells, 3-stage named signals, and coarse RTL cones."""
    region_list = list(regions)
    mapped = _named(get_top_module(mapped_json, top).get("cells", {}))
    final_mod = get_top_module(final_json, top)
    cells = _named(final_mod.get("cells", {}))
    original = _named(get_top_module(candidate_json, top).get("netnames", {}))
    coarse = _named(get_top_module(coarse_json, top).get("netnames", {}))

    by_bit: Dict[int, List[Dict[str, Any]]] = {}
    for name, net in _named(final_mod.get("netnames", {})).items():
        origin, early = original.get(name), coarse.get(name)
        if not origin or not early or origin.get("hide_name") or early.get("hide_name"):
            continue
        if name.startswith("$") or re.fullmatch(r"_\d+_", name):
            continue
        src = origin.get("attributes", {}).get("src", "")
        if not src or not early.get("attributes", {}).get("src"):
            continue
        if len(net["bits"]) != len(origin["bits"]) or len(net["bits"]) != len(early["bits"]):
            continue
        if any(net.get(k, 0) != origin.get(k, 0) or net.get(k, 0) != early.get(k, 0) for k in ("offset", "upto")):
            continue
        for index, bit in enumerate(net["bits"]):
            if type(bit) is not int:
                continue
            refs = sorted(set(src.split("|")))
            by_bit.setdefault(bit, []).append(
                {
                    "signal": name,
                    "bit_position": index,
                    "rtl_refs": refs,
                    "region_ids": match_regions_for_refs(refs, region_list),
                    "basis": "same declared signal name and bit position in candidate, coarse and final netlists",
                    "confidence": "name_association_only",
                }
            )

    ports = _named(final_mod.get("ports", {}))
    out: List[Dict[str, Any]] = []
    for index, path in enumerate(paths):
        pins: List[Dict[str, Any]] = []
        for point in path.get("source_path", []):
            pin = point["pin"].lstrip("\\")
            inst, slash, port = pin.rpartition("/")
            cell = cells.get(inst) if slash else None
            if cell:
                bits = cell.get("connections", {}).get(port, [])
                old = mapped.get(inst)
                assoc = (
                    "surviving_instance_same_master"
                    if old and old["type"] == cell["type"]
                    else "surviving_instance_master_changed"
                    if old
                    else "physical_only_instance"
                )
            else:
                m = re.fullmatch(r"(.+)\[(\d+)\]", pin)
                pname = m.group(1) if m else pin
                p = ports.get(pname)
                pos = int(m.group(2)) - p.get("offset", 0) if m and p else 0
                bits = [p["bits"][pos]] if p and 0 <= pos < len(p["bits"]) else []
                assoc = "top_port" if bits else "unresolved_pin"
            sources = [s for bit in bits for s in by_bit.get(bit, [])]
            arrival = point.get("arrival")
            pins.append(
                {
                    "pin": pin,
                    "instance": inst if cell else None,
                    "physical_master": cell["type"] if cell else None,
                    "mapped_master": mapped.get(inst, {}).get("type") if cell else None,
                    "instance_association": assoc,
                    "signal_associations": sources,
                    "arrival_ns": arrival * 1e9 if _finite(arrival) else None,
                    "rtl_attribution": "signal_association" if sources else "unresolved",
                }
            )
        endpoint = path.get("endpoint", "")
        signal = re.sub(r"\[\d+\]$", "", endpoint) if "/" not in endpoint else None
        cone = (
            CoarseNetlist(coarse_json, top).cone_sources(signal)
            if signal
            else {"src": [], "mapping_status": "unresolved", "confidence": "none", "basis": "non-port endpoint"}
        )
        cone["region_ids"] = match_regions_for_refs(cone["src"], region_list)
        slack = path.get("slack")
        out.append(
            {
                "path_id": f"physical-path-{index + 1:03d}",
                "startpoint": path.get("startpoint"),
                "endpoint": endpoint,
                "setup_slack_ns": slack * 1e9 if _finite(slack) else None,
                "pins": pins,
                "endpoint_cone": cone,
            }
        )

    allpins = [p for path in out for p in path["pins"]]
    return {
        "schema": TRACE_SCHEMA,
        "paths": out,
        "coverage": {
            "path_count": len(out),
            "path_pin_count": len(allpins),
            "surviving_instance_pins": sum(p["instance_association"].startswith("surviving_") for p in allpins),
            "physical_only_pins": sum(p["instance_association"] == "physical_only_instance" for p in allpins),
            "signal_associated_pins": sum(bool(p["signal_associations"]) for p in allpins),
            "unresolved_rtl_pins": sum(not p["signal_associations"] for p in allpins),
        },
        "causal_interpretation": False,
    }
