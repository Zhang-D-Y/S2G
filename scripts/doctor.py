#!/usr/bin/env python3
"""Full-stack CrossR2G health check: internal subpackages, assets, agent-r2g skills, and r2g-env toolchain."""
from __future__ import annotations

import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from cross_r2g.adapters import BoundPaths
from cross_r2g.pdk import load_pdk_anchors


def main() -> int:
    paths = BoundPaths.load()
    checks = paths.check_entrypoints()
    pins = paths.resolve_pinned_tools()
    tiers_path = paths.repo_root / "configs" / "pdk_tiers.json"
    tiers = json.loads(tiers_path.read_text(encoding="utf-8"))["platforms"]

    tool_status = {}
    for key in (
        "ORFS_ROOT",
        "OPENROAD_EXE",
        "YOSYS_EXE",
        "IVERILOG_EXE",
        "VVP_EXE",
        "KLAYOUT_CMD",
        "MAGIC_EXE",
        "NETGEN_EXE",
        "PDK_ROOT",
        "R2G_GRAPH_PYTHON",
    ):
        val = pins.get(key)
        tool_status[key] = {
            "pinned": val,
            "exists": Path(val).exists() if val else False,
        }

    anchors = load_pdk_anchors()
    anchors_file = paths.repo_root / "configs" / "pdk_anchors.json"
    discovered_4stage_dirs = sorted({
        p.parents[2]
        for r in paths.dataset_roots
        if r.exists()
        for p in r.rglob("stages/floorplan/heterograph.pt")
    })

    report = {
        "cross_r2g_root": str(paths.repo_root),
        "standalone_from_legacy_s2g": True,
        "entrypoints_and_assets": checks,
        "all_entrypoints_present": all(item["exists"] for item in checks.values()),
        "user_space_toolchain_prefix": str(paths.toolchain_prefix),
        "toolchain_pins": tool_status,
        "toolchain_ready": all(
            tool_status[k]["exists"]
            for k in ("ORFS_ROOT", "OPENROAD_EXE", "YOSYS_EXE", "IVERILOG_EXE", "VVP_EXE", "KLAYOUT_CMD", "R2G_GRAPH_PYTHON")
        ),
        "pdk_anchors_frozen_file": {
            "path": str(anchors_file),
            "exists": anchors_file.is_file(),
        },
        "discovered_four_stage_samples": len(discovered_4stage_dirs),
        "configured_pdks": {
            pdk: {
                "evaluation_tier": meta["evaluation_tier"],
                "anchor_ready": pdk in anchors,
                "reference_cell": anchors[pdk].reference_cell if pdk in anchors else "",
            }
            for pdk, meta in tiers.items()
        },
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["all_entrypoints_present"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
