#!/usr/bin/env python3
"""Extract and freeze strict physics-grounded PDK anchors + SHA256 bindings across all 5 platforms."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from cross_r2g.adapters.workspace_paths import BoundPaths
from cross_r2g.core.utils import utc_stamp, write_json
from cross_r2g.pdk.extractor import (
    discover_orfs_platform_collateral,
    extract_pdk_anchor_with_provenance,
)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "configs" / "pdk_anchors.json",
        help="Output JSON path for frozen reference PDK anchors.",
    )
    args = ap.parse_args()

    bound = BoundPaths.load()
    orfs_platforms = bound.toolchain_prefix / "OpenROAD-flow-scripts" / "flow" / "platforms"
    tiers_cfg = json.loads((REPO_ROOT / "configs" / "pdk_tiers.json").read_text(encoding="utf-8"))

    anchors_out = {}
    provenance_out = {}
    for platform, pinfo in tiers_cfg["platforms"].items():
        collateral = discover_orfs_platform_collateral(orfs_platforms, platform)
        anchor, binding = extract_pdk_anchor_with_provenance(
            platform=platform,
            liberty_paths=collateral["liberty"],
            tech_lef_path=collateral["tech_lef"],
            inv_candidates=pinfo.get("reference_inv_candidates", []),
            set_rc_path=collateral.get("set_rc"),
            strict=True,
        )
        anchors_out[platform] = anchor.to_dict()
        bdict = binding.to_dict()
        bdict["liberty_paths"] = [
            str(Path(p).relative_to(bound.toolchain_prefix)) for p in binding.liberty_paths
        ]
        bdict["tech_lef_path"] = str(Path(binding.tech_lef_path).relative_to(bound.toolchain_prefix))
        if binding.set_rc_path:
            bdict["set_rc_path"] = str(Path(binding.set_rc_path).relative_to(bound.toolchain_prefix))
        provenance_out[platform] = bdict

    payload = {
        "schema": "cross_r2g.pdk_anchors.v2",
        "generated_at": utc_stamp(),
        "strict_no_fallback": True,
        "note": "Reference corner anchors; per-run active PVT corners (e.g. GF180 BC 5.5V) are resolved dynamically via extract_run_bound_pdk_anchor.",
        "tracks_per_gcell": 15,
        "anchors": anchors_out,
        "collateral_bindings": provenance_out,
    }
    write_json(args.out, payload)
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
