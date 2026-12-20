#!/usr/bin/env python3
"""Replay historical DRT-supervised cases from the frozen Nangate45 corpus queue."""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import build_training_dataset as builder


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    original = args.source.resolve()
    plan = builder.read_json(original / "plan.json")
    resume = builder.read_json(original / "resume_postcheck_timeout_v1.json")
    original_sha = builder.sha256_file(original / "plan.json")
    builder.require(resume["plan_sha256"] == original_sha, "source resume plan mismatch")
    frozen = dict(plan["frozen_files"])
    frozen.update({str(ROOT / name): digest for name, digest in resume["runtime_sha256"].items()})
    changes = {}
    for name, digest in frozen.items():
        path = Path(name)
        observed = builder.sha256_file(path)
        if observed != digest:
            builder.require(path.is_relative_to(ROOT / "src/cross_r2g") and path.suffix == ".py",
                            f"original source or collateral changed: {path}")
            changes[name] = {"original": digest, "replay": observed}
            frozen[name] = observed
    builder.verify_manifest(frozen)

    receipts = {}
    for path in sorted((original / "receipts").glob("*.json")):
        row = builder.read_json(path)
        if row["status"] == "route_label_only" and row.get("route_fail") in (0.0, 1.0):
            receipts[path.stem] = {"route_fail": row["route_fail"], "receipt_sha256": builder.sha256_file(path)}
    queue = [row for row in plan["queue"] if row["id"] in receipts]
    builder.require(queue and len(queue) == len(receipts), "unbound replay case")
    args.out.mkdir(parents=True)
    builder.write_json(args.out / "plan.json", {
        **plan, "target": len(queue), "family_count": len({row["family"] for row in queue}),
        "frozen_files": frozen, "queue": queue, "original_plan_sha256": original_sha,
        "original_receipts": receipts, "replay_runtime_changes": changes,
    })
    print(f"Prepared {len(queue)} replay cases including {sum(r['route_fail'] for r in receipts.values()):g} historical DRT failures")


if __name__ == "__main__":
    main()
