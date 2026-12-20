"""Render the paired repair pilot from persisted receipts. Missing metrics stay empty."""
import csv
import json
from pathlib import Path
import sys


def read(path):
    return json.loads(path.read_text())


def records(root):
    plan = read(root/"plan.json")
    progress = read(root/"progress.json")
    for row in plan["queue"]:
        cid = row["id"]
        for margin in [0, *plan["margins"]]:
            key = f"{cid}_m{margin}"
            branch = root/f"m{margin}" if margin else Path(plan["repair"]["parent"])
            receipt = branch/"receipts"/f"{cid}.json"
            if receipt.is_file():
                doc = read(receipt)
            else:
                doc = dict(status=progress["active"].get(key, "pending"))
            sample = Path(doc["sample"]) if doc.get("sample") else branch/"failures"/cid
            reports = sample/"reports"

            def report(name):
                path = reports/(name+".json")
                return read(path) if path.is_file() else doc.get(name, {})

            proof = report("equivalence_proof")
            phases = proof.get("phases", {})
            ppa = report("ppa")
            timing = ppa.get("summary", {}).get("timing", {})
            area = ppa.get("geometry", {})
            selected = progress["strict_samples"].get(cid)
            yield dict(case_id=cid,top=row["top"],margin_pct=margin,status=doc["status"],
                       actual_margin_confirmed=report("margin").get("confirmed"),
                       cap=timing.get("max_cap_violations"),slew=timing.get("max_slew_violations"),
                       setup_ns=timing.get("setup_wns"),hold_ns=timing.get("hold_wns"),
                       stdcells=area.get("stdcell_count"),area_um2=area.get("stdcell_area_um2"),
                       screen=report("drv_screen").get("decision"),
                       drc=report("drc").get("status"),lvs=report("lvs").get("status"),
                       proof=proof.get("status"),setup_s=phases.get("setup_s"),solve_s=phases.get("solve_s"),
                       wall_s=doc.get("wall_s"),strict=doc.get("strict_pass"),
                       selected=bool(selected and str(sample)==selected),error=doc.get("error"))


if __name__ == "__main__":
    rows = list(records(Path(sys.argv[1]).resolve()))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
