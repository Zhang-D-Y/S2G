"""Diagnostic only. Measure the cost of merging routing layers before global extraction."""
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

from cross_r2g.adapters.workspace_paths import BoundPaths
from cross_r2g.core.utils import read_json, require, run_job, sha256_file, write_json


def benchmark(root, case):
    base = Path("data/raw/r2g_ng45_1000_v2/samples", case).resolve()
    evidence = read_json(base / "cutoff/generated/reports/drc.json")
    gds = base / "backend" / evidence["run_tag"] / "results/6_final.gds"
    deck = Path(evidence["deck_path"])
    exe = BoundPaths.load().resolve_pinned_tools()["KLAYOUT_CMD"]
    require(sha256_file(gds) == evidence["gds_sha256"] and
            sha256_file(deck) == evidence["deck_sha256"], "input mismatch")
    token = "# Create layer connections"
    text = deck.read_text()
    require(text.count(token) == 1, "unexpected connectivity block")
    merged = "\n".join(f"metal{i} = metal{i}.merged" for i in range(1, 11))
    result = {"case": case, "gds": evidence["gds_sha256"], "diagnostic_only": True}
    with tempfile.TemporaryDirectory(dir=root) as scratch:
        variant = Path(scratch) / "merged.lydrc"
        variant.write_text(text.replace(token, token + "\n" + merged))
        for mode, rule in [("frozen", deck), ("merged", variant)]:
            report = Path(scratch) / (mode + ".lyrdb")
            cmd = [exe, "-b", "-rd", f"in_gds={gds}", "-rd", f"input={gds}",
                   "-rd", f"report_file={report}", "-rd", f"report={report}", "-r", rule]
            job = run_job(cmd, scratch, root / f"{case}_{mode}.log", timeout=150)
            markers = None
            if job["exit_code"] == 0 and report.exists():
                markers = sorted((i.findtext("category"), i.findtext("cell"),
                                  sorted(v.text for v in i.findall("values/value")))
                                 for i in ET.parse(report).findall(".//items/item"))
            result[mode] = dict(job=job, markers=markers, deck=sha256_file(rule))
            print(case, mode, job["exit_code"], job["elapsed_s"], flush=True)
        result["match"] = (result["frozen"]["markers"] is not None and
                           result["frozen"]["markers"] == result["merged"]["markers"])
        write_json(root / f"{case}.json", result)


if __name__ == "__main__":
    for cid in ["C02209", "C03079"]:
        benchmark(Path(sys.argv[1]).resolve(), cid)
