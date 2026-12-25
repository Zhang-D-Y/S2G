"""One-core development census. Cache the pre-techmap top modules only transiently."""
import argparse
import gzip
import json
import os
from pathlib import Path
import tempfile
import time
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cross_r2g.adapters.workspace_paths import BoundPaths
from cross_r2g.core.utils import read_json, sha256_file, write_json
from cross_r2g.rewrites.mux_shifter_region import elaborate_to_rtlil_json

CORPORA = ("r2g_ng45_1000_v2", "r2g_ng45_large_v2")


def elaborate(cache, yosys):
    cache.mkdir(parents=True, exist_ok=False)
    samples = [(c, d) for c in CORPORA for d in sorted((ROOT/"data/raw"/c/"samples").iterdir()) if d.is_dir()]
    start = time.monotonic()
    with (cache/"manifest.jsonl").open("x") as out:
        for i, (corpus, folder) in enumerate(samples, 1):
            v = folder/"generic.v"
            row = dict(corpus=corpus, case_id=folder.name)
            try:
                receipt = read_json(folder/"sample_receipt.json")
                top = receipt["case"]["top"]
                row.update(top=top, family=receipt["case"]["family"], sha256=sha256_file(v))
                with tempfile.TemporaryDirectory(dir=cache) as tmp:
                    doc = elaborate_to_rtlil_json(yosys, [v], top, Path(tmp)/"m.json", tmp, timeout_s=90)
                    mod = doc["modules"][top]
                    row["module_count"] = len(doc["modules"])
                    name = f"{corpus}_{folder.name}.json.gz"
                    with gzip.open(cache/name, "wb", compresslevel=1) as f:
                        f.write(json.dumps({"ports":mod["ports"],"cells":mod["cells"]}, separators=(",",":")).encode())
                    row["cache"] = name
                    del doc, mod
            except Exception as e:
                row["error"] = str(e)[-300:]
            print(json.dumps(row), file=out, flush=True)
            if i%100 == 0 or i==len(samples):
                print(i,len(samples),round(time.monotonic()-start,1),flush=True)


def summarize(cache, output):
    from census_mux_shifter_regions import _count_mux_addsub_cones, _count_shift_to_mux_cones
    from cross_r2g.rewrites.mux_arithmetic import match_arithmetic_regions
    from cross_r2g.rewrites.mux_shifter_region import match_mux_shifter_regions
    rows = []
    for line in (cache/"manifest.jsonl").read_text().splitlines():
        row = json.loads(line)
        rows.append(row)
        if "error" in row:
            continue
        with gzip.open(cache/row.pop("cache")) as f:
            mod = json.load(f)
        doc = {"modules": {row["top"]: mod}}
        counts = _count_mux_addsub_cones(doc, row["top"])
        counts["shift_to_mux"] = _count_shift_to_mux_cones(doc, row["top"])
        if any(c["type"] in ("$shl", "$shr") for c in mod["cells"].values()):
            shifts = match_mux_shifter_regions(doc, row["top"])
        else:
            shifts = []
        counts["strict_mux_shift"] = len(shifts)
        row["shift_regions"] = [r.to_metadata() for r in shifts]
        regions = match_arithmetic_regions(mod)
        row["regions"] = [
            dict(key=r.key, native=r.native, operation=r.operation, selected_port=r.selected_port,
                 width=r.width, cells=r.cells, dynamic_common=any(type(x) is int for x in r.common),
                 dynamic_choices=all(any(type(x) is int for x in v) for v in (r.a,r.b))) for r in regions
        ]
        counts["strict_shared"] = sum(r.native=="shared" for r in regions)
        counts["strict_duplicated"] = len(regions)-counts["strict_shared"]
        counts["strict_either"] = len(regions)
        counts["strict_all_dynamic"] = sum(r["dynamic_common"] and r["dynamic_choices"] for r in row["regions"])
        row["counts"] = counts
        row["top_cells"] = len(mod["cells"])
        del doc, mod
    def summary(group):
        valid = [r for r in group if "counts" in r]
        result = dict(samples=len(group), failures=len(group)-len(valid),
                      distinct_family_labels=len({r["family"] for r in valid}))
        for key in valid[0]["counts"] if valid else []:
            hits = [r for r in valid if r["counts"][key]]
            result[key] = dict(regions=sum(r["counts"][key] for r in hits),
                               samples=len(hits), families=len({r["family"] for r in hits}))
        return result
    by_corpus = {c: summary([r for r in rows if r["corpus"]==c]) for c in CORPORA}
    result = dict(schema="cross_r2g.mux_arithmetic.top.v1", summary=summary(rows), by_corpus=by_corpus,
                  scope="top module only, one edit at a time, structural eligibility only",
                  samples=rows)
    write_json(output, result)
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    if args.out.exists():
        ap.error("choose a fresh --out")
    with tempfile.TemporaryDirectory() as tmp:
        cache = Path(tmp)/"modules"
        elaborate(cache, BoundPaths.load().resolve_pinned_tools()["YOSYS_EXE"])
        summarize(cache, args.out)
