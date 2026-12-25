"""Single-core, one-region-per-parent development check. No ORFS or routing."""
import argparse
import json
import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cross_r2g.adapters.workspace_paths import BoundPaths
from cross_r2g.core.utils import read_json, require, run_checked_job, sha256_file, write_json, yosys_quote
from cross_r2g.frontend.netlist_graph import MappedNetlist, parse_liberty_cells
from cross_r2g.rewrites.mux_arithmetic import match_arithmetic_regions, replace_arithmetic_region
from cross_r2g.rewrites.mux_shifter_region import elaborate_to_rtlil_json


def check(row, folder, yosys, lib, library, result, short):
    v = ROOT/"data/raw"/row["corpus"]/"samples"/row["case_id"]/"generic.v"
    top = row["top"]
    require(sha256_file(v) == row["sha256"], "source changed since census")
    doc = elaborate_to_rtlil_json(yosys, [v], top, folder/"input.json", folder)
    r = match_arithmetic_regions(doc["modules"][top])[0]
    require(r.key == row["regions"][0]["key"], "region drift")
    result.update(region=r.key, width=r.width, operation=r.operation, native=r.native)
    forms = ("shared", "duplicated")
    # Both sides use identical RTLIL serialization, hierarchy, and cone names.
    for form in forms:
        parent, cone = replace_arithmetic_region(doc, top, r, form)
        (folder/"cone.v").write_text(cone)
        (folder/"parent.json").write_text(json.dumps(parent))
        run_checked_job([yosys, "-q", "-p",
                         f"read_json parent.json; read_verilog cone.v; hierarchy -check -top {top}; "
                         f"flatten; opt_clean; check -assert; write_verilog -noattr {form}.v"],
                        folder, folder/"emit.log", timeout=30)
    for form in forms:
        result[form] = dict(sha256=sha256_file(folder/f"{form}.v"))
        stash = ""
        for label, source in (("gold", v), ("gate", folder/f"{form}.v")):
            stash += (f"read_verilog -sv {yosys_quote(source)}; prep -flatten -top {top}; "
                      f"rename {top} {label}; design -stash {label}; ")
        opts = "-short -undef" if short else "-undef"
        ys = (stash + "design -copy-from gold gold; design -copy-from gate gate; "
              f"equiv_make gold gate equiv; hierarchy -top equiv; equiv_simple {opts}; equiv_status -assert")
        log = folder/"equiv.log"
        result[form]["proof"] = "unproven"
        run_checked_job([yosys, "-p", ys], folder, log, timeout=10 if short else 20,
                        evidence="Equivalence successfully proven!")
        result[form]["proof"] = "pass"
    for form in forms:
        ys = (f"read_verilog -sv {form}.v; synth -top {top} -flatten; "
              f"dfflibmap -liberty {yosys_quote(lib)}; abc -D 1200 -liberty {yosys_quote(lib)}; "
              f"opt_clean -purge; read_liberty -lib {yosys_quote(lib)}; check -assert; "
              f"tee -q -o stat.json stat -json -liberty {yosys_quote(lib)}; write_json mapped.json")
        run_checked_job([yosys, "-q", "-p", ys], folder, folder/"synth.log", timeout=45)
        net = MappedNetlist(read_json(folder/"mapped.json"), top, library)
        require(not net.unknown and all(c["type"] in library for c in net.cells.values()), f"incomplete mapping {net.unknown}")
        stat = next(iter(read_json(folder/"stat.json")["modules"].values()))
        require(stat.get("area", 0) > 0, "area unavailable")
        result[form].update(area_um2=stat["area"], fingerprint=net.fingerprint(), cells=len(net.cells))
    result["status"] = ("distinct" if result["shared"]["fingerprint"] !=
                        result["duplicated"]["fingerprint"] else "collapsed")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("report", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--short", action="store_true", help="Cut proofs at prior equivalence points, 10s per form")
    args = ap.parse_args()
    require(not args.out.exists(), "use a fresh parent report")
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    pins = BoundPaths.load().resolve_pinned_tools()
    yosys = Path(pins["YOSYS_EXE"])
    lib = Path(pins["ORFS_ROOT"])/"flow/platforms/nangate45/lib/NangateOpenCellLibrary_typical.lib"
    library = parse_liberty_cells(lib)
    rows = [r for r in read_json(args.report)["samples"] if r.get("regions")]
    report = dict(census_sha256=sha256_file(args.report), yosys_sha256=sha256_file(yosys),
                  liberty_sha256=sha256_file(lib), abc_period_ps=1200,
                  short=args.short, scope="first structural match per 1000_v2 parent, equiv_simple -undef against original; no PnR",
                  results=[])
    for row in rows:
        if row["corpus"] != "r2g_ng45_1000_v2":
            continue
        result = {k: row[k] for k in ("case_id", "family", "top")}
        report["results"].append(result)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            try:
                check(row, folder, yosys, lib, library, result, args.short)
            except Exception as exc:
                result.update(status="unresolved", error=str(exc).replace(tmp, "<work>"))
                for log in folder.glob("*.log"):
                    if log.name in str(exc):
                        result["diagnostic"] = log.read_text(errors="replace")[-500:].replace(tmp, "<work>")
                        result["timed_out"] = read_json(str(log)+".job.json")["timed_out"]
        write_json(args.out, report)
        print(result["case_id"], result["status"], result.get("error",""), flush=True)


if __name__ == "__main__":
    main()
