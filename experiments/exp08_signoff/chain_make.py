#!/usr/bin/python3 -I
"""Serve only EQY's top-level make invocation. Reuse its unmodified recipes."""
import os
from pathlib import Path
import re
import sys


def targets(work):
    tasks = (work/"summary_targets.list").read_text().splitlines()
    parts = [line.split()[1] for line in (work/"partition.list").read_text().splitlines()]
    if not tasks or len(set(parts)) != len(parts) or any(
            not re.fullmatch(r"strategies/[a-zA-Z0-9_.]+/pdr/status", t) for t in tasks):
        raise ValueError("unexpected or empty EQY targets")
    if sorted(parts) != sorted(t.split("/")[1] for t in tasks):
        raise ValueError("target coverage mismatch")
    # Exercise both a non-memory chain and a RAM job at the start of the run.
    left = sorted(t for t in tasks if ".mem." not in t)
    right = sorted(set(tasks)-set(left))
    return [group[i] for i in range(max(len(left),len(right))) for group in (left,right) if i<len(group)]


def main(args):
    if len(args)!=6 or args[:3]!=["-k","-j2","-C"] or args[4:]!=["-f","strategies.mk"]:
        raise ValueError(f"unexpected EQY make command {args}")
    work = Path(args[3])
    tasks = targets(work)
    print("Partition-local scheduling", len(tasks), flush=True)
    # The inner make sees only the final target of ONE partition. An unresolved
    # first strategy is followed immediately by PDR in the same worker slot.
    lines = ["all: "+" ".join(f"p{i}" for i in range(len(tasks))),
             "\t@/usr/bin/make -f strategies.mk summary"]
    for i, task in enumerate(tasks):
        lines.extend([f"p{i}:",f"\t@/usr/bin/make --no-print-directory -f strategies.mk {task}"])
    (work/"chains.mk").write_text("\n".join(lines)+"\n")
    os.execv("/usr/bin/make", ["make","-k","-j2","-C",str(work),"-f","chains.mk"])


if __name__=="__main__":
    main(sys.argv[1:])
