"""Two diagnostic services share Exp07's four slots, stagger and memory budget."""
import time
from contextlib import ExitStack
from coordinate import HERE, ROOT, LIMIT, BASE_ADMIT, BASE_PUBLISH, UNIT, q

UNITS = (UNIT, "crossr2g-checker-v4b.service")


def active_units():
    rows = q.commands("systemctl", "--user", "list-units", "--all", "--plain",
                      "--no-legend", "--no-pager", "--full", *UNITS)
    return {cols[0] for cols in map(str.split, rows.splitlines())
            if cols and cols[0] in UNITS and cols[2] not in ("failed", "inactive")}


def next_plan():
    return next((p for p in sorted(ROOT.glob("*/plan.json"))
                 if not (p.parent/"started.json").exists()), None)


def decide(mem, busy, free, minimum, cooldown, reserved, live, plan):
    occupied = busy + len(live)
    reserved += q.reservations([], live)
    if plan and len(live) < len(UNITS):
        reasons = BASE_ADMIT(mem, occupied, free, minimum, cooldown, reserved+LIMIT-q.RESERVE)
        if not reasons:
            return next(u for u in UNITS if u not in live), ["checker_dispatch"]
        return None, reasons
    return None, BASE_ADMIT(mem, occupied, free, minimum, cooldown, reserved)


def launch(plan, unit):
    spec = q.read(plan)
    q.verify(spec["code"])
    q.require(not (plan.parent/"started.json").exists(), "duplicate diagnostic")
    q.write(plan.parent/"started.json", dict(epoch=time.time(), plan_sha256=q.digest(plan), unit=unit))
    q.commands("systemd-run", "--user", "--collect", "--unit="+unit,
               "--working-directory="+str(q.REPO), "--property=KillMode=control-group",
               f"--property=MemoryMax={LIMIT}G",
               "--property=StandardOutput=append:"+str(plan.parent/"worker.log"),
               "--property=StandardError=inherit", "/usr/bin/env", "-u", "PYTHONHOME",
               "-u", "PYTHONPATH", str(q.GRAPH_PYTHON), "-B", "-u", str(HERE/"run.py"), str(plan))


class Coordinator:
    def __init__(self):
        self.last = max([q.read(p)["epoch"] for p in ROOT.glob("*/started.json")]+[0])

    def admit(self, mem, busy, free, minimum, cooldown, reserved):
        self.live = active_units()
        plan = next_plan()
        self.delay = max(cooldown, self.last+q.DELAY-time.time())
        unit, reasons = decide(mem, busy, free, minimum, self.delay, reserved, self.live, plan)
        if unit:
            launch(plan, unit)
            self.last = time.time()
            self.delay = q.DELAY
            self.live.add(unit)
        return reasons

    def publish(self, *args):
        status = BASE_PUBLISH(*args)
        path = q.CONTROL/"progress.json"
        progress = q.read(path)
        diagnostics = {}
        for p in sorted(ROOT.glob("*/plan.json")):
            start = p.parent/"started.json"
            file = p.parent/"progress.json"
            unit = q.read(start).get("unit", UNIT) if start.exists() else None
            state = q.read(file) if file.exists() else dict(stage="starting" if unit else "pending")
            if unit and unit not in self.live and state["stage"] not in ("complete", "error"):
                state = dict(stage="needs_review", last=state)
            diagnostics[p.parent.name] = state
        for unit in self.live:
            name = unit.removesuffix(".service").removeprefix("crossr2g-")
            progress["active"][name] = "rechecking"
            progress["running_units"][name] = unit
            progress["status"] = "running"
        progress["active_count"] += len(self.live)
        progress["extra_gib"] = round(progress["extra_gib"]+q.reservations([], self.live), 3)
        progress["checker_v4"] = diagnostics
        progress["cooldown_s"] = round(max(0, self.delay))
        pending = next_plan()
        progress["next_checker"] = pending.parent.name if pending else None
        q.write(path, progress)
        return "running" if self.live or pending else status


if __name__ == "__main__":
    with ExitStack() as stack:
        q.lock(stack, q.CONTROL/".lock")
        scheduler = Coordinator()
        q.admission = scheduler.admit
        q.publish = scheduler.publish
        q.coordinate(stack)
