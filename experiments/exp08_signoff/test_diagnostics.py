from pathlib import Path
import re
import unittest
from unittest.mock import patch

import run
import eco
import fifo
import parallel
from coordinate import q


class TestDiagnostics(unittest.TestCase):
    def test_memory_groups_disjoint_and_complete(self):
        cfg = q.read(q.V3/"m10/graph_only/E005/smoke.json")
        bodies = []
        for arm in fifo.ARMS:
            text = fifo.configuration(Path("a"), Path("b"), "axis_fifo", cfg, arm)
            bodies.append(text.split("[strategy")[0])
            groups = [re.compile(line[7:-1]) for line in text.splitlines() if line.startswith("group /")]
            self.assertEqual(len(groups), 22)
            for n in range(4096):
                self.assertEqual(sum(bool(g.fullmatch(f"mem[{n}][1]")) for g in groups), 1)
                self.assertTrue(groups[n//200].fullmatch(f"mem[{n}][9]"))
            self.assertTrue(groups[-1].fullmatch("status_depth_commit"))
        self.assertEqual(*bodies)

    def test_no_vote_or_unearned_cache(self):
        self.assertEqual(fifo.resolve({}, False), "NOT_STARTED")
        self.assertEqual(fifo.resolve({}, True), "INCOMPLETE")
        self.assertEqual(fifo.resolve(dict(smt="FAIL", pdr="PASS"), True), "FAIL")
        self.assertEqual(fifo.resolve(dict(smt="UNKNOWN", pdr="PASS (cached)"), True), "ERROR")
        self.assertEqual(fifo.resolve(dict(smt="PASS", pdr="PASS (cached)"), True), "PASS")
        self.assertEqual(fifo.resolve(dict(smt="TIMEOUT", pdr="PASS"), True), "PASS")
        self.assertEqual(fifo.resolve(dict(smt="ERROR", pdr="PASS"), True), "ERROR")

    def test_eco_metrics(self):
        text = """ECO_READY control AOI221_X2
Design area 141194 um^2 33% utilization.
Number of violations = 11.
Number of violations = 0.
ECO_FINAL control 1 0 0 0 8.784275 0.029733"""
        self.assertEqual(eco.parse(text,"control")["cap"], 1)
        self.assertEqual(eco.parse(text,"control")["drt"], 0)
        for wrong in (text.replace("8.784275","1e30"), text.replace("ECO_FINAL",""),
                      text.replace("control","split"), text+"\n[ERROR]"):
            with self.assertRaises(RuntimeError):
                eco.parse(wrong,"control")

    @patch.object(q, "reservations", return_value=7)
    def test_second_slot_reserves_memory_and_counts_flow_workers(self, _):
        mem = dict(current_gib=45, working_gib=40, high_gib=75, max_gib=80,
                   some_avg10=0, full_avg10=0)
        def choose(busy=2, extra=0, cooldown=0, live=parallel.UNITS[:1]):
            return parallel.decide(mem, busy, 140, 100, cooldown, extra, set(live), True)
        self.assertEqual(choose()[0], parallel.UNITS[1])
        self.assertIn("worker_limit", choose(busy=3)[1])
        self.assertIn("memory_reserve", choose(extra=9)[1])
        self.assertIn("cooldown", choose(cooldown=1)[1])
        self.assertIsNone(choose(live=parallel.UNITS)[0])
