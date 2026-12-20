import re
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import run
from coordinate import q, decide
import formal
import layout


class TestAdmission(unittest.TestCase):
    mem=dict(current_gib=60,working_gib=35,high_gib=75,max_gib=80,some_avg10=0,full_avg10=0)

    def test_one_checker_with_three_flows(self):
        self.assertTrue(decide(self.mem,3,150,100,0,18,False,True)[0])
        self.assertFalse(decide(self.mem,4,150,100,0,18,False,True)[0])
        with patch.object(q,"reservations",return_value=9):
            first,reasons=decide(self.mem,3,150,100,0,0,True,True)
            self.assertFalse(first)
            self.assertIn("worker_limit",reasons)

    def test_memory_pressure_disk_and_stagger(self):
        for memory,free,delay,extra in [(self.mem,99,0,0),(self.mem,180,30,0),
                        (dict(self.mem,some_avg10=1.1),180,0,0),(self.mem,180,0,21)]:
            start,reasons=decide(memory,3,free,100,delay,extra,False,True)
            self.assertFalse(start)
            self.assertTrue(reasons)


class TestFormal(unittest.TestCase):
    def test_identifiers(self):
        cfg=q.read(q.V3/"m10/graph_only/E005/smoke.json")
        script=formal.configuration(Path("a.v"),Path("b.v"),"axis_fifo",cfg)
        self.assertEqual(script.count("clk2fflogic"),2)
        self.assertEqual(script.count("splitnets"),2)
        self.assertEqual(script.count("check -assert"),2)
        groups=[re.compile(s[7:-1]) for s in script.splitlines() if s.startswith("group /")]
        self.assertEqual(len(groups),41)
        for n in range(4096):
            self.assertEqual(sum(bool(g.fullmatch(f"mem[{n}][9]")) for g in groups),1)

    def test_partial_pass_cannot_promote(self):
        with tempfile.TemporaryDirectory() as tmp:
            work=Path(tmp)
            (work/"PASS").touch()
            (work/"partition.list").write_text("top.a\ntop.b\n")
            (work/"partitions").mkdir()
            for p in ("top.a","top.b"):
                (work/"partitions"/(p+".json")).touch()
                d=work/"strategies"/p/"pdr"
                d.mkdir(parents=True)
                (d/"status").write_text("PASS")
            job=dict(timed_out=False,exit_code=0,solve_s=1)
            log=work/"eqy.log"
            log.write_text("Successfully proved equivalence of partition top.a\nSuccessfully proved designs equivalent\n")
            self.assertFalse(formal.classify(work,log,job,work)["proven"])
            log.write_text(log.read_text()+"Successfully proved equivalence of partition top.b\n")
            self.assertTrue(formal.classify(work,log,job,work)["proven"])
            (d/"status").write_text("TIMEOUT")
            result=formal.classify(work,log,job,work)
            self.assertFalse(result["proven"])
            self.assertEqual(result["partitions_proved"],1)
            self.assertEqual(result["status"],"PARTITION_TIMEOUT")

    def test_controls(self):
        root=run.ROOT/"eqy_v1/controls"
        if not root.exists():
            self.skipTest("live EQY receipts not available")
        for name in ("async","memory","bad_clock","bad_reset","bad_data","bad_addr"):
            doc=q.read(root/name/"result.json")
            self.assertEqual(doc["status"],"PARTITION_FAILED" if name.startswith("bad_") else "PASS")


class TestLayout(unittest.TestCase):
    def test_antenna_completeness(self):
        text=(q.V3/"checker/C02209_frozen.log").read_text()
        self.assertTrue(layout.antenna_complete(text))
        self.assertFalse(layout.antenna_complete(text.replace("lydrc:385","lydrc:376")))
        self.assertFalse(layout.antenna_complete(text.split("Writing report database:")[0]))

    def test_compare_rejects_extra_shape(self):
        import vias
        db=vias.db
        with tempfile.TemporaryDirectory() as tmp:
            src=Path(tmp)/"in.gds"
            dest=Path(tmp)/"out.gds"
            original=db.Layout()
            top=original.create_cell("top")
            leaf=original.create_cell("VIA_leaf")
            std=original.create_cell("DFF")
            li=original.layer(10,0)
            leaf.shapes(li).insert(db.Box(3,4,7,9))
            std.shapes(li).insert(db.Box(4,5,7,8))
            for i in range(4):
                top.insert(db.CellInstArray(leaf.cell_index(),db.Trans(i,True,i*20,100)))
            top.insert(db.CellInstArray(std.cell_index(),db.Trans(120,130)),original.properties_id({1:"ff"}))
            original.write(str(src))
            self.assertEqual(vias.expand(src,dest)["via_instances"],4)
            ref=db.Layout()
            ref.read(str(dest))
            self.assertEqual(next(ref.top_cell().each_inst()).properties(),{1:"ff"})
            ref.top_cell().shapes(ref.layer(10,0)).insert(db.Box(1,1,4,4))
            with self.assertRaises(ValueError):
                vias.check_layout(ref.top_cell(),dest)


if __name__=="__main__":
    unittest.main()
