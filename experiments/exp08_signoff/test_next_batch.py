"""Check coverage and fail-closed behavior of the second diagnostic batch."""
from pathlib import Path
import tempfile
import unittest

import run
import chain_make
import eco_batch
import fifo_chain
import netprobe
from coordinate import q


class TestChain(unittest.TestCase):
    def test_restore_100_words_and_budget(self):
        cfg=q.read(q.V3/"m10/graph_only/E005/smoke.json")
        text=fifo_chain.configuration(Path("g"),Path("m"),"axis_fifo",cfg)
        self.assertEqual(text.count("group /"),41)
        self.assertEqual(text.count("pin axis_fifo.mem."),41)
        self.assertIn("timeout 12\n",text)
        self.assertIn("timeout 138\n",text)

    def test_chain_covers_all_targets_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            work=Path(tmp)
            names=["top.x", "top.mem.1", "top.y"]
            (work/"partition.list").write_text("".join(f"top {n} : x\n" for n in names))
            f=work/"summary_targets.list"
            lines=[f"strategies/{n}/pdr/status\n" for n in names]
            f.write_text("".join(lines))
            self.assertEqual(chain_make.targets(work),[s.strip() for s in lines])
            for wrong in [lines[1:],lines+[lines[0]],["../status\n"]+lines[1:]]:
                f.write_text("".join(wrong))
                with self.assertRaises(ValueError):
                    chain_make.targets(work)

    def test_cached_proof_is_not_a_fallback(self):
        self.assertEqual(fifo_chain.audit({"a":{"smt":"PASS","pdr":"PASS (cached)"},
                                          "b":{"smt":"TIMEOUT","pdr":"PASS"}}),["b"])
        with self.assertRaises(RuntimeError):
            fifo_chain.audit({"a":{"smt":"FAIL","pdr":"PASS"}})


class TestConnectivity(unittest.TestCase):
    def test_flat_preserves_all_checks(self):
        original=netprobe.base.DECK.read_text()
        updated=netprobe.flat_deck(original)
        self.assertEqual(original.split("# Antenna checks")[-1],updated.split("# Antenna checks")[-1])
        with self.assertRaises(ValueError):
            netprobe.flat_deck(original.replace("antenna_check(gate, metal10","missing(gate, metal10"))

    def test_diffusion_is_an_independent_probe(self):
        import connectivity_probe as probe
        db=probe.db
        layout=db.Layout()
        cell=layout.create_cell("test")
        for li,box in [(4,(0,0,100,50)),(1,(0,0,100,50)),(9,(45,-10,55,60)),
                       (10,(5,5,10,10)),(10,(80,5,85,10)),(11,(0,0,15,15)),(11,(75,0,90,15))]:
            cell.shapes(layout.layer(li,0)).insert(db.Box(*box))
        with tempfile.TemporaryDirectory() as tmp:
            g=Path(tmp)/"tiny.gds"
            layout.write(str(g))
            a,b=[probe.measure(g,cut) for cut in (False,True)]
            self.assertEqual((a["contacts"],b["contacts"]),(2,2))
            self.assertEqual([r["largest_by_contacts"][0]["contacts"] for r in (a,b)],[2,1])
            self.assertEqual(a["nets"]+1,b["nets"])

    def test_group_round_trip(self):
        import connectivity_probe as probe
        db=probe.db
        layout=db.Layout()
        top=layout.create_cell("top")
        gate=layout.create_cell("BUF")
        li=layout.layer(11,0)
        gate.shapes(li).insert(db.Box(0,0,200,100))
        for x in (0,120000):
            top.insert(db.CellInstArray(gate.cell_index(),db.Trans(x,10)),layout.properties_id({1:str(x)}))
        top.shapes(li).insert(db.Box(10,10,120040,80))
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)
            layout.write(str(p/"in.gds"))
            self.assertTrue(probe.group_layout(p/"in.gds",p/"out.gds")["exact_compare"])


class TestTransfer(unittest.TestCase):
    def test_swap_strength_and_pin_identity(self):
        lib=eco_batch.library()
        row="X ZN AOI221_X2 28.936 n {a/A b/A}"
        self.assertEqual(eco_batch.choose(row,lib,"upsize"),{"AOI221_X2":"AOI221_X4"})
        self.assertEqual(eco_batch.choose(row.replace("28.936","500"),lib,"upsize"),{})
        self.assertEqual(eco_batch.choose(row.replace("AOI221_X2","MACRO"),lib,"upsize"),{})
        self.assertEqual(eco_batch.choose(row,lib,"split"),{"AOI221_X2":"BUF_X1"})
        lib["AOI221_X4"]=(300,[])
        self.assertEqual(eco_batch.choose(row,lib,"upsize"),{})

    def test_no_anchor_names(self):
        tcl=eco_batch.script()
        self.assertNotIn("_111032_",tcl)
        self.assertNotIn("_028263_",tcl)
        self.assertIn("snapshot_drivers",tcl)
        self.assertIn("read_spef post.spef",tcl)


class TestTrim(unittest.TestCase):
    def test_only_closed_old_regular_files(self):
        import os
        import time
        import trim_cache as trim
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp).resolve()
            a=base/"old.odb"
            b=base/"read.spef"
            for f in (a,b,base/"recent.odb"):
                f.write_bytes(b"x"*trim.MIN_BYTES)
            for f in (a,b):
                os.utime(f,(1,1))
            (base/"link.odb").symlink_to(a)
            found=dict(trim.eligible(base,{".odb",".spef"},time.time()-1800))
            self.assertEqual(set(found),{a,b})
            with patch.object(trim,"candidates",return_value=found.items()), \
                 patch.object(trim,"opened_paths",return_value={b}), \
                 patch.object(trim,"resident",side_effect=lambda files: [(f,1) for f in files]), \
                 patch.object(trim.os,"posix_fadvise") as advise:
                self.assertEqual(trim.trim(dict(pid=os.getpid()))["files"],1)
                advise.assert_called_once()
            self.assertEqual(a.read_bytes(),b"x"*trim.MIN_BYTES)
