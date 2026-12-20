import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock
from cross_r2g.core.utils import read_json, write_json, sha256_file, GateError
from repair import dispatch, margin_evidence, screen


class RepairTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.project = Path(tmp.name)
        self.run = self.project/"backend/RUN_001"
        for name in ("results","reports_orfs","logs"):
            (self.run/name).mkdir(parents=True)
        spef = self.run/"results/6_final.spef"
        spef.write_text("rcx")
        self.rcx = dict(status="complete",execution=dict(spef_sha256=sha256_file(spef)))
        self.ppa = dict(run_dir=str(self.run),orfs_status="complete",orfs_last_stage="finish",
                        summary=dict(timing=dict(max_cap_violations=0,max_slew_violations=0)))
        self.finish(0,0)

    def finish(self, cap, slew):
        (self.run/"reports_orfs/6_finish.rpt").write_text(
            f"max cap violation count {cap}\nmax slew violation count {slew}\n")

    def test_dispatch(self):
        for cap,slew in [(1,0),(0,1),(0,0)]:
            self.finish(cap,slew)
            self.ppa["summary"]["timing"].update(max_cap_violations=cap,max_slew_violations=slew)
            r=self.project/"reports"
            write_json(r/"ppa.json",self.ppa)
            write_json(r/"rcx.json",self.rcx)
            drc,lvs=Mock(),Mock()
            dispatch(self.project,self.run,drc,lvs)
            self.assertEqual((drc.call_count,lvs.call_count),(0,0) if cap+slew else (1,1))
            if cap+slew:
                for name in ("drc","lvs"):
                    self.assertEqual(read_json(r/f"{name}.json")["status"],"unmeasured")

    def test_evidence(self):
        for value in (None,False,0.0,-1,1):
            self.ppa["summary"]["timing"]["max_cap_violations"]=value
            self.assertEqual(screen(self.run,self.ppa,self.rcx),"unverified")
        self.ppa["summary"]["timing"]["max_cap_violations"]=0
        self.assertEqual(screen(self.run,self.ppa,{}),"unverified")
        self.assertEqual(screen(self.run,dict(self.ppa,run_dir="other"),self.rcx),"unverified")

    def test_margin(self):
        write_json(self.project/"smoke.json",dict(margin=5))
        log=self.run/"logs/5_1_grt.log"
        for line in ("repair_design -verbose","repair_design -verbose -cap_margin 50"):
            log.write_text(line)
            with self.assertRaises(GateError):
                margin_evidence(self.project,self.run)
        log.write_text("repair_design -verbose -cap_margin 5")
        margin_evidence(self.project,self.run)
