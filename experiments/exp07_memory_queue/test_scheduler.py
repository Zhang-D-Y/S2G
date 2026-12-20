from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import unittest

import scheduler as q
import worker


class Stop(Exception):
    pass


class QueueTests(unittest.TestCase):
    def setUp(self):
        self.mem=dict(current_gib=45,working_gib=36,high_gib=75,max_gib=80,
                      some_avg10=0,full_avg10=0,high_events=0,oom_kills=0)

    def test_admission(self):
        self.assertEqual(q.admission(self.mem,3,150,100,0,0),[])
        self.assertIn("worker_limit",q.admission(self.mem,4,150,100,0,0))
        self.assertIn("memory_reserve",q.admission(self.mem,1,150,100,0,16))
        self.assertIn("memory_reserve",q.admission(dict(self.mem,working_gib=54),1,150,100,0,0))
        self.assertIn("near_memory_high",q.admission(dict(self.mem,current_gib=74),2,150,100,0,0))
        self.assertIn("pressure",q.admission(dict(self.mem,full_avg10=0.5),1,150,100,0,0))
        self.assertEqual(q.admission(self.mem,2,90,100,2,0),["disk_reserve","cooldown"])

    def test_priority(self):
        a,b,c,d=[q.Task("E005",5),q.Task("E005",10),q.Task("E004",5),q.Task("C00066")]
        cases=[a,b,c,d]
        self.assertEqual(q.choose(cases,{},set(),set(),False),a)
        self.assertIsNone(q.choose(cases,{}, {a,b},set(),False))
        self.assertEqual(q.choose(cases,{}, {a,b},set(),True),d)
        self.assertEqual(q.choose(cases,{a:1}, {b},set(),True),c)
        self.assertEqual(q.choose(cases,{a:1}, {b},{c},True),d)

    def test_live_units(self):
        text = (q.PREFIX+"E005_m5-1.service loaded active running test\n"+
                q.PREFIX+"C00199-1.service loaded failed failed test\n")
        with patch.object(q,"commands",return_value=text):
            self.assertEqual(q.live_units(),{q.PREFIX+"E005_m5-1.service"})

    def test_no_partial_strict(self):
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/"E005.json"
            q.write(path,dict(case_id="E005",status="accepted",strict_pass=True,sample=tmp))
            with self.assertRaises(RuntimeError):
                q.receipt(path)

    def test_wrong_owner(self):
        with TemporaryDirectory() as tmp,patch.object(q,"V3",Path(tmp)):
            task=q.Task("E005",5)
            q.write(task.work/"owner.json",{"case":"E005","batch":"unrelated"})
            with self.assertRaises(RuntimeError):
                q.archive_interrupt(task)
            self.assertTrue(task.work.is_dir())

    def test_handoff_and_restart(self):
        with TemporaryDirectory() as tmp, ExitStack() as stack:
            root=Path(tmp)
            for k in ("V2","V3","CONTROL"):
                d=root/k
                d.mkdir()
                stack.enter_context(patch.object(q,k,d))
                if k!="CONTROL":
                    q.write(d/"plan.json",{})
            parent=root/"old"
            q.write(parent/"progress.json",dict(status="running"))
            old=q.Task("E005")
            original=dict(case_id=old.cid,status="graph_only",strict_pass=False)
            q.write(parent/"receipts/E005.json",original)
            draining=[q.Task(f"C00{i}") for i in range(4)]
            cases=[q.Task("E005",5),q.Task("E005",10),old,*draining,q.Task("C005")]
            q.write(q.V2/"progress.json",dict(pid=5,updated_epoch=1))
            q.write(q.V3/"slots.json",dict(pid=5,heartbeat=1,draining={t.cid:str(t.receipt) for t in draining}))
            h=dict(parent=str(parent),in_flight=[],completed=["E005"])
            stack.enter_context(patch.object(q,"preflight",return_value=(cases,h,0)))
            stack.enter_context(patch.object(q,"memory",return_value=self.mem))
            stack.enter_context(patch.object(q,"reservations",return_value=0))
            stack.enter_context(patch.object(q.time,"sleep",side_effect=Stop))
            stack.enter_context(patch.object(q.time,"time",side_effect=iter(range(5000,15000,100))))
            live=set()
            stack.enter_context(patch.object(q,"live_units",side_effect=lambda:live))
            launch=stack.enter_context(patch.object(q,"launch",side_effect=lambda k,u:live.add(u)))
            def tick():
                with ExitStack() as scope,self.assertRaises(Stop):
                    q.coordinate(scope)
                return q.read(q.CONTROL/"progress.json")
            with ExitStack() as prior:
                q.lock(prior,q.V2/".lock")
                self.assertEqual(tick()["active_count"],4)
                launch.assert_not_called()
                q.write(draining[0].receipt,dict(case_id=draining[0].cid,status="failed"))
                self.assertEqual(tick()["active_count"],4)
                self.assertEqual(launch.call_args.args[0],"E005_m5")
                self.assertEqual(tick()["active_count"],4)
                self.assertEqual(launch.call_count,1)
                self.assertFalse(old.receipt.exists())
            for task in draining[1:]:
                q.write(task.receipt,dict(case_id=task.cid,status="failed"))
            result=tick()
            self.assertEqual(result["v2"]["completed"],5)
            self.assertEqual(q.read(old.receipt)["source_sha256"],q.digest(parent/"receipts/E005.json"))
            self.assertFalse(result["awaiting_v2_lock"])
            self.assertEqual(launch.call_args.args[0],"E005_m10")


if __name__=="__main__":
    unittest.main()
