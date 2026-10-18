"""Live-launch guard regressions; no real network or EDA calls."""
import copy
import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import collect_alu_v3 as c
from s2g.common import GateError


class CollectorGuards(unittest.TestCase):
    def setUp(self):
        self.cfg={'base_url':'https://api.deepseek.com','model':'deepseek-flash','max_tokens':8192,
                  'thinking':{'type':'disabled'},'temperature':1.0,'transport_retries':0}
        self.request={k:v for k,v in self.cfg.items() if k not in ('base_url','transport_retries')}
        self.ledger={'ceiling':10.0,'entries':{'x':{'owner':'loop','status':'RESERVED','reserved':.2,'actual':None}},
                     'pricing':{'input_cache_hit':.04,'input_cache_miss':2.,'output':8.,'per_tokens':1000000,'overhead_tokens':1024}}

    def test_exact_frozen_request_with_a_cost_reservation_is_admitted(self):
        c.check_request(self.cfg,self.request,self.ledger,'loop')

    def test_thinking_or_model_or_token_changes_are_rejected(self):
        for patch in ({'thinking':{'type':'enabled'}},{'model':'deepseek-v4-pro'},{'max_tokens':16384},{'temperature':0}):
            with self.assertRaises(GateError):c.check_request(self.cfg,dict(self.request,**patch),self.ledger,'loop')

    def test_unreserved_or_foreign_requests_are_rejected(self):
        with self.assertRaises(GateError):c.check_request(self.cfg,self.request,self.ledger,'foreign')
        self.ledger['entries']={}
        with self.assertRaises(GateError):c.check_request(self.cfg,self.request,self.ledger,'loop')

    def test_retry_and_endpoint_changes_are_rejected(self):
        for patch in ({'transport_retries':1},{'base_url':'https://other.invalid'}):
            with self.assertRaises(GateError):c.check_request(dict(self.cfg,**patch),self.request,self.ledger,'loop')

    def test_global_request_and_currency_ceilings_are_checked(self):
        self.ledger['entries']={str(i):{'owner':'loop','status':'RESERVED','reserved':.001,'actual':None} for i in range(385)}
        with self.assertRaises(GateError):c.check_request(self.cfg,self.request,self.ledger,'loop')
        self.ledger['entries']={'x':{'owner':'loop','status':'RESERVED','reserved':10.01,'actual':None}}
        with self.assertRaises(GateError):c.check_request(self.cfg,self.request,self.ledger,'loop')

    def test_no_cold_loop_starts_after_request_or_output_allowance_is_exhausted(self):
        import tempfile
        from s2g.common import write
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'policy.json';write(p,{'provider':self.cfg})
            man={'budget':{'request_ceiling':384},'runs':[{'policy':str(p)}]}
            self.assertIsNone(c.launch_gate(man,self.ledger))
            self.ledger['entries']['x']['reserved']=9.95
            self.assertEqual(c.launch_gate(man,self.ledger),'global_currency_ceiling')
            self.ledger['entries']={str(i):{} for i in range(384)}
            self.assertEqual(c.launch_gate(man,self.ledger),'global_request_ceiling')


if __name__=='__main__':unittest.main()
