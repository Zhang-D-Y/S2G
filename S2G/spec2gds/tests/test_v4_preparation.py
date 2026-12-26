"""Plan/gate bookkeeping tests; no paid transport is constructed."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
BASE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(BASE/'scripts'))
import alu_v4
from audit_alu_v3_protocol import rank
from s2g import protocol_v4, provider
from s2g.common import GateError, identity, read, write


class PreparationV4(unittest.TestCase):
    def test_policy_has_one_request_per_decision_and_neutral_goal(self):
        for design in alu_v4.DESIGNS:
            p=alu_v4.policy(design)
            self.assertEqual(p['budget']['model_requests'],8)
            self.assertEqual(p['budget']['query_calls'],0)
            self.assertEqual(p['budget']['query_chars'],0)
            self.assertEqual(p['compliance']['minimum_distinct'],6)
            for forbidden in ['A2','A3','recover','synthesis-rejected']:
                self.assertNotIn(forbidden,p['experiment']['goal_text'])
            self.assertEqual(p['provider']['thinking'],{'type':'disabled'})
            self.assertEqual(p['provider']['max_tokens'],8192)

    def test_offline_plan_freezes_shape_and_requires_new_live_authorization(self):
        with tempfile.TemporaryDirectory() as d:
            # Exercise the production manifest checks with isolated archive fixtures.
            component=Path(d)/'spec2gds'
            component.mkdir()
            for name in ('s2g','scripts','tests','configs','examples'):
                (component/name).symlink_to(BASE/name, target_is_directory=True)
            protocol=Path(d)/'docs/ALU_A2A3_Protocol_v4_EN.md'
            protocol.parent.mkdir()
            protocol.write_text('Offline test protocol')
            index=component/'runs/analysis/cache-index.json'
            for name in (index.name,'report.json','routed-projections.json','landscape-summary.json'):
                write(index.parent/name,{'fixture':name})
            root=Path(d)/'plan'
            with patch.object(alu_v4,'BASE',component), patch.object(alu_v4.alu_v3,'INDEX',index), \
                 patch.object(provider,'OpenAICompatible',side_effect=AssertionError('paid transport forbidden')):
                out=alu_v4.freeze(root)
                man=alu_v4.verify(root)
                self.assertIn(str(index),man['sources'])
                self.assertIn(str(root/'code_snapshot/s2g/controller_v4.py'),man['outputs'])
            self.assertFalse(out['live_authorized'])
            self.assertEqual(len(man['runs']),24)
            self.assertEqual(man['primary']['maximum_requests'],192)
            self.assertEqual(man['compliance_smoke']['maximum_requests'],16)
            self.assertEqual(man['compliance_smoke']['minimum_distinct_evaluated_per_run'],6)
            self.assertNotIn('cost_ledger',man)
            policy=Path(man['policies']['kleine32']['typed'])
            write(policy,dict(read(policy),policy_version='changed'))
            with self.assertRaisesRegex(GateError,'frozen file'):alu_v4.verify(root)

    def test_scripted_smoke_cannot_unlock_live_primary(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            write(root/'A2/workspace/loops/main/manifest.json',{
                'controller_version':'s2g.controller.v4','arm':'A2','provider':{'paid':False}})
            write(root/'A2/workspace/loops/main/state.json',{})
            with patch.object(alu_v4,'verify',return_value={}):
                with self.assertRaisesRegex(GateError,'paid live smoke'):alu_v4.live_compliance_gate('unused',root)

    def test_percentile_ties_are_explicit(self):
        self.assertEqual(rank(2,[1,2,2,4]),{'strict_percentile':25,'midrank_percentile':50})

    def live_gate_fixture(self, root):
        p=alu_v4.policy('kleine32');pp=root/'policy.json';write(pp,p)
        for arm in alu_v4.ARMS:
            folder=root/arm/'workspace/loops/main'
            man={'controller_version':'s2g.controller.v4','arm':arm,'provider':{'paid':True},
                 'cost_ledger':'fixture','policy':p,'manifest_sha256':'fixture',
                 'protocol':{'version':protocol_v4.VERSION,'response_schema':protocol_v4.response_schema('typed')}}
            state={'state':'FINAL_CONFIRMATION','attempts':[],'candidates':{}}
            for n in range(8):
                cid=f'c{n+1:04d}'
                state['attempts'].append({'candidate':cid,'outcome':'NO_GAIN','schema_compliant':True,
                                          'requests':[{'error':None}]})
                state['candidates'][cid]={'synth_run':'run-000'}
                req=provider.build_request(p['provider'],protocol_v4.SYSTEM,'fixture prompt')
                path=folder/f'proposals/p{n+1:03d}/request-01/request.json'
                write(path,{'request_id':str(n),'payload':req,'payload_sha256':identity(req),'transport':man['provider']})
                obj={'action':'alu','parent':'c0000','edits':[{'op':'set','dimension':'shifter','value':'reverse_left'}],
                     'hypothesis':'fixture'}
                write(path.with_name('response.json'),{'request_id':str(n),'reasoning_content':False,'error':None,
                                                       'content':json.dumps(obj)})
            write(folder/'manifest.json',man);write(folder/'state.json',state)
        return {'policies':{'kleine32':{'typed':str(pp)}},'registration_sha256':'fixture'}

    def test_gate_rechecks_replies_and_does_not_grant_authorization(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);plan=self.live_gate_fixture(root)
            with patch.object(alu_v4,'verify',return_value=plan),patch.object(alu_v4.controller,'Loop'):
                result=alu_v4.live_compliance_gate('fixture',root)
                self.assertTrue(result['primary_eligible']);self.assertFalse(result['authorization_granted'])
                response=root/'A2/workspace/loops/main/proposals/p001/request-01/response.json'
                write(response,dict(read(response),content='{"action":"stop","reason":"done"}'))
                result=alu_v4.live_compliance_gate('fixture',root)
                self.assertFalse(result['primary_eligible'])
                self.assertEqual(result['runs'][0]['compliance']['status'],'FAIL')

    def test_interrupted_smoke_cannot_unlock_primary(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);plan=self.live_gate_fixture(root)
            (root/'A2/workspace/loops/main/proposals/p008/request-01/response.json').unlink()
            with patch.object(alu_v4,'verify',return_value=plan),patch.object(alu_v4.controller,'Loop'):
                result=alu_v4.live_compliance_gate('fixture',root)
            self.assertFalse(result['primary_eligible'])
            self.assertEqual(result['runs'][0]['compliance']['status'],'INCONCLUSIVE')


if __name__=='__main__':unittest.main()
