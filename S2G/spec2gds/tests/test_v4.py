"""Offline protocol tests. Stub PPA and scripted draws are not live-model results."""
import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from s2g import alu, controller_v4 as v4, generation, protocol_v4 as protocol, provider
from s2g.common import GateError, read, write
from test_hybrid import AluWS, IR, VOCAB, proposal, item
from test_loop import Crash
from test_v3 import p3


def p4(n=8):
    p = p3(n)
    p['controller_version'] = v4.VERSION
    p['budget'].update(model_requests=n, query_calls=0, query_chars=0)
    p['provider']['transport_retries'] = 0
    p['compliance'] = {'minimum_distinct': (3*n+3)//4}
    # Deliberately hostile old metadata must never reach the prompt.
    p['experiment'] = {'goal_text': 'Only A3 sees physical evidence. Recover synthesis-rejected candidates; A2 is blind.'}
    return p


class V4(unittest.TestCase):
    def start(self, root, arm='A3', replies=None, n=8, ws=None, policy=None):
        ws = ws or AluWS(root)
        transport = (generation.RandomTransport('random_independent_sampling', 7) if replies is None
                     else provider.Scripted([item(x) if isinstance(x, dict) and 'action' in x else x for x in replies]))
        write(root/'policy.json', policy or p4(n))
        v4.init(root, 'L', arm, root/'policy.json', transport, ws)
        return v4.Loop(root, 'L', transport, ws)

    def prompts(self, root):
        return [read(p)['payload']['messages'][1]['content'] for p in
                sorted((root/'loops/L/proposals').glob('*/request-*/request.json'))]

    def test_single_response_schema_per_mode(self):
        for mode, actions in [('typed', ['alu']), ('hybrid', ['alu', 'submit']), ('freeform', ['submit'])]:
            schema = protocol.response_schema(mode)
            branches = schema.get('oneOf', [schema])
            self.assertEqual([b['properties']['action']['const'] for b in branches], actions)
            for obj in [{'action':'stop','reason':'done'}, {'action':'query','query_type':'timing_path'}]:
                with self.assertRaises(GateError): protocol.parse(json.dumps(obj), mode)
        protocol.parse(json.dumps(proposal()), 'typed')
        with self.assertRaises(GateError): protocol.parse(json.dumps({'action':'submit','rtl':'x','hypothesis':'h'}), 'typed')

    def test_strict_json_rejects_fences_prose_duplicate_keys_and_nan(self):
        good = json.dumps(proposal())
        for text in ['```json\n'+good+'\n```', 'Here: '+good, good+' trailing',
                     good[:-1]+',"action":"alu"}', good.replace('"h"', 'NaN'), json.dumps(dict(proposal(), extra=1))]:
            with self.subTest(text=text), self.assertRaises(GateError): protocol.parse(text, 'typed')

    def test_fixed_eight_decisions_do_not_end_on_gain_and_final_routes_are_fresh(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d);loop = self.start(root);state = loop.run()
            self.assertEqual(state['state'], 'COMPLETE')
            self.assertEqual(loop.usage()['model_requests'], 8)
            self.assertEqual(len(state['attempts']), 8)
            summary = read(root/'loops/L/summary.json')
            self.assertEqual(summary['compliance']['status'], 'PASS')
            self.assertEqual(summary['compliance']['distinct_evaluated'], 8)
            self.assertEqual(summary['controller_version'], v4.VERSION)
            self.assertTrue(all(x['fresh'] and x['matches_search'] for x in state['final']['fresh_confirmation'].values()))

    def test_arm_neutral_prompt_and_same_parent_pool_schedule_except_evidence(self):
        with tempfile.TemporaryDirectory() as d:
            texts, schedules = {}, {}
            for arm in ('A2', 'A3'):
                root=Path(d)/arm;loop=self.start(root,arm=arm);loop.run()
                texts[arm]=self.prompts(root);schedules[arm]=loop.ws.evals
                for text in texts[arm]:
                    for leaked in ['Only A3', 'blind', 'Recover synthesis-rejected', 'action=submit', '"const": "submit"',
                                   '"action":"stop"', 'query_catalog', 's2g.query']:
                        self.assertNotIn(leaked,text)
                packet=read(root/'loops/L/proposals/p008/packet.json')
                self.assertNotIn('query_catalog',packet)
                self.assertEqual('final_route' in json.dumps(packet), arm=='A3')
            self.assertEqual(schedules['A2'],schedules['A3'])
            for a,b in zip(texts['A2'],texts['A3']):
                def outside_packet(s):
                    head,tail=s.split('# Evidence supplied automatically\n',1)
                    return head+tail.split('# Previous decisions\n',1)[1]
                self.assertEqual(outside_packet(a),outside_packet(b))

    def test_real_small_slack_is_retained_without_old_experiment_goal(self):
        class Cliff(AluWS):
            def values(self,cid):
                area,_,pa,ps,key=super().values(cid)
                return area,.017,pa,ps,key
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);loop=self.start(root,n=1,ws=Cliff(root));loop.run()
            self.assertIn('0.017',self.prompts(root)[0])
            self.assertNotIn('Only A3',self.prompts(root)[0])

    def test_forbidden_replies_are_charged_but_cannot_stop_the_loop(self):
        replies=[{'action':'stop','reason':'already good'}, {'action':'query','query_type':'timing_path'},
                 {'action':'submit','rtl':'module x; endmodule','hypothesis':'h'}]+[proposal()]*5
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);loop=self.start(root,replies=replies);loop.run()
            result=read(root/'loops/L/summary.json')['compliance']
            self.assertEqual(result['requests'],8)
            self.assertEqual(result['schema_errors'],3)
            self.assertEqual(result['status'],'FAIL')
            self.assertEqual(len(loop.ws.order),2)  # baseline plus one unique valid proposal

    def test_duplicates_cannot_pass_compliance(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);loop=self.start(root,replies=[proposal()]*8);loop.run()
            c=read(root/'loops/L/summary.json')['compliance']
            self.assertEqual(c['requests'],8);self.assertEqual(c['schema_errors'],0)
            self.assertEqual(c['distinct_evaluated'],1);self.assertEqual(c['status'],'FAIL')

    def test_compliance_does_not_require_an_optimization_gain(self):
        class NoGain(AluWS):
            def values(self,cid):
                _,_,_,_,key=super().values(cid)
                return 100.,1.,200.,1.,key
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);loop=self.start(root,ws=NoGain(root));loop.run()
            summary=read(root/'loops/L/summary.json')
            self.assertEqual(summary['compliance']['status'],'PASS')
            self.assertEqual(summary['final']['label'],'ORIGINAL_RETAINED')

    def test_transport_failure_is_inconclusive(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);loop=self.start(root,n=1,replies=[{'error':'offline simulated timeout'}]);loop.run()
            self.assertEqual(read(root/'loops/L/summary.json')['compliance']['status'],'INCONCLUSIVE')

    def test_returned_response_crash_is_replayed_without_resend(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);loop=self.start(root,n=1,replies=[proposal()]);original=loop.goto
            def crash(state,**why):
                if state=='FREEZE_CANDIDATE': raise Crash('before atomic response commit')
                original(state,**why)
            with patch.object(loop,'goto',side_effect=crash),self.assertRaises(Crash): loop.run()
            resumed=v4.Loop(root,'L',provider.Scripted([]),loop.ws);resumed.run()
            self.assertEqual(resumed.usage()['model_requests'],1)
            self.assertEqual(resumed.state['attempts'][0]['outcome'],'PROMOTED')
            self.assertEqual(read(root/'loops/L/summary.json')['compliance']['status'],'PASS')

    def test_allocation_policy_rejects_hidden_early_stop_or_query_channels(self):
        for kind in ('query','requests','early_stop','physical','threshold'):
            with self.subTest(kind=kind),tempfile.TemporaryDirectory() as d:
                p=p4()
                if kind=='query': p['budget']['query_calls']=1
                elif kind=='requests': p['budget']['model_requests']=16
                elif kind=='early_stop': p['stop']['max_consecutive_no_change']=3
                elif kind=='physical': p['physical']['search_quota']=1
                else: p['compliance']['minimum_distinct']=0
                with self.assertRaises(GateError): self.start(Path(d),policy=p)


if __name__=='__main__': unittest.main()
