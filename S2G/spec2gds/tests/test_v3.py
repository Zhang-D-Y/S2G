"""v3 information separation, complete history, fresh confirmation and cache guards."""
import copy
import json
import tempfile
import unittest
import importlib.util
from pathlib import Path
from unittest.mock import patch
from s2g import controller_v3 as v3, feedback_v3 as fb3, measured_cache as cache, provider
from s2g.common import GateError, digest, read, write
from test_hybrid import AluWS, IR, VOCAB, proposal, item
from test_loop import policy

SCRIPT=Path(__file__).resolve().parents[1]/'scripts/alu_v3.py'
sys_path=str(SCRIPT.parent)
import sys
if sys_path not in sys.path:sys.path.insert(0,sys_path)
import alu_v3


def p3(n=4):
    p = policy(candidate_submissions=n, model_requests=2*n, physical_evaluations=n+3)
    p.update(controller_version='s2g.controller.v3', generation={'mode': 'typed', 'ir': IR, 'vocabulary': VOCAB,
        'max_edits_per_proposal': 4, 'parent_policy': 'validated_typed_pool'},
        final_selection={'kind': 'routed_pool', 'min_rel_area_improvement': .005})
    p['feedback'].update(packet_chars=28000, generation_chars=24000)
    p['physical'] = {'baseline': True, 'final': True, 'search_schedule': 'first_eligible', 'search_quota': n}
    p['stop']['max_consecutive_no_change'] = n+1
    return p


class V3(unittest.TestCase):
    def run_arm(self, root, arm, ws=None):
        ws = ws or AluWS(root)
        replies = [proposal(), proposal('c0001', [{'op': 'set', 'dimension': 'shifter', 'value': 'reverse_left'}]),
                   proposal('c0002', [{'op': 'set', 'dimension': 'select', 'value': 'and_or'}]),
                   {'action': 'stop', 'reason': 'offline fixture'}]
        tr = provider.Scripted([item(x) for x in replies]);p = p3()
        write(root / 'policy.json', p)
        v3.init(root, 'L', arm, root / 'policy.json', tr, ws)
        loop = v3.Loop(root, 'L', tr, ws)
        return loop, loop.run(), ws

    def test_all_prior_candidates_and_unpromoted_parents_are_visible_without_cross_arm_leak(self):
        with tempfile.TemporaryDirectory() as d:
            schedules = {}
            for arm in ('A2', 'A3'):
                root = Path(d)/arm;loop, st, ws = self.run_arm(root, arm)
                self.assertEqual(st['state'], 'COMPLETE')
                self.assertEqual(st['final']['label'], 'ACCEPTED_IMPLEMENTATION')
                packet = read(root/'loops/L/proposals/p004/packet.json')
                self.assertEqual([c['candidate_id'] for c in packet['evaluated_candidates']], ['c0000','c0001','c0002','c0003'])
                prompts = [read(p)['payload']['messages'][1]['content'] for p in sorted((root/'loops/L/proposals').glob('*/request-*/request.json'))]
                self.assertIn('c0002', prompts[2].split('# Contract')[0])  # unpromoted typed parent
                if arm == 'A3':
                    self.assertTrue(all('final_route' in c['metrics'] for c in packet['evaluated_candidates']))
                else:
                    self.assertNotIn('final_route', json.dumps(packet))
                    self.assertNotIn('area_um2', json.dumps(packet))
                self.assertTrue(all(x['fresh'] and x['matches_search'] for x in st['final']['fresh_confirmation'].values()))
                summary=read(root/'loops/L/summary.json')
                self.assertEqual(summary['mechanism']['distinct_configurations'],3)
                self.assertTrue(summary['mechanism']['selected_recovered_candidate'])
                self.assertEqual(summary['mechanism']['recovered_proposals'],2)
                # A search route and a separate confirmation route for selected + golden.
                self.assertEqual(sum(until=='finish' for _,until in ws.evals),6)
                schedules[arm]=ws.evals
            self.assertEqual(schedules['A2'],schedules['A3'])

    def test_history_overflow_stops_instead_of_dropping_positive_physical_evidence(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);loop,_,_=self.run_arm(root,'A3')
            packet=read(root/'loops/L/proposals/p004/packet.json')
            with self.assertRaises(GateError):fb3.render(packet,500)

    def test_cache_cannot_relax_contract_or_runtime_identity(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'index.json';write(p,{'x':{'contract':{},'contract_key':'wrong'}})
            b={'schema':cache.SCHEMA,'index':str(p),'index_sha256':digest(p),'design':'x',
               'measurement_code':{},'contract_key':'wrong'}
            with self.assertRaisesRegex(GateError,'contract changed'):cache.check(b)
            write(p,{})
            with self.assertRaisesRegex(GateError,'index changed'):cache.check(b)

    def test_fresh_routes_with_changed_decisions_cannot_be_certified(self):
        class Changed(AluWS):
            def snapshot(self,cid,run=None):
                s=super().snapshot(cid,run)
                if s['physical'] and sum(c==cid and u=='finish' for c,u in self.evals)>1:
                    s['physical']['risk']['area_um2']+=1
                return s
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);loop,st,_=self.run_arm(root,'A3',Changed(root))
            self.assertEqual(st['final']['label'],'SYNTHESIS_PROVISIONAL')
            self.assertTrue(any('differ from search' in x for x in st['final']['unmet_requirements']))

    def test_cache_hits_consume_slots_and_never_claim_a_fresh_run(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'.lock').touch();write(root/'freeze.json',{})
            p=root/'candidates/c0000';p.mkdir(parents=True);(p/'rtl.v').write_text('module m; endmodule')
            write(p/'record.json',{'status':'SUBMITTED','rtl_hash':digest(p/'rtl.v'),'freeze_hash':digest(root/'freeze.json')})
            src=root/'source';src.mkdir();write(src/'acceptance.json',{'status':'ACCEPTED'})
            row={'workspace':str(root),'candidate':'source','run':'run-000','evidence_sha256':'h',
                 'area_um2':10,'setup_ws_ns':1,'fingerprint':'f'}
            bind={'index_sha256':'i','design':'x'}
            with patch.object(cache.workspace,'verify',return_value=({}, {'tool_run_budget':1},{})), \
                 patch.object(cache,'source',return_value=(src,row,{})):
                r=cache.evaluate(root,'c0000','synthesis',bind)
                self.assertEqual(r['source_kind'],'measured_cache')
                receipt=read(Path(r['run'])/'cache-receipt.json')
                self.assertFalse(receipt['fresh_tool_run'])
                with self.assertRaisesRegex(GateError,'budget exhausted'):
                    cache.evaluate(root,'c0000','finish',bind)

    def test_freeform_and_final_confirmation_bypass_cache_even_on_an_exact_hash(self):
        loop=object.__new__(v3.Loop)
        loop.ws=v3.Workspace('/tmp',{'design':'x'})
        loop.man={'baseline':'c0000'}
        loop.state={'state':'FUNCTIONAL_CHECK','candidates':{'c0001':{},'c0002':{'generation':{'kind':'alu_rendered'}}}}
        with patch.object(v3.legacy.Loop,'evaluate',return_value={}) as evaluate:
            loop.evaluate('c0001','synthesis');self.assertFalse(loop.ws.cache_allowed)
            loop.evaluate('c0002','synthesis');self.assertTrue(loop.ws.cache_allowed)
            loop.state['state']='FINAL_CONFIRMATION'
            loop.evaluate('c0002','finish');self.assertFalse(loop.ws.cache_allowed)
            loop.evaluate('c0000','finish');self.assertFalse(loop.ws.cache_allowed)

    def test_crash_between_legacy_confirmation_and_v3_checks_cannot_publish_complete(self):
        from test_loop import Crash
        original=v3.legacy.Loop.on_final_confirmation
        def crash_after_legacy(loop):
            original(loop)
            raise Crash('before v3 fresh-result validation')
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);ws=AluWS(root)
            with patch.object(v3.legacy.Loop,'on_final_confirmation',crash_after_legacy):
                with self.assertRaises(Crash):self.run_arm(root,'A3',ws)
            state=read(root/'loops/L/state.json')
            self.assertEqual(state['state'],'FINAL_CONFIRMATION')
            before=list(ws.evals)
            tr=provider.Scripted([])
            resumed=v3.Loop(root,'L',tr,ws).run()
            self.assertEqual(resumed['final']['label'],'ACCEPTED_IMPLEMENTATION')
            self.assertTrue(resumed['final']['fresh_checks_complete'])
            self.assertEqual(ws.evals,before)

    def test_unrun_or_partial_primary_cells_keep_unknown_aggregates(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);index=root/'analysis/cache-index.json'
            write(index.parent/'landscape-summary.json',{x:{'best_measured_gain_rel':.3} for x in ('riscv32','kleine32')})
            write(index.parent/'routed-projections.json',{x:{'8':{'random_independent_sampling':{'routed_gain_rel':[.1,.2]}}}
                                                        for x in ('riscv32','kleine32')})
            runs=[{'run':f'{x}-{a}-{k}','design':x,'arm':a,'repeat':k,'workspace':str(root/f'{x}-{a}-{k}')}
                  for x in ('riscv32','kleine32') for a in ('A2','A3') for k in range(2)]
            write(Path(runs[0]['workspace'])/'loops/main/summary.json',{'final':{'label':'ACCEPTED_IMPLEMENTATION',
                  'unmet_requirements':[],'confirmed_routed_gain_rel':.2}})
            with patch.object(alu_v3,'verify',return_value={'runs':runs,'registration_sha256':'x'}), \
                 patch.object(alu_v3,'INDEX',index),patch.object(alu_v3,'percentile',return_value={'midrank_percentile':75}):
                report=alu_v3.score(root)
            self.assertEqual(report['groups']['riscv32']['A2']['known'],1)
            self.assertIsNone(report['groups']['riscv32']['A2']['complete_mean_gain'])
            self.assertIsNone(report['groups']['riscv32']['complete_mean_A3_minus_A2'])
            self.assertAlmostEqual(report['runs'][0]['fraction_of_library_optimum_gain'],2/3)
            self.assertEqual(len(report['runs']),8)


if __name__=='__main__':unittest.main()
