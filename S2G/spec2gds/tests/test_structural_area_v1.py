"""Feature purity, fixed ridge numerics, source isolation and charged decisions."""
from dataclasses import replace
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

from s2g import structural_area_v1 as study, timing_replay_v1 as timing
from s2g.common import GateError, identity, digest, write


def candidate(family,name,area=2.,slack=.3):
    return timing.Candidate(family+':'+name,family,identity([family,name]),None,'null',
        identity(['contract',family]),identity(['sdc',family]),identity(['synth',family,name]),
        identity(['mapped',family,name]),area,slack,2,3)


def outcome(area,slack=.3,acceptance='ACCEPTED',known=True):
    return timing.Outcome(known,acceptance,area,slack,'detailed_route_extraction')


def features(area=2.,shifter='separate',mux=.1,fanout=3):
    return dict(synth_area_um2=area,shifter=shifter,mux_fraction=mux,internal_fanout_p95=fanout)


class StructuralArea(unittest.TestCase):
    def training(self):
        cs=[candidate('T','gold',99.)]+[candidate('T',str(i),float(i)) for i in (1,2,3)]
        fs={c.candidate_id:features(c.synth_area_um2) for c in cs[1:]}
        ys={c.candidate_id:outcome(2*c.synth_area_um2+1) for c in cs}
        return cs,fs,ys

    def fit(self,group='area_only',data=None):
        return study.fit(*(data or self.training()),golden_id='T:gold',evaluation_family='E',
            group=group,source_audit_sha256=identity('source-audit'))

    def test_ridge_has_known_shrinkage_and_unpenalized_intercept(self):
        model,manifest=self.fit()
        self.assertEqual(model['training_samples'],3)
        self.assertEqual(model['training_mean'],[2.])
        self.assertAlmostEqual(model['training_scale'][0],math.sqrt(2/3))
        self.assertAlmostEqual(study.predict(features(4.),model,design_family='E'),8.)
        self.assertNotIn('T:gold',[r['candidate_id'] for r in manifest['samples']])

    def test_train_scaling_and_constant_columns_do_not_use_eval_data(self):
        model,_=self.fit('area_shifter_mux_fanout')
        self.assertEqual(model['training_mean'],[2.,0.,0.,0.,.1,3.])
        self.assertEqual(model['training_scale'][1:],[1.,1.,1.,1.,1.])
        before=identity(model)
        study.predict(features(1000.,'reverse_left',.9,100),model,design_family='E')
        self.assertEqual(identity(model),before)

    def test_fixed_dummy_columns_and_reference_category(self):
        names=study.columns('area_shifter')
        self.assertEqual(study.encode(features(shifter='separate'),names),[2.,0.,0.,0.])
        self.assertEqual(study.encode(features(shifter='reverse_left'),names),[2.,0.,0.,1.])
        with self.assertRaises(GateError):study.encode(features(shifter='unknown'),names)

    def test_evaluation_family_and_nonmatching_candidate_ids_fail_closed(self):
        cs,fs,ys=self.training()
        with self.assertRaisesRegex(GateError,'evaluation family'):
            study.fit(cs,fs,ys,golden_id='T:gold',evaluation_family='T',group='area_only',source_audit_sha256=identity('a'))
        fs['E:leak']=features()
        with self.assertRaisesRegex(GateError,'match exactly'):self.fit(data=(cs,fs,ys))
        model,_=self.fit()
        with self.assertRaisesRegex(GateError,'source split'):study.predict(features(),model,design_family='T')

    def test_rejected_labels_retained_unknown_omitted_and_manifest_copied(self):
        cs,fs,ys=self.training();ys['T:1']=outcome(3.,acceptance='REJECTED')
        model,manifest=self.fit(data=(cs,fs,ys));self.assertEqual(model['training_samples'],3)
        before=identity(manifest);fs['T:1']['mux_fraction']=.4
        self.assertEqual(identity(manifest),before)
        ys['T:1']=outcome(None,known=False)
        self.assertEqual(self.fit(data=(cs,fs,ys))[0]['training_samples'],2)

    def test_fit_requires_deduplication_not_equal_scalar_values(self):
        cs,fs,ys=self.training();cs[2]=replace(cs[2],mapped_netlist_sha256=cs[1].mapped_netlist_sha256)
        with self.assertRaisesRegex(GateError,'pre-deduplicated'):self.fit(data=(cs,fs,ys))

    def test_physical_information_is_rejected_as_feature(self):
        row=features();row['final_area_um2']=3.
        with self.assertRaisesRegex(GateError,'exactly four'):study.validate_features(row)
        for bad in (float('nan'),float('inf'),True):
            with self.assertRaises(GateError):study.validate_features(features(mux=bad))

    def netlist_fixture(self):
        def cell(name,connections):
            return {'type':name,'port_directions':{k:'output' if k=='Y' else 'input' for k in connections},
                    'connections':connections}
        mapped={'modules':{'top':{'ports':{'i':{'direction':'input','bits':[1]},
            'o':{'direction':'output','bits':[2,2,4]}},'netnames':{'alias1':{'bits':[2]},'alias2':{'bits':[2]}},
            'cells':{'m':cell('MUX2_X1',{'A':[1],'B':['0'],'S':[1],'Y':[2]}),
                     'i':cell('INV_X1',{'A':[2],'Y':[3]}),'b':cell('BUF_X1',{'A':[2],'Y':[4]})}}}}
        synth={'metrics':{'mapped_area':{'status':'VALID','unit':'um^2','value':2.},'cell_count':{'value':3}},
               'cell_histogram':{'MUX2_X1':1,'INV_X1':1,'BUF_X1':1}}
        return mapped,synth

    def test_mux_fraction_and_fanout_alias_constant_pi_definitions(self):
        mapped,synth=self.netlist_fixture()
        self.assertEqual(study.extract(mapped,'top',synth,{'shifter':'reverse_right'}),
                         features(2.,'reverse_right',1/3,4))
        # Arbitrarily many PI pin-bit loads must not enter internal fanout.
        mapped['modules']['top']['cells']['m']['connections']['A']=[1]*100
        self.assertEqual(study.extract(mapped,'top',synth,{'shifter':'reverse_right'})['internal_fanout_p95'],4)

    def test_extraction_rechecks_histogram_unit_and_pin_directions(self):
        mapped,synth=self.netlist_fixture();synth['cell_histogram']['MUX2_X1']=2
        with self.assertRaisesRegex(GateError,'histogram'):study.extract(mapped,'top',synth,{'shifter':'separate'})
        mapped,synth=self.netlist_fixture();synth['metrics']['mapped_area']['unit']=None
        with self.assertRaisesRegex(GateError,'area unit'):study.extract(mapped,'top',synth,{'shifter':'separate'})
        mapped,synth=self.netlist_fixture();del mapped['modules']['top']['cells']['m']['port_directions']
        with self.assertRaisesRegex(GateError,'pin directions'):study.extract(mapped,'top',synth,{'shifter':'separate'})

    def test_receipt_binds_verilog_identity_separately_from_json_features(self):
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
        from replay_structural_area_v1 import extract_job
        mapped,synth=self.netlist_fixture()
        config=dict(addsub_share=[],shifter='separate',shift_style='native',select='grouped')
        with tempfile.TemporaryDirectory() as tmp:
            workspace=Path(tmp);folder=workspace/'candidates/c000/run-000'
            write(folder/'mapped.json',mapped);write(folder/'synthesis_evidence.json',synth)
            (folder/'mapped.v').write_text('module top; endmodule\n')
            write(workspace/'frozen/spec.json',{'top':'top'})
            receipt={str(folder/n):digest(folder/n) for n in ('mapped.v','mapped.json','synthesis_evidence.json')}
            write(folder/'evidence.json',{'files':receipt})
            c=replace(candidate('T','a'),config_json=json.dumps(config),
                mapped_netlist_sha256=digest(folder/'mapped.v'),synthesis_source_sha256=digest(folder/'synthesis_evidence.json'))
            row={'workspace':str(workspace),'candidate':'c000','run':'run-000','config':config,
                 'evidence_sha256':digest(folder/'evidence.json')}
            self.assertNotEqual(digest(folder/'mapped.v'),digest(folder/'mapped.json'))
            cid,actual,provenance=extract_job((c,{'row':row}))
            self.assertEqual(actual,features(2.,'separate',1/3,4))
            self.assertEqual(cid,c.candidate_id);self.assertEqual(len(provenance['checked_files']),3)
            (folder/'mapped.json').write_text('{}')
            with self.assertRaises(GateError):extract_job((c,{'row':row}))

    def test_model_selector_keeps_timing_order_and_charges_false_admission(self):
        cs=[candidate('E','gold',10.,0.),candidate('E','bad',7.,.9),candidate('E','good',8.,.4)]
        ys={'E:gold':outcome(10.,0.),'E:bad':outcome(9.5,.8),'E:good':outcome(8.,.7)}
        fs={c.candidate_id:features(c.synth_area_um2) for c in cs[1:]}
        model={'group':'area_only','evaluation_family':'E','training_groups':['T'],
            'columns':['synth_area_um2'],'training_mean':[0.],'training_scale':[1.],
            'coefficients':[1.],'intercept_um2':0.}
        policy=study.selector(model,fs)
        result,first=study.evaluate(cs,ys,golden_id='E:gold',policy=policy,budget=1,ratio=.9)
        self.assertFalse(first['found_feasible']);self.assertIsNone(first['best_slack_ns'])
        self.assertIsNone(first['regret_ns']);self.assertEqual(first['over_area_queries'],1)
        self.assertEqual(result['logical_backend_lookups'],2)
        result,second=study.evaluate(cs,ys,golden_id='E:gold',policy=policy,budget=2,ratio=.9)
        self.assertEqual([r['selected'] for r in result['trace']],['E:bad','E:good'])
        self.assertEqual(second['first_feasible_query'],2);self.assertEqual(second['search_queries'],2)
        self.assertEqual(second['regret_ns'],0.)

    def grid(self):
        return [dict(design=d,strategy=s,budget=b,area_ratio=.9,found_feasible=True,
                     best_slack_ns=.7,over_area_queries=0,first_feasible_query=1,mae_um2=100.)
                for d in ('R','K') for s in ('synthesis_hard',)+study.GROUPS for b in (1,2,4,8)]

    def test_quality_gain_with_other_source_cost_regression_is_tradeoff(self):
        rows=self.grid()
        for row in rows:
            if row['strategy']=='area_shifter':
                if row['design']=='R':row['best_slack_ns']=.74
                else:row['over_area_queries']=1
        gate=study.continuation(rows)['models']['area_shifter']
        self.assertEqual(gate['label'],'TRADEOFF_ONLY')
        self.assertFalse(gate['nonworse_in_all_primary_comparisons'])
        with self.assertRaisesRegex(GateError,'complete paired'):study.continuation(rows[:-1])

    def test_lower_mae_alone_cannot_pass_gate_and_no_feasibility_is_null(self):
        rows=self.grid()
        for row in rows:
            if row['strategy'] in study.GROUPS[1:]:row['mae_um2']=0.
        self.assertEqual(study.continuation(rows)['models']['area_shifter']['label'],'NO_JOINT_DECISION_BENEFIT')
        good=dict(found_feasible=True,best_slack_ns=.7,over_area_queries=0,first_feasible_query=1)
        bad=dict(found_feasible=False,best_slack_ns=None,over_area_queries=1,first_feasible_query=None)
        self.assertFalse(study.decision_change(bad,good)['nonworse'])
        self.assertTrue(study.decision_change(good,bad)['strict_gain'])


if __name__=='__main__':unittest.main()
