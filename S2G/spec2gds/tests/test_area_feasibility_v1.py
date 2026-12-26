"""Source isolation, fixed ranking and paid false admissions for area prediction."""
from dataclasses import replace
import unittest

from s2g import area_feasibility_v1 as area, timing_replay_v1 as timing
from s2g.common import GateError, identity


def candidate(group, name, x=8., slack=.4):
    return timing.Candidate(group+':'+name, group, identity([group,name]), None, 'null',
        identity(['contract',group]), identity(['sdc',group]), identity(['synthesis',group,name]),
        identity(['mapped',group,name]), x, slack, 2, 10)


def outcome(y, slack=.3, acceptance='ACCEPTED', known=True):
    return timing.Outcome(known, acceptance, y, slack, 'detailed_route_extraction')


class AreaFeasibility(unittest.TestCase):
    def training(self):
        cs = [candidate('train','gold',10.), candidate('train','a',8.),
              candidate('train','b',9.), candidate('train','c',10.)]
        ys = [12.,10.,11.,12.]
        return cs, {c.candidate_id:outcome(y) for c,y in zip(cs,ys)}

    def fit(self, cs=None, labels=None, **kw):
        if cs is None:cs,labels=self.training()
        return area.fit(cs, labels, golden_id='train:gold', evaluation_family='eval',
                        source_audit_sha256=identity('audit'), **kw)

    def evaluate(self, cs, labels, strategy, budget, model=None):
        return area.evaluate(cs,labels,golden_id='eval:gold',strategy=strategy,
                             model=model or self.fit()[0],ratio=.9,budget=budget)

    def test_training_is_source_separated_and_variants_cannot_cross(self):
        cs,labels=self.training()
        with self.assertRaisesRegex(GateError,'evaluation source'):
            area.fit(cs,labels,golden_id='train:gold',evaluation_family='train',source_audit_sha256=identity('a'))
        mixed=cs+[candidate('eval','leaked')];mixed_labels=dict(labels)
        mixed_labels[mixed[-1].candidate_id]=outcome(8.)
        with self.assertRaisesRegex(GateError,'evaluation source'):self.fit(mixed,mixed_labels)

    def test_scalar_models_fit_known_relationship_and_exclude_golden(self):
        cs,labels=self.training()
        for c in cs[1:]:labels[c.candidate_id]=outcome(2*c.synth_area_um2+1)
        model,manifest=self.fit(cs,labels)
        self.assertAlmostEqual(model['linear_slope'],2.)
        self.assertAlmostEqual(model['linear_intercept_um2'],1.)
        self.assertEqual(model['training_samples'],3)
        self.assertNotIn('train:gold',[s['candidate_id'] for s in manifest['samples']])
        self.assertAlmostEqual(area.prediction(candidate('eval','x',12.).public(),model,'predicted_linear'),25.)

    def test_failed_circuits_supply_area_labels_but_unknown_areas_do_not(self):
        cs,labels=self.training();labels['train:a']=outcome(10.,acceptance='REJECTED')
        model,manifest=self.fit(cs,labels)
        self.assertEqual(model['training_samples'],3)
        self.assertIn('train:a',[s['candidate_id'] for s in manifest['samples']])
        labels['train:a']=outcome(None,known=False)
        self.assertEqual(self.fit(cs,labels)[0]['training_samples'],2)

    def test_fit_deduplicates_mapped_bytes_not_area_points(self):
        cs,labels=self.training()
        cs[2]=replace(cs[2],synth_area_um2=cs[1].synth_area_um2)
        self.assertEqual(self.fit(cs,labels)[0]['training_samples'],3)
        cs[2]=replace(cs[2],mapped_netlist_sha256=cs[1].mapped_netlist_sha256)
        self.assertEqual(self.fit(cs,labels)[0]['training_samples'],2)

    def test_relaxation_factor_is_minimum_training_only_grid_choice(self):
        cs,labels=self.training()
        cs[1]=replace(cs[1],synth_area_um2=9.8)
        labels['train:a']=outcome(9.)
        labels['train:b']=outcome(13.);labels['train:c']=outcome(14.)
        model,_=self.fit(cs,labels)
        tuned=model['relaxed_synthesis']['0.9']
        self.assertEqual(tuned['factor'],1.1)
        self.assertEqual(tuned['training_recall'],1.)
        self.assertTrue(tuned['target_met'])

    def test_unattained_recall_is_flagged_instead_of_claimed(self):
        cs,labels=self.training();cs[1]=replace(cs[1],synth_area_um2=100.)
        labels['train:a']=outcome(9.);labels['train:b']=outcome(13.);labels['train:c']=outcome(14.)
        tuned=self.fit(cs,labels)[0]['relaxed_synthesis']['0.9']
        self.assertFalse(tuned['target_met'])
        self.assertEqual(tuned['factor'],area.RELAXATION_GRID[-1])

    def test_false_admission_spends_budget_and_gold_is_not_feasible_fallback(self):
        cs=[candidate('eval','gold',10.,0.),candidate('eval','bad',5.,.9),candidate('eval','good',7.,.5)]
        labels={'eval:gold':outcome(10.,0.),'eval:bad':outcome(9.5,.8),'eval:good':outcome(8.,.4)}
        for strategy in area.STRATEGIES:
            first=self.evaluate(cs,labels,strategy,1)
            self.assertFalse(first['golden_is_feasible'])
            self.assertEqual(first['status'],'NO_FEASIBLE_VISITED')
            self.assertIsNone(first['selected'])
            self.assertIsNone(first['regret_ns'])
            self.assertEqual(first['query_costs']['queried_area_over_cap'],1)
            self.assertEqual(first['logical_backend_lookups'],2)
            second=self.evaluate(cs,labels,strategy,2)
            self.assertEqual(second['selected'],'eval:good')
            self.assertEqual(second['first_feasible_search_query'],2)
            self.assertEqual(second['search_lookups'],2)

    def test_no_prefilter_can_recover_a_screened_feasible_candidate(self):
        cs=[candidate('eval','gold',10.,0.),candidate('eval','large_synth',12.,.9)]
        labels={'eval:gold':outcome(10.,0.),'eval:large_synth':outcome(8.,.8)}
        hard=self.evaluate(cs,labels,'synthesis_hard',1)
        self.assertEqual(hard['search_lookups'],0)
        self.assertEqual(hard['unused_search_budget'],1)
        self.assertEqual(hard['area_confusion']['area_false_reject'],1)
        self.assertEqual(hard['area_confusion']['fully_qualified_false_reject'],1)
        unfiltered=self.evaluate(cs,labels,'no_area_prefilter',1)
        self.assertEqual(unfiltered['selected'],'eval:large_synth')
        self.assertEqual(unfiltered['regret_ns'],0.)

    def test_all_screens_keep_descending_synthesis_timing_order(self):
        cs=[candidate('eval','gold',10.,0.),candidate('eval','a',5.,.1),candidate('eval','b',6.,.8)]
        labels={c.candidate_id:outcome(8.,.2) for c in cs};labels['eval:gold']=outcome(10.,0.)
        for strategy in area.STRATEGIES:
            result=self.evaluate(cs,labels,strategy,2)
            self.assertEqual([t['selected'] for t in result['trace']],['eval:b','eval:a'])

    def test_unrevealed_label_change_cannot_change_first_selection(self):
        cs=[candidate('eval','gold',10.,0.),candidate('eval','a',5.,.1),candidate('eval','b',6.,.8)]
        labels={c.candidate_id:outcome(8.,.2) for c in cs};labels['eval:gold']=outcome(10.,0.)
        model=self.fit()[0]
        for strategy in area.STRATEGIES:
            one=self.evaluate(cs,labels,strategy,1,model)
            changed=dict(labels);changed['eval:b']=outcome(100.,-.4,acceptance='REJECTED')
            two=self.evaluate(cs,changed,strategy,1,model)
            self.assertEqual(one['trace'][0]['selected'],two['trace'][0]['selected'])
            self.assertEqual(model,self.fit()[0])

    def test_area_feasibility_does_not_replace_other_acceptance_gates(self):
        cs=[candidate('eval','gold',10.,0.),candidate('eval','drc',5.,.9)]
        labels={'eval:gold':outcome(10.,0.),'eval:drc':outcome(8.,.8,acceptance='REJECTED')}
        result=self.evaluate(cs,labels,'predicted_ratio',1)
        self.assertEqual(result['area_confusion']['area_true_admit'],1)
        self.assertEqual(result['query_costs']['queried_other_gate_failure'],1)
        self.assertEqual(result['status'],'NO_FEASIBLE_VISITED')

    def test_unknowns_are_not_zero_area_or_zero_regret(self):
        cs=[candidate('eval','gold',10.,0.),candidate('eval','unknown',5.,.9)]
        labels={'eval:gold':outcome(10.,0.),'eval:unknown':outcome(None,None,'UNKNOWN',False)}
        result=self.evaluate(cs,labels,'no_area_prefilter',1)
        self.assertEqual(result['status'],'PARTIAL')
        self.assertIsNone(result['regret_ns'])
        self.assertEqual(result['query_costs']['queried_unknown'],1)
        self.assertEqual(result['area_confusion']['unknown_truth'],1)

    def test_invalid_extrapolation_abstains_instead_of_predicting_zero(self):
        model=self.fit()[0];model['linear_intercept_um2']=-100.
        features=candidate('eval','tiny',1.).public()
        self.assertIsNone(area.prediction(features,model,'predicted_linear'))
        self.assertIsNone(area.screen(features,'predicted_linear',model,ratio=.9,
                                     actual_area_cap_um2=9.,synth_area_cap_um2=9.))


if __name__=='__main__':
    unittest.main()
