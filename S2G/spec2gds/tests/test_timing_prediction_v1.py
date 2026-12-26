"""Information separation and truthful bookkeeping for offline prediction decisions."""
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest

from s2g import prediction_shadow_v1 as shadow, timing_replay_v1 as timing
from s2g.common import GateError, identity


def candidate(name, area=8., slack=.2, mapped=None):
    return timing.Candidate(name, 'design-source-A', identity(['rtl', name]), None, 'null',
        identity('contract'), identity('sdc'), identity(['synthesis', name]),
        mapped or identity(['mapped', name]), area, slack, 3, 12)


def measured(area=8., slack=.1, acceptance='ACCEPTED', known=True):
    return timing.Outcome(known, acceptance, area, slack, 'detailed_route_extraction')


class TimingReplay(unittest.TestCase):
    def fixture(self):
        cs = (candidate('gold', 10., 0.), candidate('bad', 7., 1.), candidate('good', 8., .5))
        actual = {'gold': measured(10., 0.), 'bad': measured(11., .9), 'good': measured(9., .6)}
        return cs, actual

    def replay(self, cs, actual, **kwargs):
        return timing.replay(cs, actual, golden_id='gold', area_cap_um2=10.,
                             synth_area_cap_um2=10., **kwargs)

    def test_final_area_does_not_prefilter_synthesis_selection(self):
        cs, actual = self.fixture()
        result = self.replay(cs, actual, budget=1)
        self.assertEqual(result['trace'][0]['selected'], 'bad')
        self.assertEqual(result['selected'], 'gold')
        self.assertAlmostEqual(result['regret_ns'], .6)
        result = self.replay(cs, actual, budget=2)
        self.assertEqual(result['selected'], 'good')
        self.assertEqual(result['regret_ns'], 0.)
        self.assertEqual(result['logical_backend_lookups'], 3)

    def test_rejected_and_unknown_candidates_are_still_selected_and_charged(self):
        cs, actual = self.fixture()
        for out in (measured(7., .9, 'REJECTED'), measured(None, None, 'UNKNOWN', False)):
            actual['bad'] = out
            result = self.replay(cs, actual, budget=1)
            self.assertEqual(result['trace'][0]['selected'], 'bad')
            self.assertEqual(result['search_lookups'], 1)
        self.assertEqual(result['status'], 'PARTIAL')
        self.assertIsNone(result['regret_ns'])

    def test_unseen_label_changes_cannot_change_first_selection(self):
        cs, actual = self.fixture()
        one = self.replay(cs, actual, budget=1)
        actual['good'] = measured(.5, 99.)
        two = self.replay(cs, actual, budget=1)
        self.assertEqual(one['trace'], two['trace'])
        self.assertNotEqual(one['oracle_best_slack_ns'], two['oracle_best_slack_ns'])

    def test_policy_sees_only_synthesis_and_revealed_history(self):
        cs, actual = self.fixture()
        def inspect(available, history, context):
            for c in available:
                self.assertNotIn('acceptance', c)
                self.assertNotIn('routed_area_um2', c)
                self.assertNotIn('area_um2', c)
                self.assertEqual(c['feature_stage'], 'mapped_synthesis')
            self.assertEqual([h['candidate_id'] for h in history], ['gold'])
            available[0]['synth_area_um2'] = -999
            history[0]['area_um2'] = -999
            return 'bad'
        self.replay(cs, actual, policy=inspect, budget=1)
        self.assertEqual(actual['gold'].area_um2, 10.)
        self.assertEqual(cs[1].synth_area_um2, 7.)

    def test_negative_synthesis_slack_does_not_exclude_backend_eligibility(self):
        cs = (candidate('gold', 10., .1), candidate('only', 8., -.2))
        actual = {'gold': measured(10., .1), 'only': measured(9., .4)}
        result = self.replay(cs, actual, budget=1)
        self.assertEqual(result['selected'], 'only')

    def test_no_feasible_result_has_null_quality_not_zero_gain(self):
        cs, actual = self.fixture()
        actual = {k: measured(15., -.1, 'REJECTED') for k in actual}
        result = self.replay(cs, actual, budget=2)
        self.assertEqual(result['status'], 'NO_FEASIBLE_VISITED')
        self.assertIsNone(result['known_best_slack_ns'])
        self.assertIsNone(result['regret_ns'])

    def test_missing_metric_keeps_oracle_incomplete(self):
        cs, actual = self.fixture();actual['good'] = measured(None, .6)
        result = self.replay(cs, actual, budget=1)
        self.assertFalse(result['oracle_complete'])
        self.assertIsNone(result['regret_ns'])

    def test_deduplication_uses_mapped_bytes_not_metric_points(self):
        cs = (candidate('a'), candidate('b'), replace(candidate('c'), mapped_netlist_sha256=identity(['mapped', 'a'])))
        unique = timing.deduplicate(cs)
        self.assertEqual([c.candidate_id for c in unique], ['a', 'b'])

    def test_synthesis_area_screening_loss_is_not_timing_ranking_error(self):
        cs = (candidate('gold', 10., .0), candidate('one', 8., .4), candidate('screened', 11., .5))
        actual = {'gold': measured(10., .0), 'one': measured(8., .3), 'screened': measured(9., .7)}
        result = self.replay(cs, actual, budget=1)
        self.assertAlmostEqual(result['regret_ns'], .4)
        self.assertEqual(result['ranking_regret_within_synthesis_screen_ns'], 0.)
        self.assertAlmostEqual(result['synthesis_area_screening_gap_ns'], .4)

    def test_bad_policy_selection_and_nonfinite_inputs_fail_closed(self):
        cs, actual = self.fixture()
        with self.assertRaisesRegex(GateError, 'unavailable'):
            self.replay(cs, actual, budget=1, policy=lambda *args: 'foreign')
        with self.assertRaises(GateError):candidate('nan', slack=float('nan'))
        with self.assertRaises(GateError):measured(slack=float('inf'))
        with self.assertRaises(GateError):
            replace(cs[0], config_json=json.dumps({'routed_area': 1}))

    def test_random_policy_is_reproducible_and_never_resamples_a_visited_id(self):
        cs, actual = self.fixture()
        a = self.replay(cs, actual, budget=5, policy=timing.independent_sampling, seed=3)
        b = self.replay(cs, actual, budget=5, policy=timing.independent_sampling, seed=3)
        self.assertEqual(a, b)
        self.assertEqual(a['search_lookups'], 2)
        self.assertEqual(len({x['selected'] for x in a['trace']}), 2)


class ShadowPrediction(unittest.TestCase):
    def model(self, **kw):
        settings = dict(model_id='control', version='1', artifact_sha256=identity('artifact'),
                        training_manifest_sha256=None)
        settings.update(kw)
        return shadow.model_spec(**settings)

    def test_bound_record_is_prediction_only_and_write_once(self):
        c = candidate('a');model = self.model()
        with tempfile.TemporaryDirectory() as d:
            a = shadow.record(d, c, model, shadow.synthesis_identity, observation_id='one')
            self.assertEqual(a, shadow.record(d, c, model, shadow.synthesis_identity, observation_id='one'))
            self.assertEqual(a['predictions']['area_um2']['evidence_kind'], 'PREDICTED')
            self.assertIsNone(a['actual_measurements'])
            self.assertEqual(a['selection_effect'], 'NONE')
            self.assertIsNone(a['predictions']['area_um2']['calibrated_uncertainty'])
            def changed(features):
                out = shadow.synthesis_identity(features);out['area_um2']['value'] = 9.;return out
            with self.assertRaisesRegex(GateError, 'immutable'):
                shadow.record(d, c, model, changed, observation_id='one')
            data = json.loads(next(Path(d).glob('*.json')).read_text())
            self.assertEqual(data, a)

    def test_contract_model_parent_and_feature_changes_rebind_request(self):
        c = candidate('a');model = self.model();req = shadow.request(c, model, observation_id='one')
        alternatives = (replace(c, contract_sha256=identity('other-contract')),
                        replace(c, sdc_sha256=identity('other-sdc')),
                        replace(c, synthesis_source_sha256=identity('other-features')),
                        replace(c, parent_id='parent'))
        for other in alternatives:
            self.assertNotEqual(req['request_sha256'], shadow.request(other, model, observation_id='one')['request_sha256'])
        self.assertNotEqual(req['request_sha256'], shadow.request(c, self.model(version='2'), observation_id='one')['request_sha256'])

    def test_learned_held_out_group_overlap_is_refused(self):
        with self.assertRaisesRegex(GateError, 'training provenance'):
            self.model(kind='learned')
        model = self.model(kind='learned', training_manifest_sha256=identity('train'),
                           training_groups=['design-source-A'], evaluation_role='held_out')
        with self.assertRaisesRegex(GateError, 'training groups'):
            shadow.request(candidate('a'), model, observation_id='one')
        valid = self.model(kind='learned', training_manifest_sha256=identity('train'),
                           training_groups=['independent-source'], evaluation_role='held_out')
        self.assertFalse(shadow.request(candidate('a'), valid, observation_id='one')['training_group_overlap'])

    def test_unknown_predictions_need_reasons_and_nonfinite_predictions_fail(self):
        c = candidate('a');model = self.model()
        with tempfile.TemporaryDirectory() as d:
            def unknown(features):
                return {k: {'value': None, 'reason': 'not supported'} for k in ('area_um2', 'setup_ws_ns')}
            result = shadow.record(d, c, model, unknown, observation_id='unknown')
            self.assertEqual(result['predictions']['area_um2']['status'], 'UNKNOWN')
            for number, reason in ((float('nan'), None), (None, None), (-1., None)):
                def bad(features):
                    out = shadow.synthesis_identity(features);out['area_um2'] = {'value': number, 'reason': reason};return out
                with self.assertRaises(GateError):
                    shadow.record(d, c, model, bad, observation_id='bad')

    def test_shadow_values_cannot_change_selection_and_record_precedes_reveal(self):
        cs = (candidate('gold', 10., .0), candidate('one', 8., .2))
        actual = {'gold': measured(10., .0), 'one': measured(9., .1)}
        plain = timing.replay(cs, actual, golden_id='gold', area_cap_um2=10., synth_area_cap_um2=10.)
        for value in (.001, 999.):
            with tempfile.TemporaryDirectory() as d:
                def predict(features):
                    self.assertNotIn('acceptance', features)
                    return {'area_um2': {'value': value, 'reason': None},
                            'setup_ws_ns': {'value': -value, 'reason': None}}
                def observe(c, step, history):
                    self.assertEqual([x['candidate_id'] for x in history], ['gold'])
                    shadow.record(d, c, self.model(), predict, observation_id=str(step))
                result = timing.replay(cs, actual, golden_id='gold', area_cap_um2=10.,
                                       synth_area_cap_um2=10., observer=observe)
                self.assertEqual(plain, result)
                self.assertEqual(len(list(Path(d).glob('*.json'))), 1)


if __name__ == '__main__':
    unittest.main()
