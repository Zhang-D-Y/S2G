import copy
import unittest
from s2g.common import GateError
from s2g import physical_rewrite_knowledge_v2 as k


class ContextUnits(unittest.TestCase):
    def test_ff_is_converted_to_pf_without_mutating_raw_context(self):
        original = {'output_load_pf': .005, 'width': 8}
        result = k.normalize_context(original, set_load_value=.005, capacitance_unit='fF')
        self.assertAlmostEqual(result['output_load_pf'], .000005)
        self.assertEqual(result['set_load_command_value'], .005)
        self.assertEqual(original, {'output_load_pf': .005, 'width': 8})

    def test_mismatched_load_or_unknown_unit_is_rejected(self):
        with self.assertRaises(GateError):
            k.normalize_context({'output_load_pf': .005}, set_load_value=.01, capacitance_unit='fF')
        with self.assertRaises(GateError):
            k.normalize_context({'output_load_pf': .005}, set_load_value=.005, capacitance_unit='unknown')

    def test_rows_and_pair_contexts_are_corrected_but_outcomes_do_not_change(self):
        context = {'output_load_pf': .005}
        report = {'schema': 's2g.physical-rewrite.v1.routed-experiment', 'report_sha256': 'raw',
                  'rows': {'base': {'context': context, 'measurements': {'routed_area_um2': 104.804}}},
                  'paired_experiments': [{'generation_context': {'context': context},
                                          'outcome_labels': {'delta': {'routed_setup_ws_ns': .06199}}}],
                  'winner': 'A'}
        original = copy.deepcopy(report)
        result = k.normalize(report, set_load_value=.005, capacitance_unit='fF')
        self.assertEqual(result['winner'], original['winner'])
        self.assertEqual(result['rows']['base']['measurements'], original['rows']['base']['measurements'])
        self.assertEqual(result['paired_experiments'][0]['outcome_labels'], original['paired_experiments'][0]['outcome_labels'])
        self.assertAlmostEqual(result['paired_experiments'][0]['generation_context']['context']['output_load_pf'], .000005)
        self.assertEqual(original, report)


if __name__ == '__main__':
    unittest.main()
