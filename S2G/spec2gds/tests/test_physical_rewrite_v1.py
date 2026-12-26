import copy
from pathlib import Path
import tempfile
import unittest

from s2g.common import GateError, write
from s2g import physical_rewrite_v1 as k, selection_shift_v1 as f


def netlist(cells=None, nets=None, ports=None):
    return {'modules': {'m': {'cells': cells or {}, 'netnames': nets or {}, 'ports': ports or {}}}}


class Trace(unittest.TestCase):
    def fixture(self):
        # Deliberately use different numeric net IDs in all four stages.
        original = netlist(nets={'selected': {'bits': [20], 'attributes': {'src': '/src/rtl.v:5.1-5.9'}}})
        coarse = netlist(nets={'selected': {'bits': [30], 'attributes': {'src': '/src/rtl.v:5.1-5.9'}}})
        mapped = netlist(cells={'u': {'type': 'BUF_X1'}})
        final = netlist(cells={'u': {'type': 'BUF_X2', 'connections': {'A': [90]}},
                              'repair': {'type': 'BUF_X1', 'connections': {'A': [90]}}},
                        nets={'selected': {'bits': [90]}})
        paths = [{'endpoint': 'y', 'slack': 1e-10,
                  'source_path': [{'pin': 'u/A'}, {'pin': 'repair/A'}, {'pin': 'missing/Z'}]}]
        return paths, mapped, final, coarse, original

    def test_resized_and_inserted_instances_remain_distinct(self):
        result = k.trace_paths(*self.fixture(), 'm')
        pins = result['paths'][0]['pins']
        self.assertEqual(pins[0]['instance_association'], 'surviving_instance_master_changed')
        self.assertEqual(pins[1]['instance_association'], 'physical_only_instance')
        self.assertEqual(pins[2]['instance_association'], 'unresolved_pin')
        self.assertFalse(result['causal_interpretation'])

    def test_joins_names_not_cross_stage_numeric_bit_ids(self):
        paths, mapped, final, coarse, original = self.fixture()
        result = k.trace_paths(paths, mapped, final, coarse, original, 'm')
        self.assertEqual(result['coverage']['signal_associated_pins'], 2)
        final['modules']['m']['netnames'] = {'renamed': {'bits': [20]}}
        result = k.trace_paths(paths, mapped, final, coarse, original, 'm')
        self.assertEqual(result['coverage']['signal_associated_pins'], 0)

    def test_constants_do_not_merge_unrelated_signals(self):
        args = list(self.fixture())
        for i in (2, 3, 4):
            args[i]['modules']['m']['netnames']['selected']['bits'] = ['0']
        args[2]['modules']['m']['cells']['u']['connections']['A'] = ['0']
        self.assertEqual(k.trace_paths(*args, 'm')['coverage']['signal_associated_pins'], 0)

    def test_hierarchical_instance_pin_uses_last_slash(self):
        args = list(self.fixture())
        cell = args[2]['modules']['m']['cells'].pop('u')
        args[2]['modules']['m']['cells']['top/u'] = cell
        args[0][0]['source_path'] = [{'pin': 'top/u/A'}]
        self.assertEqual(k.trace_paths(*args, 'm')['paths'][0]['pins'][0]['instance'], 'top/u')

    def test_region_location_and_endpoint_cone_are_not_path_cell_attribution(self):
        regions = [{'id': 'r', 'first_line': 4, 'last_line': 6}]
        self.assertEqual(k.regions_for(['/src/other.v:5.1-5.2'], regions), [])
        self.assertEqual(k.regions_for(['$mux@rtl.v:5.1-5.2'], regions), ['r'])
        args = list(self.fixture())
        result = k.trace_paths(*args, 'm', regions)
        self.assertEqual(result['paths'][0]['pins'][0]['signal_associations'][0]['region_ids'], ['r'])
        self.assertEqual(result['paths'][0]['pins'][2]['rtl_attribution'], 'unresolved')

    def test_normalized_collision_is_rejected(self):
        with self.assertRaises(GateError):
            k.named({'u': {}, '\\u': {}})

    def test_region_annotation_is_bound_to_exact_candidate(self):
        doc = {'rtl_sha256': 'a', 'regions': [{'id': 'r', 'first_line': 1, 'last_line': 5}]}
        self.assertEqual(len(k.bound_regions(doc, 'a')), 1)
        with self.assertRaises(GateError): k.bound_regions(doc, 'b')
        doc['regions'].append(copy.deepcopy(doc['regions'][0]))
        with self.assertRaises(GateError): k.bound_regions(doc, 'a')

    def test_width_or_offset_change_is_unresolved(self):
        args = list(self.fixture())
        args[2]['modules']['m']['netnames']['selected']['offset'] = 1
        self.assertEqual(k.trace_paths(*args, 'm')['coverage']['signal_associated_pins'], 0)

    def test_checked_run_rejects_wrong_candidate_before_tool_execution(self):
        with tempfile.TemporaryDirectory() as d:
            run = Path(d) / 'candidates/c1/run-000'; run.mkdir(parents=True)
            write(run.parent / 'record.json', {'id': 'c2'})
            write(run / 'ledger.json', {'status': 'COMPLETE', 'candidate': 'c1', 'run': 'run-000'})
            with self.assertRaisesRegex(GateError, 'identity'):
                k.checked_run(run)


class Experiments(unittest.TestCase):
    def row(self, name, parent=None, value=1):
        return {'candidate_id': name, 'parent_id': parent, 'contract_id': 'c',
                'rtl_sha256': name, 'functional': 'PASS', 'mapped_proof': 'PASS',
                'fingerprint': name, 'physical_status': 'MEASURED_EXTRACTED',
                'measurements': {'routed_setup_ws_ns': value, 'routed_area_um2': 100}}

    def test_missing_physical_value_is_not_gain_or_zero(self):
        a, b = self.row('p'), self.row('q', 'p')
        b['measurements']['routed_setup_ws_ns'] = None
        record = k.comparison(a, b, edits=[{'dimension': 'selection'}])
        self.assertIsNone(record['outcome_labels']['delta']['routed_setup_ws_ns'])
        self.assertEqual(record['outcome_labels']['physical_status'], 'NOT_QUALIFIED')
        self.assertNotIn('routed_area_um2', record['generation_context'])

    def test_pair_rejects_wrong_parent_and_contract(self):
        a, b = self.row('p'), self.row('q', 'other')
        with self.assertRaises(GateError): k.comparison(a, b, edits=[{'dimension': 'selection'}])
        b['parent_id'] = 'p'; b['contract_id'] = 'different'
        with self.assertRaises(GateError): k.comparison(a, b, edits=[{'dimension': 'selection'}])

    def test_failed_proof_cannot_form_qualified_pair(self):
        a, b = self.row('p'), self.row('q', 'p')
        b['mapped_proof'] = 'FAIL'
        self.assertEqual(k.comparison(a, b, edits=[{'dimension': 'selection'}])[
            'outcome_labels']['physical_status'], 'NOT_QUALIFIED')

    def test_matching_fingerprint_is_not_new_structure_evidence(self):
        a, b = self.row('p'), self.row('q', 'p'); b['fingerprint'] = a['fingerprint']
        self.assertEqual(k.comparison(a, b, edits=[{'dimension': 'selection'}])[
            'outcome_labels']['structure_status'], 'FINGERPRINT_MATCH')

    def test_interaction_requires_actual_four_way_measurements(self):
        rows = {name: self.row(name, value=v) for name, v in [('base', 1), ('A', .9), ('B', .8), ('AB', 1.4)]}
        self.assertAlmostEqual(k.interaction(rows, 'routed_setup_ws_ns')['value'], .7)
        rows['AB']['physical_status'] = 'NOT_RUN'
        result = k.interaction(rows, 'routed_setup_ws_ns')
        self.assertIsNone(result['value']); self.assertEqual(result['status'], 'NOT_MEASURED')

    def test_infinite_metrics_are_not_measurements(self):
        self.assertFalse(k.finite(float('inf'))); self.assertFalse(k.finite(float('nan')))
        self.assertFalse(k.finite(1e30)); self.assertFalse(k.finite(True))


class Operators(unittest.TestCase):
    def test_fixed_width_oracle_covers_truncation_selection_and_shift(self):
        self.assertEqual(f.oracle(15, 2, 0, 3, 4), 8)
        self.assertEqual(f.oracle(15, 2, 1, 3, 4), 0)
        with self.assertRaises(GateError): f.shape(7)

    def test_complete_candidates_have_same_region_identity_and_no_preservation_attributes(self):
        variants = [f.render(8, cfg) for cfg in f.CONFIGS.values()]
        self.assertEqual(len({text for text, _ in variants}), 4)
        self.assertEqual(len({r['regions'][0]['semantic_identity'] for _, r in variants}), 1)
        for text, r in variants:
            self.assertNotIn('(*', text)
            self.assertLess(r['regions'][0]['last_line'], len(text.splitlines()))
        _, count, exhaustive = f.testbench(4)
        self.assertEqual(count, 2048); self.assertTrue(exhaustive)


if __name__ == '__main__':
    unittest.main()
