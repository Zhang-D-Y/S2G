import copy
import unittest
from s2g.common import GateError
from s2g import fpu_alignment_transfer_v1 as f


class ActualLoads(unittest.TestCase):
    def sample(self):
        cells = {f's{i}': {'type': 'MUX', 'connections': {'A': [i+2], 'Z': [i+100]}} for i in range(27)}
        mapped = {'modules': {'pre_norm': {'netnames': {'adj_op_out_sft': {'bits': list(range(2,29))}}, 'cells': cells}}}
        db = {'cells': {'MUX': {'pins': {'A': {'direction': 'INPUT', 'capacitance': 1.75},
                                       'Z': {'direction': 'OUTPUT', 'capacitance': None, 'max_capacitance': 999}}}}}
        return mapped, db

    def test_real_sinks_only_no_driver_limit_as_capacitance(self):
        m, db = self.sample(); r = f.actual_loads(m, db)
        self.assertEqual(len(r['bits']), 27)
        self.assertTrue(all(x['load_ff'] == 1.75 for x in r['bits']))
        self.assertEqual(r['bits'][0]['sinks'][0]['instance'], 's0')

    def test_multiple_receivers_are_summed_per_bit(self):
        m, db = self.sample(); m['modules']['pre_norm']['cells']['extra'] = {'type': 'MUX', 'connections': {'A': [2], 'Z': [500]}}
        self.assertEqual(f.actual_loads(m, db)['bits'][0]['load_ff'], 3.5)

    def test_unknown_pin_cap_is_not_zero(self):
        m, db = self.sample(); db['cells']['MUX']['pins']['A']['capacitance'] = None
        with self.assertRaises(GateError): f.actual_loads(m, db)

    def test_missing_receivers_and_constant_bits_are_rejected(self):
        m, db = self.sample(); m['modules']['pre_norm']['cells'].pop('s0')
        with self.assertRaises(GateError): f.actual_loads(m, db)
        m, db = self.sample(); m['modules']['pre_norm']['netnames']['adj_op_out_sft']['bits'][0] = '0'
        with self.assertRaises(GateError): f.actual_loads(m, db)

    def test_sdc_sets_explicit_ff_units_and_literal_bus_ports(self):
        m, db = self.sample(); text = f.sdc(f.actual_loads(m, db), 5.5)
        self.assertIn('set_units -time ns -capacitance fF', text)
        self.assertIn('[get_ports {adj_op_out_sft[0]}]', text)
        self.assertIn('set_load 1.750000000', text)
        self.assertEqual(text.count('set_load '), 27)


class TransferAndReplay(unittest.TestCase):
    def knowledge(self):
        return {'schema': 's2g.physical-rewrite-knowledge.v2', 'report_sha256': 'source',
                'rows': {n: {'acceptance': 'ACCEPTED', 'objective_feasible': True,
                              'measurements': {'routed_setup_ws_ns': score}}
                         for n, score in [('A', 2), ('B', 1), ('AB', 1.5)]},
                'paired_experiments': [{'generation_context': {'parent_id': 'base'},
                    'outcome_labels': {'child_id': 'A', 'verified': True,
                        'physical_status': 'MEASURED_PAIR', 'delta': {'routed_setup_ws_ns': .1}}}]}

    def test_priority_uses_historical_measurements_without_target_prediction(self):
        source = self.knowledge(); before = copy.deepcopy(source); result = f.transfer_plan(source)
        self.assertEqual(result['priority'], ['A','AB','B']); self.assertIsNone(result['numeric_prediction'])
        self.assertEqual(source, before)
        source['rows']['B']['measurements']['routed_setup_ws_ns'] = 3
        self.assertEqual(f.transfer_plan(source)['priority'][0], 'B')

    def test_reject_raw_unit_context_or_failed_experiment(self):
        source = self.knowledge(); source['schema'] = 'raw'
        with self.assertRaises(GateError): f.transfer_plan(source)
        source = self.knowledge(); source['paired_experiments'][0]['outcome_labels']['verified'] = False
        with self.assertRaises(GateError): f.transfer_plan(source)

    def test_over_area_and_failed_queries_consume_budget(self):
        rows = {'base': {'acceptance': 'ACCEPTED', 'routed_area_um2': 10, 'routed_setup_ws_ns': 1},
                'A': {'acceptance': 'ACCEPTED', 'routed_area_um2': 20, 'routed_setup_ws_ns': 2},
                'B': {'acceptance': 'REJECTED', 'routed_area_um2': None, 'routed_setup_ws_ns': None},
                'AB': {'acceptance': 'ACCEPTED', 'routed_area_um2': 11, 'routed_setup_ws_ns': 1.5}}
        r = f.replay(rows, ['A','B','AB'], 2, 12.5)
        self.assertEqual(r['queries'], ['A','B']); self.assertEqual(r['winner'], 'base')
        self.assertEqual(r['over_area_queries'], 1)
        self.assertIsNone(f.replay(rows, ['A'], 1, 5)['winner'])

    def test_duplicate_structures_cannot_consume_two_unique_query_positions(self):
        with self.assertRaises(GateError): f.replay({}, ['A','A'], 2, 12.5)

    def test_extractor_rejects_unknown_revision(self):
        with self.assertRaises(GateError): f.extract('module pre_norm; assign y = a; endmodule')


if __name__ == '__main__': unittest.main()
