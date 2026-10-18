"""Timing-stress pilot helpers: SDC rewrite, shifted promotion, directory tags."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import timing_stress_alu as T  # noqa: E402
from s2g.common import GateError  # noqa: E402

SDC = ('# Development stress target.\ncreate_clock -name virtual_io -period 6.0\n'
       'set_input_delay -clock virtual_io -max 2.0 [all_inputs]\n')


class TimingStress(unittest.TestCase):
    def test_sdc_changes_only_the_clock_period(self):
        out = T.sdc_for(SDC, 5.625, 6.0)
        body = out.split('\n', 1)[1]
        self.assertEqual(body, SDC.replace('-period 6.0', '-period 5.625'))
        with self.assertRaises(GateError):
            T.sdc_for(SDC + 'create_clock -name virtual_io -period 6.0\n', 5.5, 6.0)  # ambiguous clock

    def test_promotion_uses_slack_shifted_by_the_period_change(self):
        golden = {'functional': 'PASS', 'mapped_proof': 'PASS', 'area_um2': 100, 'setup_ws_ns': 0.3, 'fingerprint': 'g'}
        row = dict(golden, area_um2=90, setup_ws_ns=0.3, fingerprint='c')
        self.assertTrue(T.shifted_promotable(row, golden, 0.25))
        self.assertTrue(T.shifted_promotable(row, golden, 0.3))
        self.assertFalse(T.shifted_promotable(row, golden, 0.5))
        self.assertFalse(T.shifted_promotable(dict(row, setup_ws_ns=None), golden, 0.0))

    def test_tags_are_filesystem_safe_and_distinct(self):
        self.assertEqual([T.tag(p) for p in (5.75, 5.625, 5.5)], ['P5p75', 'P5p625', 'P5p5'])


if __name__ == '__main__':
    unittest.main()
