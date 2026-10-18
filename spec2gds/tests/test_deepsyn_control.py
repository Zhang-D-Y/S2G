"""Regression for ABC's per-restart timeout semantics."""
import sys
import tempfile
import unittest
from pathlib import Path
BASE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(BASE/'scripts'))
import deepsyn_control
from s2g.common import read


class DeepSynControl(unittest.TestCase):
    def test_single_restart_limits_search_before_returning_to_mapping(self):
        ctx=read(BASE/'runs/alu-routed-landscape-current-v1/inputs/riscv32/context.json')
        for recipe in ('deepsyn_30s','share_deepsyn_30s'):
            with self.subTest(recipe=recipe),tempfile.TemporaryDirectory() as d:
                run=Path(d);deepsyn_control.bounded_script(ctx,'m',run/'rtl.v',run,recipe)
                text=(run/'abc.script').read_text()
                self.assertIn('&deepsyn -I 1 -J 20 -T 30 -S 17;',text)
                self.assertNotIn('-I 1000',text)
                self.assertTrue(text.rstrip().endswith('&dch -f; &nf; &put'))


if __name__=='__main__':unittest.main()
