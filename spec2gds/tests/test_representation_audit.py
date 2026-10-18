"""Math and recipe controls for the offline representation audit."""
import sys
import unittest
from pathlib import Path
BASE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(BASE/'scripts'))
from representation_audit import eta_squared, ranks, spearman, script, RECIPES
from s2g.common import read


class RepresentationAudit(unittest.TestCase):
    def test_spearman_uses_average_ranks_for_ties_and_handles_constants(self):
        self.assertEqual(ranks([4,1,1,2]),[4,1.5,1.5,3])
        self.assertAlmostEqual(spearman([1,1,3],[5,5,7]),1)
        self.assertAlmostEqual(spearman([1,2,3],[7,5,1]),-1)
        self.assertIsNone(spearman([1,1],[2,3]))

    def test_group_variance_does_not_claim_interaction_as_main_effect(self):
        rows=[{'config':{'a':a,'b':b},'routed_area':10+(1 if a==b else -1)} for a in (0,1) for b in (0,1)]
        self.assertEqual(eta_squared(rows,('a',)),0)
        self.assertEqual(eta_squared(rows,('a','b')),1)

    def test_default_recipe_preserves_current_mapping_and_cell_exclusions(self):
        ctx=read(BASE/'runs/alu-routed-landscape-current-v1/inputs/riscv32/context.json')
        text=script(ctx,'m',Path('/tmp/a.v'),Path('/tmp'), 'default')
        self.assertIn('synth -top m -flatten -run begin:fine',text)
        self.assertIn('synth -top m -flatten -run fine:',text)
        self.assertNotIn(' -script ',text)
        for cell in ctx['dont_use']:self.assertIn('-dont_use '+cell,text)


if __name__=='__main__':unittest.main()
