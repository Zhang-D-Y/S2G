from pathlib import Path
import tempfile
import unittest

from s2g import registered_parent_v1 as r,verify
from s2g.common import GateError, read


BASE=Path(__file__).resolve().parents[1]


class TransitionProof(unittest.TestCase):
    def check(self, candidate):
        ctx=read(BASE/'configs/local-nangate45.json')
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)
            gold='module toy(input clk,input [3:0] x,output reg [3:0] q); always @(posedge clk) q<=q+x; endmodule'
            (p/'gold.v').write_text(gold);(p/'gate.v').write_text(candidate)
            return r.proof(ctx,p,'check',p/'gold.v',p/'gate.v','toy')

    def test_equivalent_transition_for_arbitrary_paired_states(self):
        result=self.check('module toy(input clk,input [3:0] x,output reg [3:0] q); always @(posedge clk) q<=x+q; endmodule')
        self.assertEqual(result['register_bits'],4)
        self.assertIn('all binary',result['scope'])

    def test_wrong_next_state_is_rejected(self):
        with self.assertRaises(GateError):
            self.check('module toy(input clk,input [3:0] x,output reg [3:0] q); always @(posedge clk) q<=q+x+1; endmodule')

    def test_clock_edge_change_is_rejected(self):
        with self.assertRaisesRegex(GateError,'clock/edge'):
            self.check('module toy(input clk,input [3:0] x,output reg [3:0] q); always @(negedge clk) q<=q+x; endmodule')

    def test_new_pipeline_state_is_rejected(self):
        with self.assertRaises(GateError):
            self.check('module toy(input clk,input [3:0] x,output reg [3:0] q);reg [3:0] extra;always @(posedge clk) begin extra<=q+x;q<=extra;end endmodule')

    def test_new_initialization_is_rejected(self):
        with self.assertRaisesRegex(GateError,'initialization'):
            self.check('module toy(input clk,input [3:0] x,output reg [3:0] q);initial q=0;always @(posedge clk) q<=q+x; endmodule')

    def test_register_renaming_is_unsupported_not_silently_assumed(self):
        with self.assertRaises(GateError):
            self.check('module toy(input clk,input [3:0] x,output [3:0] q);reg [3:0] renamed;assign q=renamed ^ 4\'hF; always @(posedge clk) renamed<=renamed+x; endmodule')

    def test_latch_is_rejected(self):
        with self.assertRaises(GateError):
            self.check('module toy(input clk,input [3:0] x,output reg [3:0] q);always @* if(clk) q=x;endmodule')

    def test_gate_library_positive_flop_representation(self):
        module=dict(ports={'clk':dict(direction='input',bits=[2])},
            netnames={'q':dict(bits=[3],attributes={})},
            cells={'ff':dict(type='$_DFF_P_',connections={'C':[2],'D':[4],'Q':[3]})})
        self.assertEqual(r.state_bits(module)[1:],([3],[4]))
        module['cells']['ff']['type']='$_DFF_N_'
        with self.assertRaises(GateError):r.state_bits(module)

    def constant_deletion(self,constant):
        ctx=read(BASE/'configs/local-nangate45.json')
        gold=dict(attributes={},ports={'clk':dict(direction='input',bits=[2]),'x':dict(direction='input',bits=[5]),
            'q':dict(direction='output',bits=[3,4])},
            netnames={'clk':dict(bits=[2],attributes={}), 'x':dict(bits=[5],attributes={}), 'q':dict(bits=[3,4],attributes={})},
            cells={'ff':dict(type='$dff',parameters={'CLK_POLARITY':'1','WIDTH':'10'},
                            port_directions={'CLK':'input','D':'input','Q':'output'},
                            connections={'CLK':[2],'D':[5,'0'],'Q':[3,4]})})
        import copy
        gate=copy.deepcopy(gold);gate['ports']['q']['bits']=[3,constant];gate['netnames']['q']['bits']=[3,constant]
        gate['cells']['ff']['connections']['D']=[5];gate['cells']['ff']['connections']['Q']=[3]
        gate['cells']['ff']['parameters']['WIDTH']='1'
        keys=r.state_bits(gold)[0]
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)
            g=r.cut_model(ctx,p,'gold',gold,'toy',keys)
            c=r.cut_model(ctx,p,'gate',gate,'toy',keys,allow_constants=True)
            return verify.proof(ctx,p,'constant_deleted',g,c,'toy')

    def test_constant_register_deletion_requires_same_next_state(self):
        self.assertEqual(self.constant_deletion('0')['status'],'PASS')
        with self.assertRaises(GateError):self.constant_deletion('1')


class StaticEndpointCoverage(unittest.TestCase):
    def sample(self):
        log='''S2G_CHECK_SETUP_BEGIN
Warning: There is 1 unconstrained endpoint.
fracta_out[0]
S2G_CHECK_SETUP_END
S2G_ENDPOINTS 2
S2G_SETUP_WS 1e-9
S2G_HOLD_WS 1e-10
S2G_SETUP_TNS 0
S2G_STA_COMPLETE
'''
        return log,dict(exit_code=0,timed_out=False)

    def test_proved_static_output_is_classified_and_warning_retained(self):
        log,j=self.sample();t=r.parse_static_aware_sta(log,'{"checks":[]}',j,['fracta_out[0]'])
        self.assertEqual(t['status'],'VALID')
        self.assertEqual(t['static_endpoint_coverage']['raw_unconstrained_count'],1)
        self.assertIn('Warning:',t['check_setup'][0])

    def test_any_unproved_endpoint_remains_unknown(self):
        log,j=self.sample()
        self.assertEqual(r.parse_static_aware_sta(log,'{"checks":[]}',j,[])['status'],'UNKNOWN')
        log=log.replace('fracta_out[0]','internal/D')
        self.assertEqual(r.parse_static_aware_sta(log,'{"checks":[]}',j,['fracta_out[0]'])['status'],'UNKNOWN')

    def test_missing_clock_or_wrong_count_cannot_be_reclassified(self):
        log,j=self.sample()
        log=log.replace('fracta_out[0]\n','fracta_out[0]\nWarning: no clock\n')
        self.assertEqual(r.parse_static_aware_sta(log,'{"checks":[]}',j,['fracta_out[0]'])['status'],'UNKNOWN')


if __name__=='__main__':unittest.main()
