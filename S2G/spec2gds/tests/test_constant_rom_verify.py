"""The opt-in proof representation accepts a ROM and still rejects bugs/state."""
from pathlib import Path
import tempfile
import unittest
from s2g import constant_rom_verify_v1 as rom
from s2g.common import GateError,read

BASE=Path(__file__).resolve().parents[1]
RTL='''module act(input [2:0] x, output reg [3:0] y);
always @* case(x)
0:y=7; 1:y=3; 2:y=9; 3:y=2; 4:y=1; 5:y=8; 6:y=4; 7:y=5;
endcase
endmodule
'''
TB='''module tb;reg [2:0] x;wire [3:0] y;integer i,e;reg[3:0] ex[0:7];
act dut(x,y);initial begin
ex[0]=7;ex[1]=3;ex[2]=9;ex[3]=2;ex[4]=1;ex[5]=8;ex[6]=4;ex[7]=5;
e=0;for(i=0;i<8;i=i+1)begin x=i;#1;if(y!==ex[i])e=e+1;end
$display("PASS checks=8 failures=%0d",e);$finish;end endmodule
'''


class ConstantROM(unittest.TestCase):
    def check(self,candidate):
        ctx=read(BASE/'configs/local-nangate45.json');ctx['timeout_s']=30
        spec={'top':'act','clocks':[],'resets':[],'latency_cycles':0,
              'ports':{'x':{'direction':'input','width':3,'signed':False},'y':{'direction':'output','width':4,'signed':False}},
              'verification':{'tb_top':'tb','pass_marker':'PASS','minimum_checks':8}}
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'frozen').mkdir();(root/'run').mkdir()
            (root/'frozen/reference.v').write_text(RTL);(root/'frozen/tb.v').write_text(TB)
            (root/'candidate.v').write_text(candidate)
            return rom.functional(root,root/'run',root/'candidate.v',spec,ctx)

    def test_rom_passes_simulation_and_symbolic_equivalence(self):
        self.assertEqual(self.check(RTL)['status'],'PASS')

    def test_wrong_literal_is_not_hidden_by_rom_expansion(self):
        with self.assertRaisesRegex(GateError,'positive passing evidence'):self.check(RTL.replace('2:y=9','2:y=8'))

    def test_sequential_state_remains_forbidden(self):
        with self.assertRaisesRegex(GateError,'state remains'):
            self.check('module act(input [2:0] x,output reg [3:0] y);always @(posedge x[0]) y<=x;endmodule')

    def test_writable_memory_remains_forbidden(self):
        with self.assertRaisesRegex(GateError,'state remains'):
            self.check('module act(input [2:0] x,output [3:0] y);reg [3:0] mem[0:7];always @(posedge x[0]) mem[x]<=x;assign y=mem[x];endmodule')

    def test_symbolic_proof_rejects_a_wrong_rom_literal(self):
        ctx=read(BASE/'configs/local-nangate45.json');ctx['timeout_s']=30
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);g=root/'gold.v';bad=root/'bad.v'
            g.write_text(RTL);bad.write_text(RTL.replace('2:y=9','2:y=8'))
            with self.assertRaises(GateError):rom.proof(ctx,root,'negative',g,bad,'act')
            self.assertIn('proof did fail',(root/'negative.log').read_text())


if __name__=='__main__':unittest.main()
