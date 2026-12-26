import copy
from pathlib import Path
import subprocess
import tempfile
import unittest

from s2g.common import GateError
from s2g import real_shift_cases_v1 as r


SOURCES = {
    'picorv32': "/* Example source license */\nmodule original; always @* alu_shr = $signed({instr_sra || instr_srai ? reg_op1[31] : 1'b0, reg_op1}) >>> reg_op2[4:0]; endmodule",
    'axispacker': "// Example source license\nmodule original; always @* begin w_packed_data=0; w_packed_data = { {(DW){1'b0}}, mid_data } | ( { {(DW){1'b0}}, skd_data } << (mid_fill * 8)); end endmodule",
}
TOOLS = Path('/opt/OpenROAD/oss-cad-suite/bin')


class SourceBoundaries(unittest.TestCase):
    def test_ambiguous_or_changed_original_is_rejected(self):
        for case, source in SOURCES.items():
            with self.assertRaises(GateError): r.original_expression(case, source + source)
        with self.assertRaises(GateError):
            r.original_expression('picorv32', SOURCES['picorv32'].replace('>>>', '>>'))
        with self.assertRaises(GateError):
            r.original_expression('axispacker', SOURCES['axispacker'].replace('* 8', '* 4'))

    def simulate(self, case, rtl):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp); (p / 'rtl.v').write_text(rtl); (p / 'tb.v').write_text(r.testbench(case))
            subprocess.run([str(TOOLS / 'iverilog'), '-g2012', '-s', 'tb', '-o', str(p / 'sim'), str(p / 'rtl.v'), str(p / 'tb.v')],
                           check=True, capture_output=True, timeout=30)
            return subprocess.run([str(TOOLS / 'vvp'), str(p / 'sim')], capture_output=True, text=True, timeout=30)

    def test_signed_intermediate_stages_preserve_negative_fill(self):
        for name in r.CASES['picorv32']['names']:
            result = self.simulate('picorv32', r.render('picorv32', SOURCES['picorv32'], name))
            self.assertEqual(result.returncode, 0, result.stdout)
            self.assertIn('failures=0', result.stdout)

    def test_unsigned_stage_regression_is_caught(self):
        rtl = r.render('picorv32', SOURCES['picorv32'], 'B')
        # Keeping the initial operand signed is insufficient: ternary context
        # makes later arithmetic shifts logical when intermediate wires are unsigned.
        rtl = rtl.replace('wire signed [32:0] shared_stage_', 'wire [32:0] shared_stage_')
        self.assertNotEqual(self.simulate('picorv32', rtl).returncode, 0)

    def test_large_encoded_byte_shifts_keep_zero_contribution(self):
        for name in r.CASES['axispacker']['names']:
            result = self.simulate('axispacker', r.render('axispacker', SOURCES['axispacker'], name))
            self.assertEqual(result.returncode, 0, result.stdout)


class ReceiverLoadBoundaries(unittest.TestCase):
    def fixture(self):
        c = r.CASES['picorv32']; bits = list(range(100,132))
        m = dict(modules={c['parent']: dict(netnames={c['target']: dict(bits=bits)},
             cells={f'u{i}': dict(type='BUF', connections=dict(A=[b], Z=[b+100])) for i,b in enumerate(bits)})})
        db = dict(cells={'BUF': dict(pins={'A': dict(direction='INPUT', capacitance=2),
                                        'Z': dict(direction='OUTPUT', max_capacitance=999)})})
        return m, db

    def test_only_receiving_input_caps_are_used(self):
        m, db = self.fixture()
        result = r.actual_loads('picorv32', m, db)
        self.assertTrue(all(b['load_ff'] == 2 for b in result['bits']))
        self.assertIn('set_load 2.000000000 [get_ports {alu_shr[0]}]', r.sdc('picorv32', result, 2))

    def test_missing_receivers_or_capacitance_fail_closed(self):
        m, db = self.fixture(); del m['modules']['picorv32']['cells']['u0']
        with self.assertRaises(GateError): r.actual_loads('picorv32', m, db)

    def test_hierarchy_metadata_is_not_an_electrical_cell(self):
        m, db = self.fixture()
        m['modules']['picorv32']['cells']['scope'] = dict(type='$scopeinfo', connections={})
        self.assertEqual(len(r.actual_loads('picorv32', m, db)['bits']), 32)
        m['modules']['picorv32']['cells']['scope']['connections'] = dict(A=[100])
        with self.assertRaises(GateError): r.actual_loads('picorv32', m, db)
        m, db = self.fixture(); db['cells']['BUF']['pins']['A']['capacitance'] = None
        with self.assertRaises(GateError): r.actual_loads('picorv32', m, db)


if __name__ == '__main__': unittest.main()
