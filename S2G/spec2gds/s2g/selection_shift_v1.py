"""Complete combinational fixtures for selection placement x shifter stage order.

This is a controlled operator qualification slice, not a learned optimizer or a
new independent application benchmark. No keep/dont_touch attributes are used.
"""
import math
from .common import identity, require

VERSION = 's2g.selection-shift.v1'
CONFIGS = {
    'base': {'selection': 'before', 'stage_order': 'lsb_first'},
    'A': {'selection': 'after', 'stage_order': 'lsb_first'},
    'B': {'selection': 'before', 'stage_order': 'msb_first'},
    'AB': {'selection': 'after', 'stage_order': 'msb_first'},
}


def shape(width):
    require(type(width) is int and width in (4, 8, 16, 32), 'width must be 4, 8, 16 or 32')
    return width, int(math.log2(width))


def oracle(a, b, select, shift, width):
    width, _ = shape(width)
    return ((b if select else a) << shift) & ((1 << width) - 1)


def render(width, config):
    width, sw = shape(width)
    require(config in CONFIGS.values(), 'unsupported complete structure configuration')
    lines = [f'module select_shift(input [{width-1}:0] a, b,',
             f'  input sel, input [{sw-1}:0] sh, output [{width-1}:0] y);']
    first = len(lines) + 1
    order = list(range(sw))
    if config['stage_order'] == 'msb_first':
        order.reverse()
    if config['selection'] == 'before':
        lines += [f'wire [{width-1}:0] selected;', 'assign selected = sel ? b : a;']
        branches = [('shared', 'selected')]
    else:
        branches = [('left', 'a'), ('right', 'b')]
    for branch, previous in branches:
        for level, bit in enumerate(order):
            signal = f'{branch}_stage_{level}'
            lines += [f'wire [{width-1}:0] {signal};',
                      f'assign {signal} = sh[{bit}] ? ({previous} << {1 << bit}) : {previous};']
            previous = signal
    if config['selection'] == 'before':
        lines += [f'assign y = shared_stage_{sw-1};']
    else:
        lines += [f'assign y = sel ? right_stage_{sw-1} : left_stage_{sw-1};']
    last = len(lines)
    lines += ['endmodule', '']
    return '\n'.join(lines), {
        'schema': VERSION + '.regions', 'regions': [{
            'id': 'select_shift_dataflow', 'first_line': first, 'last_line': last,
            'inputs': ['a', 'b', 'sel', 'sh'], 'outputs': ['y'],
            'semantic_identity': identity([VERSION, width, 'y=(sel?b:a)<<sh modulo 2**width']),
            'config': dict(config), 'association_scope': 'whole combinational rewrite region',
        }],
    }


def reference(width):
    width, sw = shape(width)
    return (f'module select_shift(input [{width-1}:0] a, b, input sel, '
            f'input [{sw-1}:0] sh, output [{width-1}:0] y);\n'
            'assign y = (sel ? b : a) << sh;\nendmodule\n')


def testbench(width):
    width, sw = shape(width)
    # The independent TB oracle uses multiplication rather than the shift network.
    exhaustive = width == 4
    count = (1 << (2 * width + sw + 1)) if exhaustive else 8192
    if exhaustive:
        assign = f'{{a,b,sel,sh}} = i;'
    else:
        assign = (f'a = ((i * 73) ^ (i >> 3)); b = ((i * 151) ^ (i >> 5)); '
                  f'sel = (i >> {sw}) & 1; sh = i % {width};')
    return f'''module tb;
reg [{width-1}:0] a,b;
reg sel;
reg [{sw-1}:0] sh;
wire [{width-1}:0] y;
reg [{2*width-1}:0] expected;
integer i, checks, failures;
select_shift dut(.a(a),.b(b),.sel(sel),.sh(sh),.y(y));
initial begin
  checks=0; failures=0;
  for (i=0; i<{count}; i=i+1) begin
    {assign}
    expected = (sel ? b : a);
    expected = expected * (64'd1 << sh);
    #1;
    checks=checks+1;
    if (y !== expected[{width-1}:0]) failures=failures+1;
  end
  $display("S2G_PASS checks=%0d failures=%0d", checks, failures);
  if (failures != 0) $fatal(1,"S2G_FAIL");
  $finish;
end
endmodule
''', count, exhaustive


def sdc():
    # Deliberately declared late-select engineering fixture; not production timing.
    return '''create_clock -name virtual_io -period 10.0
set_input_delay -clock virtual_io -max 1.0 [all_inputs]
set_input_delay -clock virtual_io -max 3.0 [get_ports sel]
set_input_delay -clock virtual_io -min 0.2 [all_inputs]
set_output_delay -clock virtual_io -max 2.0 [all_outputs]
set_output_delay -clock virtual_io -min 0.2 [all_outputs]
set_driving_cell -lib_cell BUF_X1 -pin Z [all_inputs]
set_load 0.005 [all_outputs]
'''


def spec(width, count):
    width, sw = shape(width)
    ports = {name: {'direction': 'input', 'width': width, 'signed': False} for name in ('a', 'b')}
    ports.update(sel={'direction': 'input', 'width': 1, 'signed': False},
                 sh={'direction': 'input', 'width': sw, 'signed': False},
                 y={'direction': 'output', 'width': width, 'signed': False})
    return {'schema': 's2g.spec.v1', 'design_family': 'selection_shift_operator_fixture',
            'top': 'select_shift', 'ports': ports, 'clocks': [], 'resets': [], 'latency_cycles': 0,
            'behavior': 'y = ((sel ? unsigned(b) : unsigned(a)) << sh) modulo 2**width',
            'arithmetic': 'unsigned fixed-width logical shift; discard bits above output width',
            'throughput': 'combinational', 'protocol': 'always active; no handshake',
            'legal_inputs': 'all binary combinations; X/Z excluded from SAT domain',
            'parameters': {}, 'requirements': [{'id': 'SHIFT', 'text': 'exact fixed-width selected left shift'}],
            'open_questions': [],
            'verification': {'tb_top': 'tb', 'pass_marker': 'S2G_PASS', 'minimum_checks': count,
                             'reference_origin': 'builtin operator fixture: native selected logical shift',
                             'test_origin': 'independent fixed-width integer multiplication oracle'},
            'scope': 'programmatic operator smoke; no application-spec human review attestation'}
