"""Source-bound combinational cases for independent-family rewrite replication.

Parent modules are used for receiving-pin load extraction only. Candidates
preserve the complete binary domain of their extracted combinational cone.
"""
import math
import re
from .common import require

CASES = {
    'picorv32': dict(top='pico_shr32', parent='picorv32', target='alu_shr', width=32,
                    names=['base', 'A', 'B', 'AB'],
                    ports={'reg_op1': 32, 'reg_op2': 32, 'instr_sra': 1, 'instr_srai': 1}),
    'axispacker': dict(top='axis_pack32', parent='axispacker', target='w_packed_data', width=64,
                      names=['base', 'LSB', 'B'],
                      ports={'mid_data': 32, 'skd_data': 32, 'mid_fill': 4}),
}


def original_expression(case, source):
    clean = re.sub(r'/\*.*?\*/|//[^\n]*', '', source, flags=re.S)
    target = CASES[case]['target']
    expressions = [x.strip() for x in re.findall(r'\b' + target + r'\s*=\s*([^;]+);', clean)]
    expressions = [x for x in expressions if x != '0']
    require(len(expressions) == 1, 'ambiguous source-cone assignment')
    normalized = re.sub(r'\s+', '', expressions[0])
    expected = {'picorv32': "$signed({instr_sra||instr_srai?reg_op1[31]:1'b0,reg_op1})>>>reg_op2[4:0]",
                'axispacker': "{{(DW){1'b0}},mid_data}|({{(DW){1'b0}},skd_data}<<(mid_fill*8))"}
    require(normalized == expected[case], 'source revision differs from qualified expression')
    return expressions[0]


def render(case, source, name):
    c = CASES[case]; require(name in c['names'], 'unknown variant')
    expression = original_expression(case, source)
    # Keep upstream copyright and license text in every derived artifact.
    header = source[:source.index('*/') + 2] if source.lstrip().startswith('/*') else '\n'.join(
        line for line in source[:re.search(r'\bmodule\s+', source).start()].splitlines() if line.lstrip().startswith('//'))
    ports = [f'input [{w-1}:0] {p}' for p, w in c['ports'].items()]
    ports.append(f"output [{c['width']-1}:0] {c['target']}")
    lines = [header, f"module {c['top']}({', '.join(ports)});", 'localparam DW=32;']
    if name == 'base':
        lines.append(f"assign {c['target']} = {expression};")
    elif case == 'picorv32':
        lines.append('wire mode = instr_sra || instr_srai;')
        if name == 'B':
            lines.append("wire signed [32:0] operand = {mode ? reg_op1[31] : 1'b0, reg_op1};")
            branches = [('shared', 'operand', 33, True)]
        else:
            lines += ['wire [31:0] logical_operand = reg_op1;', 'wire signed [31:0] signed_operand = reg_op1;']
            branches = [('logical', 'logical_operand', 32, False), ('arithmetic', 'signed_operand', 32, True)]
        for label, previous, width, signed in branches:
            cast = '$signed' if signed else '$unsigned'
            op = '>>>' if signed else '>>'
            if name == 'A':
                lines.append(f'wire [{width-1}:0] shifted_{label} = {cast}({previous}) {op} reg_op2[4:0];')
            else:
                for bit in reversed(range(5)):
                    signal = f'{label}_stage_{bit}'
                    qualifier = 'signed ' if signed else ''
                    lines.append(f'wire {qualifier}[{width-1}:0] {signal} = reg_op2[{bit}] ? ({cast}({previous}) {op} {1<<bit}) : {previous};')
                    previous = signal
                lines.append(f'wire [{width-1}:0] shifted_{label} = {previous};')
        value = 'shifted_shared[31:0]' if name == 'B' else 'mode ? shifted_arithmetic : shifted_logical'
        lines.append('assign alu_shr = ' + value + ';')
    else:
        previous = 'wide_data'
        lines.append("wire [63:0] wide_data = {32'b0, skd_data};")
        for bit in (range(4) if name == 'LSB' else reversed(range(4))):
            signal = f'stage_{bit}'
            lines.append(f'wire [63:0] {signal} = mid_fill[{bit}] ? ({previous} << {8*(1<<bit)}) : {previous};')
            previous = signal
        lines.append(f"assign w_packed_data = {{32'b0, mid_data}} | {previous};")
    lines += ['endmodule', '']
    return '\n'.join(lines)


def spec(case):
    c = CASES[case]
    ports = {p: dict(direction='input', width=w, signed=False) for p, w in c['ports'].items()}
    ports[c['target']] = dict(direction='output', width=c['width'], signed=False)
    return dict(schema='s2g.spec.v1', design_family=case + '_real_shift_cone', top=c['top'], ports=ports,
                behavior='Exact original combinational expression at ' + c['parent'] + '/' + c['target'],
                arithmetic='Fixed-width Verilog; preserve all shift values, truncation and signed fill',
                clocks=[], resets=[], latency_cycles=0, throughput='combinational',
                protocol='all binary inputs, including all encoded shift counts; no protocol reachability assumptions',
                legal_inputs='all binary inputs; X/Z excluded', parameters={}, open_questions=[],
                requirements=[dict(id='EXACT', text='Preserve every output bit of original cone')],
                verification=dict(tb_top='tb', minimum_checks=4096 if case == 'picorv32' else 2048,
                                  pass_marker='S2G_PASS', reference_origin='unchanged archived source expression',
                                  test_origin='independent bit-index integer oracle'),
                scope='combinational cone only; no full parent functional or sequential proof')


def testbench(case):
    if case == 'picorv32':
        return '''module tb;
reg [31:0] reg_op1,reg_op2;
reg instr_sra,instr_srai;
wire [31:0] alu_shr;
reg [31:0] expected;
integer i,j,k,checks,failures;
pico_shr32 dut(reg_op1,reg_op2,instr_sra,instr_srai,alu_shr);
initial begin
checks=0;failures=0;
for(i=0;i<4096;i=i+1) begin
 reg_op1=(i*32'h9e3779b9)^(32'h80000001>>(i%32));
 reg_op2=(i*32'h85ebca60)|(i%32);
 instr_sra=(i/32)%2;instr_srai=(i/64)%2;
 for(j=0;j<32;j=j+1) begin
  k=j+(reg_op2%32);
  if(k<32) expected[j]=reg_op1[k];
  else expected[j]=(instr_sra||instr_srai)&&reg_op1[31];
 end
 #1;checks=checks+1;if(alu_shr!==expected) failures=failures+1;
end
$display("S2G_PASS checks=%0d failures=%0d",checks,failures);
if(failures!=0) $fatal(1,"S2G_FAIL");
$finish;end
endmodule
'''
    return '''module tb;
reg [31:0] mid_data,skd_data;
reg [3:0] mid_fill;
wire [63:0] w_packed_data;
reg [63:0] expected;
integer i,j,k,checks,failures;
axis_pack32 dut(mid_data,skd_data,mid_fill,w_packed_data);
initial begin
checks=0;failures=0;
for(i=0;i<2048;i=i+1) begin
 mid_data=(i*32'h9e3779b9)^32'h80000001;
 skd_data=(i*32'h85ebca6b)^32'h55555555;mid_fill=i%16;
 expected=0;expected[31:0]=mid_data;
 for(j=0;j<32;j=j+1) begin
  k=j+8*mid_fill;
  if(k<64) expected[k]=expected[k]|skd_data[j];
 end
 #1;checks=checks+1;if(w_packed_data!==expected) failures=failures+1;
end
$display("S2G_PASS checks=%0d failures=%0d",checks,failures);
if(failures!=0) $fatal(1,"S2G_FAIL");
$finish;end
endmodule
'''


def actual_loads(case, mapped, lib_db):
    c = CASES[case]; module = mapped['modules'][c['parent']]
    net = module['netnames'].get(c['target'])
    require(net and len(net['bits']) == c['width'], 'parent boundary missing or truncated')
    receivers = {}
    for instance, cell in sorted(module['cells'].items()):
        # Yosys emits hierarchy annotations after flattening helper modules.
        # They have no electrical pins and are not an unmapped logic cell.
        if cell['type'] == '$scopeinfo':
            require(not cell.get('connections'), 'scope metadata unexpectedly has electrical pins')
            continue
        info = lib_db['cells'].get(cell['type'].upper())
        require(info is not None, 'unmapped parent cell ' + cell['type'])
        for pin, bits in cell['connections'].items():
            p = info['pins'].get(pin)
            require(p and p['direction'] in ('INPUT', 'OUTPUT'), 'unknown parent pin')
            if p['direction'] != 'INPUT': continue
            cap = p.get('capacitance')
            for index, bit in enumerate(bits):
                if bit not in net['bits']: continue
                require(type(cap) in (float, int) and math.isfinite(cap) and cap > 0, 'missing input-pin capacitance')
                receivers.setdefault(bit, []).append(dict(instance=instance, master=cell['type'], pin=pin, pin_bit=index, cap_ff=cap))
    result = []
    for pos, bit in enumerate(net['bits']):
        require(type(bit) is int and receivers.get(bit), 'no observed receivers for boundary bit ' + str(pos))
        sinks = receivers[bit]
        result.append(dict(bit=pos, parent_net_bit=bit, load_ff=sum(s['cap_ff'] for s in sinks), sinks=sinks))
    return dict(signal=c['target'], bits=result, load_unit='fF',
                scope='actual parent receiving-cell pins at declared partition; no wire parasitics or flat-layout claim')


def sdc(case, loads, period):
    lines = ['set_units -time ns -capacitance fF', f'create_clock -name virtual_io -period {period:.6f}',
             'set_input_delay -clock virtual_io -max 0.1 [all_inputs]',
             'set_input_delay -clock virtual_io -min 0.02 [all_inputs]',
             'set_output_delay -clock virtual_io -max 0.1 [all_outputs]',
             'set_output_delay -clock virtual_io -min 0.02 [all_outputs]',
             'set_driving_cell -lib_cell BUF_X1 -pin Z [all_inputs]']
    for bit in loads['bits']:
        lines.append(f"set_load {bit['load_ff']:.9f} [get_ports {{{CASES[case]['target']}[{bit['bit']}]}}]")
    return '\n'.join(lines) + '\n'
