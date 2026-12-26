"""Real OpenCores FPU alignment cone and explicit structural-knowledge transfer.

The source parent is sequential. Only the exact combinational fan-in of
adj_op_out_sft is rewritten/proved; no whole-FPU equivalence is claimed.
"""
import copy
import itertools
import math
import re
from .common import identity, require

SCHEMA = 's2g.fpu-alignment-transfer.v1'
WIDTHS = {'expa': 8, 'expb': 8, 'fracta': 23, 'fractb': 23, 'expa_dn': 1,
          'expb_dn': 1, 'expa_lt_expb': 1, 'exp_small': 8, 'exp_large': 8,
          'exp_diff1': 8, 'exp_diff1a': 8, 'exp_diff2': 8, 'exp_diff': 8,
          'op_dn': 1, 'adj_op': 23, 'adj_op_tmp': 27, 'exp_lt_27': 1, 'exp_diff_sft': 5}
TARGET = 'adj_op_out_sft'
CONFIGS = {'base': {'selection': 'before', 'stage_order': 'native'},
           'A': {'selection': 'after', 'stage_order': 'native'},
           'B': {'selection': 'before', 'stage_order': 'msb_first'},
           'AB': {'selection': 'after', 'stage_order': 'msb_first'}}


def extract(source):
    clean = re.sub(r'/\*.*?\*/|//[^\n]*', '', source, flags=re.S)
    statements = {}
    for match in re.finditer(r'\bassign\s+(\w+)\s*=\s*([^;]+);', clean):
        require(match[1] not in statements, 'duplicate source assignment: ' + match[1])
        statements[match[1]] = match[2].strip()
    names = set(WIDTHS) | {TARGET}
    require(names <= statements.keys(), 'source alignment cone differs from supported source revision')
    # Restrict dependency names; this adapter never silently inserts free inputs.
    for name in names:
        expr = re.sub(r"\d+'[sS]?[bBoOdDhH][0-9a-fA-F_xXzZ]+", '', statements[name])
        deps = set(re.findall(r'\b[A-Za-z_]\w*\b', expr))
        require(deps <= names | {'opa', 'opb'}, 'unsupported dependency in ' + name + ': ' + str(deps-names))
    require(re.sub(r'\s+', '', statements[TARGET]) == 'adj_op_tmp>>exp_diff_sft', 'unsupported shift expression')
    header = source[:source.index('`timescale')]
    return header, {name: statements[name] for name in [*WIDTHS, TARGET]}


def render(source, name):
    require(name in CONFIGS, 'unknown structural configuration')
    header, assignments = extract(source); cfg = CONFIGS[name]
    lines = [header.rstrip(), 'module fpu_align27(input [31:0] opa, opb, output [26:0] adj_op_out_sft);']
    for signal, width in WIDTHS.items():
        lines.append(f'wire [{width-1}:0] {signal};' if width > 1 else f'wire {signal};')
    for signal in WIDTHS:
        lines.append(f'assign {signal} = {assignments[signal]};')
    # Region includes exponent comparison, subtraction/clamp, selection and shift.
    first = len(header.rstrip().splitlines()) + 3
    if name == 'base':
        lines.append('assign adj_op_out_sft = ' + assignments[TARGET] + ';')
    else:
        if cfg['selection'] == 'after':
            lines += ['wire [26:0] branch_a = {~expa_dn, fracta, 3\'b0};',
                      'wire [26:0] branch_b = {~expb_dn, fractb, 3\'b0};']
            branches = [('a', 'branch_a'), ('b', 'branch_b')]
        else:
            branches = [('shared', 'adj_op_tmp')]
        for label, previous in branches:
            if cfg['stage_order'] == 'native':
                lines.append(f'wire [26:0] shifted_{label} = {previous} >> exp_diff_sft;')
            else:
                for bit in reversed(range(5)):
                    signal = f'{label}_stage_{bit}'
                    lines.append(f'wire [26:0] {signal} = exp_diff_sft[{bit}] ? ({previous} >> {1 << bit}) : {previous};')
                    previous = signal
                lines.append(f'wire [26:0] shifted_{label} = {previous};')
        if cfg['selection'] == 'after':
            lines.append('assign adj_op_out_sft = expa_lt_expb ? shifted_b : shifted_a;')
        else:
            lines.append('assign adj_op_out_sft = shifted_shared;')
    lines += ['endmodule', '']
    rtl = '\n'.join(lines)
    return rtl, {'regions': [{'id': 'fpu_fraction_alignment', 'file': 'rtl.v',
                             'first_line': first, 'last_line': len(rtl.splitlines()) - 1,
                             'config': cfg, 'source_signal': TARGET,
                             'scope': 'real combinational source cone; exponent context included'}]}


def testbench():
    # 65,536 exponent pairs plus 8,192 deterministic full-word patterns.
    # The oracle uses effective exponent magnitudes and integer division.
    return '''module tb;
reg [31:0] opa,opb;
wire [26:0] adj_op_out_sft;
reg [63:0] numerator,expected;
integer i,ea,eb,da,db,diff,checks,failures;
fpu_align27 dut(.opa(opa),.opb(opb),.adj_op_out_sft(adj_op_out_sft));
initial begin
 checks=0; failures=0;
 for (i=0; i<73728; i=i+1) begin
  if(i<65536) begin
   opa = ((i>>8)<<23) | ((i*1031)&32'h7fffff);
   opb = ((i&255)<<23) | ((i*4093)^32'h007fffff)&32'h7fffff;
  end else begin
   opa = (i*32'h9e3779b9) ^ (i<<13);
   opb = (i*32'h85ebca6b) ^ (i<<7);
  end
  ea=opa[30:23]; eb=opb[30:23];
  da=(ea==0)?1:ea; db=(eb==0)?1:eb;
  diff=(da>db)?(da-db):(db-da);
  if(diff>27) diff=27;
  if(ea>eb) numerator=opb[22:0] + ((eb!=0)?64'd8388608:64'd0);
  else numerator=opa[22:0] + ((ea!=0)?64'd8388608:64'd0);
  expected=(numerator*8)/(64'd1<<diff);
  #1; checks=checks+1;
  if(adj_op_out_sft !== expected[26:0]) failures=failures+1;
 end
 $display("S2G_PASS checks=%0d failures=%0d",checks,failures);
 if(failures!=0) $fatal(1,"S2G_FAIL");
 $finish;
end
endmodule
'''


def spec():
    return {'schema': 's2g.spec.v1', 'design_family': 'opencores_fpu_pre_norm_alignment', 'top': 'fpu_align27',
            'ports': {'opa': {'direction': 'input', 'width': 32, 'signed': False},
                      'opb': {'direction': 'input', 'width': 32, 'signed': False},
                      TARGET: {'direction': 'output', 'width': 27, 'signed': False}},
            'behavior': 'Exact combinational adj_op_out_sft cone extracted from OpenCores pre_norm.v',
            'arithmetic': 'unsigned, fixed-width exponent arithmetic and hidden-bit reconstruction; shift saturates at 27',
            'clocks': [], 'resets': [], 'latency_cycles': 0, 'throughput': 'combinational',
            'protocol': 'all binary input words; includes all exponent encodings; no sequential assumptions',
            'legal_inputs': 'all binary inputs; X/Z excluded', 'parameters': {}, 'open_questions': [],
            'requirements': [{'id': 'ALIGN', 'text': 'preserve every output bit of original alignment cone'}],
            'verification': {'tb_top': 'tb', 'minimum_checks': 73728, 'pass_marker': 'S2G_PASS',
                             'reference_origin': 'unchanged original continuous-assignment expressions, with explicit cone boundary',
                             'test_origin': 'independent effective-exponent and integer-division oracle'},
            'scope': 'combinational cone only; no full FPU or sequential proof claim'}


def actual_loads(mapped, lib_db, signal=TARGET):
    module = mapped['modules']['pre_norm']; net = module['netnames'].get(signal)
    require(net is not None and len(net['bits']) == 27, 'original named parent signal missing or truncated')
    result = []
    for pos, bit in enumerate(net['bits']):
        require(type(bit) is int, 'constant parent signal bit cannot establish an output boundary load')
        sinks = []
        for instance, cell in sorted(module['cells'].items()):
            info = lib_db['cells'].get(cell['type'].upper())
            require(info is not None, 'unmapped parent cell: ' + cell['type'])
            for pin, bits in cell['connections'].items():
                p = info['pins'].get(pin)
                require(p is not None and p['direction'] in ('INPUT', 'OUTPUT'), 'unknown parent pin direction')
                if p['direction'] != 'INPUT':
                    continue
                for index, connected in enumerate(bits):
                    if connected != bit:
                        continue
                    cap = p.get('capacitance')
                    require(type(cap) in (float, int) and math.isfinite(cap) and cap > 0,
                            'unknown receiving-pin capacitance; no zero substitution')
                    sinks.append({'instance': instance, 'master': cell['type'], 'pin': pin,
                                  'pin_bit': index, 'cap_ff': cap})
        require(sinks, 'parent output boundary bit has no observed receivers')
        result.append({'bit': pos, 'parent_net_bit': bit, 'load_ff': sum(s['cap_ff'] for s in sinks), 'sinks': sinks})
    return {'schema': SCHEMA + '.loads', 'signal': signal, 'bits': result,
            'scope': 'actual mapped parent connectivity and receiving-pin capacitance; excludes external wire parasitics',
            'load_unit': 'fF', 'profile_count': 1, 'independent_designs': 1}


def sdc(loads, period):
    lines = ['set_units -time ns -capacitance fF', f'create_clock -name virtual_io -period {period:.6f}',
             'set_input_delay -clock virtual_io -max 0.1 [all_inputs]',
             'set_input_delay -clock virtual_io -min 0.02 [all_inputs]',
             'set_output_delay -clock virtual_io -max 0.1 [all_outputs]',
             'set_output_delay -clock virtual_io -min 0.02 [all_outputs]',
             'set_driving_cell -lib_cell BUF_X1 -pin Z [all_inputs]']
    for bit in loads['bits']:
        lines.append(f'set_load {bit["load_ff"]:.9f} [get_ports {{{TARGET}[{bit["bit"]}]}}]')
    return '\n'.join(lines) + '\n'


def transfer_plan(knowledge):
    require(knowledge.get('schema') == 's2g.physical-rewrite-knowledge.v2', 'canonical unit-corrected knowledge required')
    pairs = knowledge['paired_experiments']
    evidence = next((p for p in pairs if p['generation_context']['parent_id'] == 'base' and
                     p['outcome_labels']['child_id'] == 'A'), None)
    require(evidence and evidence['outcome_labels']['verified'] and
            evidence['outcome_labels']['physical_status'] == 'MEASURED_PAIR', 'no qualified selection-placement experiment')
    require(evidence['outcome_labels']['delta']['routed_setup_ws_ns'] > 0, 'source evidence does not favor this action')
    scores = {}
    for name in ('A', 'AB', 'B'):
        row = knowledge['rows'][name]
        score = row['measurements']['routed_setup_ws_ns']
        require(row['acceptance'] == 'ACCEPTED' and row['objective_feasible'] and
                type(score) in (float, int) and math.isfinite(score), 'unqualified historical structural alternative')
        scores[name] = score
    priority = sorted(scores, key=lambda name: (-scores[name], name))
    return {'schema': SCHEMA + '.generation-plan', 'source_knowledge_sha256': knowledge['report_sha256'],
            'priority': priority, 'historical_ranking_scores_ns': scores,
            'first_action': dict(CONFIGS[priority[0]]),
            'derivation': 'transfer selection-after-computation as the first structural hypothesis; retain A+B and B as alternatives',
            'generalization': 'manually declared logical-shift/mux identity adapter, then verified on the target',
            'mismatches': ['8 to 27 bits', 'left to right shift', 'independent select to exponent-derived select',
                           'tiny fixture load to actual parent receiver loads', 'clamped shift and hidden-bit reconstruction'],
            'numeric_prediction': None, 'model_calls': 0,
            'scope': 'deterministic knowledge-conditioned generation priority, not a learned action model or LLM experiment'}


def replay(rows, priority, budget, cap):
    require(len(set(priority)) == len(priority) and set(priority) <= {'A', 'AB', 'B'}, 'invalid proposal stream')
    seen = ['base'] + priority[:budget]
    feasible = [n for n in seen if rows[n].get('acceptance') == 'ACCEPTED' and
                rows[n].get('routed_area_um2') is not None and rows[n]['routed_area_um2'] <= cap and
                rows[n].get('routed_setup_ws_ns') is not None]
    best = max(feasible, key=lambda n: (rows[n]['routed_setup_ws_ns'], n)) if feasible else None
    return {'budget': budget, 'queries': priority[:budget], 'winner': best,
            'best_slack_ns': rows[best]['routed_setup_ws_ns'] if best else None,
            'over_area_queries': sum(rows[n].get('routed_area_um2') is not None and rows[n]['routed_area_um2'] > cap
                                     for n in priority[:budget])}
