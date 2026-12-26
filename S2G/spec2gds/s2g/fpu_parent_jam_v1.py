"""Source-bound shift/sticky fusion in the complete registered pre_norm parent."""
import re
from .common import require

NAMES=('base','control_msb','jam_lsb','jam_msb')
OUTPUTS={'fracta_out':27,'fractb_out':27,'exp_dn_out':8,'sign':1,'nan_sign':1,
         'result_zero_sign':1,'fasu_op':1}
INPUTS={'clk':1,'rmode':2,'add':1,'opa':32,'opb':32,'opa_nan':1,'opb_nan':1}


def render(source,name):
    require(name in NAMES,'unknown parent choice')
    require('module pre_norm(' in source,'unsupported parent source')
    shift=r'assign\s+adj_op_out_sft\s*=\s*adj_op_tmp\s*>>\s*exp_diff_sft\s*;'
    sticky=r'always\s*@\(exp_diff_sft or adj_op_tmp\).*?endcase'
    require(len(re.findall(shift,source))==1,'shift source revision differs')
    block=re.search(sticky,source,re.S);require(block,'sticky case missing')
    require(len(re.findall(r'\b\d+:\s*sticky\s*=',block[0]))==28,'unexpected sticky cases')
    if name=='base':return source
    lines=[];value='adj_op_tmp';jam="1'b0"
    order=range(5) if name=='jam_lsb' else reversed(range(5))
    for bit in order:
        amount=1<<bit;n=f's2g_shift_{bit}'
        lines.append(f'wire [26:0] {n} = exp_diff_sft[{bit}] ? ({value} >> {amount}) : {value};')
        if name.startswith('jam_'):
            j=f's2g_jam_{bit}'
            lines.append(f'wire {j} = {jam} | (exp_diff_sft[{bit}] & (|{value}[{amount-1}:0]));')
            jam=j
        value=n
    lines.append('assign adj_op_out_sft = '+value+';')
    result=re.sub(shift,'\n'.join(lines),source,count=1)
    if name.startswith('jam_'):
        result,n=re.subn(r'\breg\s+sticky\s*;', 'wire sticky;',result,count=1);require(n==1,'sticky declaration changed')
        result=re.sub(sticky,'assign sticky = '+jam+';',result,count=1,flags=re.S)
    return result


def spec():
    ports={n:dict(direction='input',width=w,signed=False) for n,w in INPUTS.items()}
    ports.update({n:dict(direction='output',width=w,signed=False) for n,w in OUTPUTS.items()})
    return dict(schema='s2g.spec.v1',design_family='opencores_fpu_complete_pre_norm',top='pre_norm',ports=ports,
        behavior='Complete original pre_norm parent: all outputs and every named register transition preserved',
        arithmetic='original fixed-width floating-point preprocessing bit semantics; no new IEEE compliance claim',
        clocks=['clk'],resets=[],latency_cycles='original output-specific transition relation; not a uniform latency',
        throughput='original parent cycle relation preserved, including output-specific multi-cycle dependencies',
        protocol='all binary inputs and paired retained states; outputs compared after first clock edge; no reset',
        legal_inputs='all binary input/state words; no reachability assumptions',parameters={},open_questions=[],
        requirements=[dict(id='STATE',text='Preserve every original register, positive clock edge and next-state function'),
                      dict(id='OUTPUT',text='Preserve every original primary output')],
        verification=dict(tb_top='tb',minimum_checks=2048,pass_marker='S2G_PASS',
            reference_origin='unchanged complete archived pre_norm.v',
            test_origin='parent differential cycle simulation plus independent local shift-jam oracle and exhaustive next-state/output proof'),
        scope='complete pre_norm module after first clock edge; no retiming; constant register elimination requires exhaustive transition proof; not complete FPU; external SDC assumed')


def testbench():
    ports=[*INPUTS,*OUTPUTS];lines=['`timescale 1ns/100ps','module tb;']
    for n,w in INPUTS.items():lines.append(f'reg [{w-1}:0] {n};')
    for n,w in OUTPUTS.items():lines.append(f'wire [{w-1}:0] dut_{n},gold_{n};')
    for top,prefix in [('pre_norm','dut'),('golden_pre_norm','gold')]:
        args=[f'.{n}({n})' for n in INPUTS]+[f'.{n}({prefix}_{n})' for n in OUTPUTS]
        lines.append(f'{top} {prefix}('+','.join(args)+');')
    lines+=['integer i,checks,failures,shift_count;','reg [63:0] value,expected,mask;','initial begin','clk=0;rmode=0;add=0;opa=0;opb=0;opa_nan=0;opb_nan=0;checks=0;failures=0;',
        'for(i=0;i<2052;i=i+1) begin',
        " opa=(i*32'h9e3779b9)^(i<<13);opb=(i*32'h85ebca6b)^(i<<7);",
        ' if(i<1024) begin opa[30:23]=(i/4)%256;opb[30:23]=i%256;end',
        ' rmode=i%4;add=(i/4)%2;opa_nan=(i/8)%2;opb_nan=(i/16)%2;',
        ' #5;clk=1;#2;',
        ' if(i>=4) begin checks=checks+1;']
    lhs=','.join('dut_'+n for n in OUTPUTS);rhs=','.join('gold_'+n for n in OUTPUTS)
    lines+=[f' if({{{lhs}}} !== {{{rhs}}}) failures=failures+1;',
        ' value=dut.adj_op_tmp;shift_count=dut.exp_diff_sft;mask=(64\'d1<<shift_count)-1;',
        ' expected=(value/(64\'d1<<shift_count)) | ((value & mask)!=0);',
        ' if(dut.adj_op_out !== expected[26:0]) failures=failures+1;',
        ' end','#3;clk=0;','end',
        '$display("S2G_PASS checks=%0d failures=%0d",checks,failures);',
        'if(failures!=0) $fatal(1,"S2G_FAIL");','$finish;end','endmodule','']
    return '\n'.join(lines)


def sdc(period):
    return '\n'.join(['set_units -time ns -capacitance fF',f'create_clock -name core_clk -period {period:.6f} [get_ports clk]',
        'set data_inputs [get_ports {rmode* add opa* opb*}]',
        'set_input_delay -clock core_clk -max 0.1 $data_inputs',
        'set_input_delay -clock core_clk -min 0.02 $data_inputs',
        'set_output_delay -clock core_clk -max 0.1 [all_outputs]',
        'set_output_delay -clock core_clk -min 0.02 [all_outputs]',
        'set_driving_cell -lib_cell BUF_X1 -pin Z $data_inputs',
        'set_load 2.0 [all_outputs]',''])
