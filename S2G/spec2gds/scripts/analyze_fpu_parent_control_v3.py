#!/usr/bin/env python3
"""Version 3 parent analysis: reuse v2 audits and avoid reserved receipt-key collision."""
import argparse
from pathlib import Path
import sys

BASE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(BASE))
from s2g import physical_rewrite_v1 as knowledge,registered_parent_v1 as adapter,synthesis,verify
from s2g.common import (checked_job,digest,files_manifest,identity,read,require,stamp,tcl,
                        tree_files,verify_manifest,write,ys)
from transfer_physical_rewrites_v1 import checked,new_root,sealed


def register_context(path,expanded,coarse,proof,top):
    """Anchor a physical endpoint FF through the proved retained state identity.

    This attributes the endpoint state and its original next-state cone, never
    every physical cell on the path. Unknown flatten naming remains unresolved.
    """
    endpoint=path.get('endpoint','');inst,slash,pin=endpoint.rpartition('/')
    unknown=dict(status='UNRESOLVED',causal_interpretation=False)
    if not slash or pin!='D':return unknown
    m=expanded['modules'][top];keys=proof['state_identity']
    _,qs,_=adapter.state_bits(m,keys,allow_constants=True)
    by_q={q:key for q,key in zip(qs,keys) if type(q) is int}
    prefix='$flatten\\'+inst+'.'
    ff=[c for n,c in m['cells'].items() if n.startswith(prefix) and c['type'] in ('$dff','$_DFF_P_')]
    matches=[by_q[q] for c in ff for q in c['connections']['Q'] if q in by_q]
    if len(matches)!=1:return unknown
    name,index=matches[0];cm=coarse['modules'][top];net=cm['netnames'].get(name)
    if not net or index>=len(net['bits']):return unknown
    q=net['bits'][index];regs=[c for c in cm['cells'].values() if q in c['connections'].get('Q',[])]
    if len(regs)!=1:return unknown
    c=regs[0];pos=c['connections']['Q'].index(q);d=c['connections']['D'][pos]
    signals=[n for n,v in cm['netnames'].items() if not v.get('hide_name') and not n.startswith('$')
             and d in v['bits'] and v.get('attributes',{}).get('src')]
    return dict(status='PROOF_BOUND_REGISTER_ENDPOINT',register=name,bit=index,
        source_refs=c.get('attributes',{}).get('src','').split('|'),next_state_signals=signals,
        scope='original endpoint register assignment and next-state signal context; internal path-cell attribution remains partial',
        causal_interpretation=False)


def trace(run,output):
    out=new_root(output);out.mkdir(parents=True)
    root,rec,spec,ctx,results,inputs=knowledge.checked_run(run);run=Path(run)
    proof=run/'postroute_transition_proof/proof.json'
    expanded=run/'postroute_transition_proof/gate_lower.json'
    evidence=read(run/'evidence.json')['files']
    for p in (proof,expanded):
        require(str(p) in evidence,'postroute proof input not bound');inputs[str(p)]=evidence[str(p)]
    verify_manifest(inputs);require(read(proof)['status']=='PASS','no postroute transition proof')
    static=adapter.constant_outputs(read(expanded)['modules'][spec['top']])
    script=out/'trace.tcl';paths=out/'paths.json'
    script.write_text('\n'.join([
        f'read_liberty {tcl(Path(ctx["platform_dir"])/ctx["liberty"])}',
        f'read_db {tcl(run/"stages/finish/design.odb")}',
        f'read_sdc {tcl(results/"6_final.sdc")}',f'read_spef {tcl(results/"6_final.spef")}',
        'puts S2G_CHECK_SETUP_BEGIN','check_setup -verbose -unconstrained_endpoints -no_clock -loops -generated_clocks',
        'puts S2G_CHECK_SETUP_END','puts "S2G_ENDPOINTS [llength [sta::endpoints]]"',
        f'report_checks -path_delay max -group_count 8 -endpoint_count 1 -fields {{input_pin slew cap fanout}} -format json > {tcl(paths)}',
        'puts "S2G_SETUP_WS [sta::worst_slack_cmd max]"','puts "S2G_HOLD_WS [sta::worst_slack_cmd min]"',
        'puts "S2G_SETUP_TNS [sta::total_negative_slack_cmd max]"',
        f'write_verilog -remove_cells {{FILLCELL* TAPCELL*}} {tcl(out/"final.v")}',
        'puts S2G_STA_COMPLETE','']))
    job=checked_job([ctx['tools']['openroad'],'-exit','-no_splash',script],out,out/'sta.log',120,'S2G_STA_COMPLETE')
    parsed=adapter.parse_static_aware_sta((out/'sta.log').read_text(),paths.read_text(),job,static)
    require(parsed['status']=='VALID' and parsed['paths'],'routed dynamic endpoint coverage invalid')
    verify.yosys_script(ctx,out,'final_netlist',f'read_liberty -lib {ys(Path(ctx["platform_dir"])/ctx["liberty"])}\n'
        f'read_verilog {ys(out/"final.v")}\nhierarchy -check -top {spec["top"]}\nwrite_json {ys(out/"final.json")}\n')
    rtl=run.parent/'rtl.v';text=rtl.read_text()
    regions=[dict(id='complete_parent',file='rtl.v',first_line=1,last_line=len(text.splitlines()))]
    traced=knowledge.trace_paths(parsed['paths'],read(run/'mapped.json'),read(out/'final.json'),
        read(run/'coarse.json'),read(run/'candidate.json'),spec['top'],regions)
    for path in traced['paths']:
        path['register_endpoint_context']=register_context(path,read(expanded),read(run/'coarse.json'),
                                                           read(proof),spec['top'])
    risk=read(run/'risk.json');delta=parsed['setup_ws']*1e9-risk['setup_ws']
    require(abs(delta)<1e-5,'routed timing replay differs by over .01ps reporting tolerance')
    verify_manifest(inputs)
    return sealed(out/'trace.json',dict(schema='s2g.fpu-parent-jam.v2.trace',source_run=str(run),
        candidate_rtl_sha256=rec['rtl_hash'],created_at=stamp(),setup_ws_ns=parsed['setup_ws']*1e9,
        replay_delta_ns=delta,reporting_tolerance_ps=0.01,dynamic_endpoint_coverage=parsed.get('static_endpoint_coverage'),
        raw_check_setup=parsed['check_setup'],paths=traced,
        scope='read-only extracted parent STA replay; source mapping can be partial; no causal diagnosis',
        original_inputs=inputs,output_evidence=files_manifest(tree_files(out)),
        implementation=files_manifest([Path(__file__),BASE/'s2g/registered_parent_v1.py',BASE/'s2g/physical_rewrite_v1.py'])))


def analyze(root):
    root=Path(root).resolve();plan=checked(root/'plan.json');report=checked(root/'report.json')
    require(report['plan_sha256']==plan['report_sha256'],'wrong parent report')
    traces={}
    for row in report['rows']:
        require(row['status']=='COMPLETE' and row['extracted'] and row['postroute_transition_proof']=='PASS',
                'candidate cannot support complete routed experience')
        target=root/'audits-v2'/row['name']
        traces[row['name']]=checked(target/'trace.json') if target.exists() else trace(row['run'],target)
        print('AUDITED',row['name'],'coverage and extracted timing replay PASS',flush=True)
    baseline=next(r for r in report['rows'] if r['name']=='base');cards=[]
    for row in report['rows']:
        if row['name']=='base':continue
        action=dict(fusion='shift_and_sticky' if row['name'].startswith('jam_') else 'shift_only',
                    stage_order='lsb_first' if row['name']=='jam_lsb' else 'msb_first')
        cards.append(dict(paired_baseline='base',candidate=row['name'],action=action,
            generation_context=dict(parent='complete OpenCores pre_norm',clock_ns=plan['period_ns'],
                core_side_um=plan['core_side_um'],external_io='assumed .1/.02ns, 2fF output load',
                preserved_context=['exponent/control generation','sticky formation','operand sort/compare','register boundary'],
                candidate_metrics_available_before_route=dict(area_um2=row['synth_area_um2'],slack_ns=row['synth_slack_ns'])),
            measurements=dict(synth_delta_area_um2=row['synth_area_um2']-baseline['synth_area_um2'],
                synth_delta_slack_ps=(row['synth_slack_ns']-baseline['synth_slack_ns'])*1000,
                routed_delta_area_pct=row['delta_area_pct'],routed_delta_slack_ps=row['delta_slack_ps'],
                repair_net_edits=row['repair_net_edits']),
            verified_legal=row['objective_legal'],trace_sha256=traces[row['name']]['report_sha256'],
            scope='one measured complete-parent pairing; manually authored mechanism; no transferable causal rule learned'))
    result=sealed(root/'experience.json',dict(schema='s2g.fpu-parent-jam.v1.experience',
        plan_sha256=plan['report_sha256'],measurement_report_sha256=report['report_sha256'],cards=cards,
        measured_winner=report['winner'],model_calls=0,analysis_implementation=files_manifest([Path(__file__)]),
        interpretation='parent-context mechanism control; physical information has not yet guided a new search proposal',
        evidence=files_manifest([root/'plan.json',root/'report.json',root/'summary.csv']+
            [root/'audits-v2'/name/'trace.json' for name in traces])))
    lines=['# Complete-parent shift-jam mechanism control v1','',
        'Completed offline; no model calls. This is a mechanism/integration control, not a predictor or LLM experiment.','',
        f"Frozen plan: `{plan['report_sha256']}`. Clock {plan['period_ns']} ns; square core {plan['core_side_um']} um; one corner and seed17.",
        '', '| Variant | Synth area um2 | Synth slack ns | Routed area um2 | Routed slack ns | Timing change ps | Area change % | Circuit | Objective legal |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |']
    for r in report['rows']:
        lines.append(f"| {r['name']} | {r['synth_area_um2']:.3f} | {r['synth_slack_ns']:.6f} | {r['final_area_um2']:.3f} | {r['final_slack_ns']:.6f} | {r['delta_slack_ps']:+.3f} | {r['delta_area_pct']:+.2f} | {r['acceptance']} | {r['objective_legal']} |")
    lines+=['',f"Measured winner under the +25% final-area cap: **{report['winner']}**.",'',
        '## Verification and timing scope','',
        'All original source RTL register identities are checked. Mapped and postroute proofs allow only named constant-state elimination, with exhaustive next-state/output equality after the first positive clock edge. ',
        'There are no reset/reachability assumptions, added pipeline stages or general retiming support. ',
        'Parent differential simulation checks 2,048 cycles and includes an independent integer shift-jam oracle. The wrong-shift mutant fails both simulation and transition proof.','',
        'OpenSTA raw warnings for three literal-constant outputs are retained and classified using the proved expanded mapped/postroute netlists. ',
        'No false paths are added. Other unconstrained endpoints, missing clocks and tool errors still fail timing qualification. ',
        'Each routed implementation has an independent read-only ODB/SDC/extracted-SPEF replay and dynamic timing coverage audit. ','',
        '## Interpretation','',
        'Complete pre_norm parent context is retained; complete-FPU/system context is not. External IO timing/drive/load remain engineering assumptions. ',
        'This run uses a parent-specific mapping sequence that removes proved constant-fed flops. Differences from the older isolated-cone study confound context and mapping; they cannot be attributed solely to context. ',
        'All within-batch candidates share the same mapper and physical contract. The fusion mechanism is authored, not discovered from feedback. ',
        'The v1 audit was too strict for six-significant-digit ORFS JSON metrics (0.001 ps). Its files and script are preserved; v2 uses a declared 0.01 ps reporting tolerance and records raw replay differences. ',
        'These four measurements do not establish cross-design transfer, seed robustness, learned prediction, or physical-feedback-guided generation benefits.','',
        '## Records','',
        '- [Intent](intent.json), [qualification](qualification.json), [frozen plan](plan.json), [measurements](summary.csv).',
        '- [Experience cards](experience.json) bind synthesis-visible context separately from routed outcomes.',
        '- The `audits-v2/` tree retains raw top critical paths and partial source associations; these are not proof of physical root causes.',
        '- Incomplete preparation roots `fpu_parent_jam_v1` through `fpu_parent_jam_v1-r07` and `fpu_parent_jam_v1-probe01` are preserved. No physical runs occurred there. ',
        '  They record TB keyword repair, ROM/FF representation support, constant-state handling, JSON port alias repair, map cleanup and strict static-output timing coverage.','',
        'Protocol: [complete-parent control](../../../docs/Complete_Parent_Physical_Rewrite_Control_v1_EN.md).','']
    (root/'README.md').write_text('\n'.join(lines));return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',required=True);a=p.parse_args()
    result=analyze(a.root);print('DONE',result['report_sha256'],flush=True)
