#!/usr/bin/env python3
"""Audit and join fixed recipe controls, including the retained DeepSyn failures."""
import argparse
import csv
import json
from pathlib import Path
import representation_audit as audit
from s2g.common import digest, files_manifest, identity, read, require, stamp, verify_manifest, write


def load(root):
    root=Path(root).resolve();p=read(root/'protocol.json');r=read(root/'results.json')
    require(identity({k:v for k,v in p.items() if k!='protocol_sha256'})==p['protocol_sha256'],'protocol changed')
    verify_manifest(p['code']);verify_manifest(p['outputs'])
    require(r['protocol_sha256']==p['protocol_sha256'],'results belong to another protocol')
    for row in r['runs']:
        if row['status']=='COMPLETE':
            require(row['functional']==row['mapped_proof']=='PASS','unproved measurement')
            verify_manifest(row['evidence'])
    return p,r


def report(initial_root,corrected_root,out):
    out=Path(out).resolve();require(out.is_relative_to(audit.BASE.parent/'data') and not out.exists(),'output must be new under S2G/data')
    p,initial=load(initial_root);q,corrected=load(corrected_root)
    final=[r for r in initial['runs'] if 'deepsyn' not in r['recipe']]+corrected['runs']
    keys=[(r['design'],r['source'],r['recipe']) for r in final]
    require(len(keys)==len(set(keys))==36 and all(r['status']=='COMPLETE' for r in final),'incomplete controlled matrix')
    groups={}
    for design in ('riscv32','kleine32'):
        rows=[r for r in final if r['design']==design]
        default=next(r for r in rows if r['source']=='golden' and r['recipe']=='default')
        golden=min((r for r in rows if r['source']=='golden' and r['synthesis_feasible']),key=lambda r:r['area_um2'])
        representation=min((r for r in rows if r['source']!='golden' and r['synthesis_feasible']),key=lambda r:r['area_um2'])
        paired=[]
        for recipe in audit.RECIPES:
            gold=next(r for r in rows if r['source']=='golden' and r['recipe']==recipe)
            candidates=[r for r in rows if r['source']!='golden' and r['recipe']==recipe and r['synthesis_feasible']]
            best=min(candidates,key=lambda r:r['area_um2']) if candidates else None
            paired.append({'recipe':recipe,'golden_area':gold['area_um2'],'golden_slack_ns':gold['setup_ws_ns'],
                'best_feasible_representation_area':best['area_um2'] if best else None,
                'gain':1-best['area_um2']/gold['area_um2'] if best and gold['synthesis_feasible'] else None})
        small=lambda r:{k:r[k] for k in ('source','recipe','area_um2','setup_ws_ns','fingerprint')}
        groups[design]={'default_golden':small(default),'best_feasible_golden':small(golden),
            'best_feasible_representation':small(representation),
            'strong_synthesis_gain_on_golden':1-golden['area_um2']/default['area_um2'],
            'representation_gain_vs_best_golden':1-representation['area_um2']/golden['area_um2'],
            'paired_same_recipe':paired}
    failed=[r for r in initial['runs'] if r['status']!='COMPLETE']
    result={'schema':'s2g.representation-audit-report.v1','created_at':stamp(),'model_calls':0,'routing':'NOT_RUN',
        'statistics':read(Path(initial_root)/'statistics.json'),'groups':groups,'measured_runs':len(final),
        'unique_design_rtl_recipe':len({(r['design'],digest(r['rtl']),r['recipe']) for r in final}),
        'initial_failed_attempts':failed,'final_matrix':final,
        'limitations':['Synthesis areas in um^2, constrained cell-delay STA without parasitics; no fresh route or GDS.',
            'Representation controls were selected using the measured library; this is not a budget-matched search comparison.',
            'A bounded recipe/seed portfolio does not prove that synthesis can never recover a representation.',
            'Initial DeepSyn used I=1000, so per-restart T=30 did not bound the full run. Its outer-cap failures remain in the record.',
            'The historical 24.9%/28.6% routed gains have not been reconfirmed against newly synthesized golden baselines.'],
        'sources':files_manifest([Path(initial_root)/'protocol.json',Path(initial_root)/'results.json',
                                  Path(corrected_root)/'protocol.json',Path(corrected_root)/'results.json',Path(__file__)])}
    result['report_sha256']=identity(result);out.mkdir(parents=True);write(out/'report.json',result)
    fields=('design','source','recipe','status','functional','mapped_proof','area_um2','setup_ws_ns','synthesis_feasible','measurement_wall_s')
    with (out/'measurements.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(final)
    lines=['# Representation Audit: ALU Statistics and Stronger Synthesis','',
        'Offline controls on 2026-10-17. No model call, fresh routing or new GDS. Existing ALU registrations and results are unchanged.','',
        '## Verified statistics','',
        '| Accepted non-golden configurations | riscv32 | kleine32 |','| --- | ---: | ---: |']
    ds=result['statistics']['designs']
    lines += [f"| Count | {ds['riscv32']['accepted_configurations']} | {ds['kleine32']['accepted_configurations']} |"]
    for label,key in [('Fusion group-mean variance','fusion'),('Style group-mean variance','style')]:
        lines.append(f"| {label} | {ds['riscv32']['group_mean_variance_fraction'][key]:.2%} | {ds['kleine32']['group_mean_variance_fraction'][key]:.2%} |")
    lines += [f"| Spearman synthesis vs routed area | {ds['riscv32']['spearman_synth_vs_route_area']:.4f} | {ds['kleine32']['spearman_synth_vs_route_area']:.4f} |",'',
        'These marginal eta-squared values are descriptive, omit interaction allocation and condition on acceptance. Style is a limited proxy for synthesis optimization. They are not causal fractions.','',
        '## Stronger synthesis controls','',
        'The six recipes are the unchanged default, aggressive pre-coarse sharing, ABC resyn2 repeated 4 or 16 times, and one bounded DeepSyn restart with or without aggressive sharing. All source roles receive every recipe. Default measurements reproduce the historical area, slack and mapped fingerprint. The default `synth` already contains SAT-based resource sharing.','',
        '| Synthesis-feasible area, um^2 | riscv32 | kleine32 |','| --- | ---: | ---: |']
    for label,key in [('Default golden','default_golden'),('Best golden among six recipes','best_feasible_golden'),('Best selected representation among six recipes','best_feasible_representation')]:
        lines.append(f"| {label} | {groups['riscv32'][key]['area_um2']:.3f} | {groups['kleine32'][key]['area_um2']:.3f} |")
    for label,key in [('Golden gain from stronger synthesis','strong_synthesis_gain_on_golden'),('Representation gain vs best golden','representation_gain_vs_best_golden')]:
        lines.append(f"| {label} | {groups['riscv32'][key]:.2%} | {groups['kleine32'][key]:.2%} |")
    lines += ['', 'Feasibility requires valid synthesis evidence and setup slack >= 0 ns. The best feasible representation is selected across the synthesis-best and routed-best source roles and all six recipes. Each role was selected in hindsight from the existing library; this is an optimization control, not an LLM or search-budget result. Same-recipe comparisons and every measured slack appear in report.json and measurements.csv.','',
        f"The final matrix has {len(final)} completed measurements, corresponding to {result['unique_design_rtl_recipe']} unique design/RTL/recipe tuples. riscv32's synthesis-best and routed-best roles use identical RTL. All final rows passed the original TB, RTL SAT and mapped SAT. Negative-slack results remain visible and cannot win the feasible selector.",'',
        f"The initial DeepSyn invocation used 1000 restarts and produced {len(failed)} outer-cap failures. Source inspection showed that `-T` is per restart. The corrected immutable protocol uses `-I 1 -T 30`; all twelve corrected DeepSyn jobs completed. Failure records remain in the original root. The preparation-only first root was not measured.",'',
        'These controls bound the claim: the tested synthesis portfolio improves the golden but does not erase the selected representations\' synthesis-area advantage. They do not prove a universal inability of synthesis to discover sharing. Repeated local rewriting can trade area for timing, and DeepSyn can invalidate synthesis timing for some representation candidates.','',
        '## What remains untested','',
        'The historical routed gains of 24.9% and 28.6% are against the old default golden flow. No new routed comparison was run for these stronger-synthesis netlists; those routed gains must not be quoted as gains over the stronger baselines. A matched physical follow-up would freeze the selected golden and representation netlists and route both under the same unchanged physical contract.','',
        'Threshold work in this revision is a plan only. See [Threshold IR and Verification Plan](../../../docs/Threshold_IR_and_Verification_Plan_v0.1_EN.md) for integer semantics, fourteen requested implementations, independent oracle obligations and model-stage gates.','',
        '## Reproduction and provenance','',
        'From S2G/spec2gds, create new roots with `scripts/representation_audit.py prepare/evaluate` and `scripts/deepsyn_control.py prepare/evaluate`, then join them with `scripts/report_representation_audit.py`. The first script preserves the initial DeepSyn formulation as a recorded failed control; the corrected helper defines the intended bounded DeepSyn experiment. Completed results are reused by their local result receipts; interrupted jobs must be audited before retrying.','',
        f"Initial protocol: `{p['protocol_sha256']}`. Corrected DeepSyn protocol: `{q['protocol_sha256']}`. Report identity: `{result['report_sha256']}`."]
    (out/'README.md').write_text('\n'.join(lines)+'\n')
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--initial-root',required=True)
    p.add_argument('--corrected-root',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    r=report(a.initial_root,a.corrected_root,a.output)
    print(json.dumps({'groups':r['groups'],'measured_runs':r['measured_runs'],'unique':r['unique_design_rtl_recipe'],
                      'retained_failures':len(r['initial_failed_attempts']),'report_sha256':r['report_sha256']},indent=2))


if __name__=='__main__':main()
