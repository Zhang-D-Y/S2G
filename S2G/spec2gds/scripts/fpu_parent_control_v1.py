#!/usr/bin/env python3
"""Known shift-jam mechanism qualification and complete-parent backend control.

No model calls, no legacy controller edits, no implicit reset/range assumptions.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import math
from pathlib import Path
import shutil
import sys

BASE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(BASE))
from s2g import contracts,workspace
from s2g import fpu_parent_jam_v1 as task,registered_parent_v1 as adapter
from s2g.common import GateError,digest,files_manifest,identity,read,require,stamp,tree_files,write
from transfer_physical_rewrites_v1 import checked,new_root,sealed


def measure(root,folder,ctx,spec):
    run=folder/'run-000';run.mkdir()
    result=dict(status='FAIL')
    try:
        f=adapter.functional(root,run,folder/'rtl.v',spec,ctx)
        m=adapter.synth(root,run,folder/'rtl.v',spec,ctx)
        ev=adapter.collect(root,run,spec,ctx,digest(folder/'rtl.v'))
        require(ev['timing']['status']=='VALID' and ev['metrics']['mapped_area']['status']=='VALID','invalid parent synthesis evidence')
        result.update(status='PASS',register_bits=f['rtl_proof']['register_bits'],
            functional=f['status'],mapped_proof=m['mapped_proof'],
            synth_area_um2=ev['metrics']['mapped_area']['value'],synth_slack_ns=ev['metrics']['setup_ws']['value'],
            logic_depth=ev['metrics']['logic_depth']['value'],fingerprint=ev['structure']['fingerprint'])
    except (GateError,OSError,KeyError,ValueError) as error:result['error']=str(error)
    write(run/'observation.json',result)
    result['evidence']=files_manifest(tree_files(run));return result


def prepare(output,source,context):
    root=new_root(output);root.mkdir(parents=True)
    # Intent precedes all target measurements; this is a mechanism control,
    # not an independent predictive-feedback experiment.
    sealed(root/'intent.json',dict(created_at=stamp(),candidates=list(task.NAMES),model_calls=0,
        max_physical_runs=4,workers=2,seed=17,area_cap_ratio=1.25,
        primary='shift/sticky fusion in complete pre_norm; retain golden when no legal timing gain',
        secondary='old MSB-only action evaluated after restoration of parent context',
        mechanism_reference='https://github.com/ucb-bar/berkeley-softfloat-3/blob/master/source/s_shiftRightJam32.c',
        claim='independently authored staged RTL for known shift-jam semantics; not a reproduction of ROVER or a guaranteed positive PPA result',
        proof='all current states and inputs, retained-state identity, unchanged positive-edge boundary; exhaustive next-state/output equality after first edge; constant-state deletion proved',
        physical_scope='complete pre_norm parent only; top-level IO timing/load are assumptions; no production system SDC',
        clock_rule='golden-only ceil_0.1ns(max(D/0.8,D+0.5ns)); D=50ns-golden synthesis slack',
        floorplan_rule='golden-only sqrt(area/.25), rounded up to1.4um, minimum40um',
        scope='offline mechanism/integration control; no trained predictor or LLM efficacy'))
    archived=root/'source/pre_norm.v';archived.parent.mkdir();shutil.copyfile(source,archived)
    ctx=read(context);ctx.pop('typed_rules',None);ctx.pop('typed_guard',None)
    ctx.update(sequential_adapter=adapter.VERSION,threads=1,timeout_s=600,candidate_budget=4,tool_run_budget=4,route_seed=17)
    write(root/'context.json',ctx)
    frozen=root/'frozen';frozen.mkdir()
    text=archived.read_text()
    for name in task.NAMES:
        folder=root/'candidates'/name;folder.mkdir(parents=True);(folder/'rtl.v').write_text(task.render(text,name))
    shutil.copyfile(root/'candidates/base/rtl.v',frozen/'reference.v')
    (frozen/'tb.v').write_text(task.testbench());spec=task.spec();write(frozen/'spec.json',spec);contracts.validate_spec(spec)
    cal=root/'calibration';(cal/'frozen').mkdir(parents=True)
    for p in frozen.iterdir():shutil.copyfile(p,cal/'frozen'/p.name)
    (cal/'frozen/constraints.sdc').write_text(task.sdc(50))
    c=cal/'candidate';c.mkdir();shutil.copyfile(frozen/'reference.v',c/'rtl.v')
    measured=measure(cal,c,ctx,spec);print('CALIBRATION',measured.get('status'),measured.get('error',''),flush=True)
    require(measured['status']=='PASS','parent golden calibration failed')
    delay=50-measured['synth_slack_ns'];period=math.ceil(max(delay/.8,delay+.5)*10)/10
    require(0<period<50,'invalid parent clock calibration')
    (frozen/'constraints.sdc').write_text(task.sdc(period))
    rows={}
    for name in task.NAMES:
        rows[name]=measure(root,root/'candidates'/name,ctx,spec)
        print('QUALIFIED',name,{k:rows[name].get(k) for k in ('status','register_bits','synth_area_um2','synth_slack_ns','error')},flush=True)
    require(all(r['status']=='PASS' for r in rows.values()),'parent qualification failed')
    negative=root/'negative-control';negative.mkdir()
    wrong=negative/'wrong.v';wrong.write_text(text.replace('adj_op_tmp >> exp_diff_sft','adj_op_tmp << exp_diff_sft',1))
    sim=False;symbolic=False
    try:adapter.functional(root,negative,wrong,spec,ctx)
    except GateError:
        log=negative/'parent_sim.log';sim=log.exists() and 'failures=0' not in log.read_text()
    try:adapter.proof(ctx,negative,'negative_transition',frozen/'reference.v',wrong,'pre_norm')
    except GateError:
        log=negative/'negative_transition/all_transition_and_outputs.log'
        symbolic=log.exists() and 'proof did fail' in log.read_text().lower()
    require(sim and symbolic,'parent negative control not caught by simulation and transition proof')
    q=sealed(root/'qualification.json',dict(rows=rows,period_ns=period,calibration=measured,
        negative_control=dict(simulation_rejected=sim,transition_proof_rejected=symbolic),
        inputs=files_manifest(tree_files(frozen)+tree_files(root/'source')),
        evidence=files_manifest([p for n in task.NAMES for p in tree_files(root/'candidates'/n/'run-000')]+tree_files(negative))))
    area=rows['base']['synth_area_um2'];side=round(max(40,math.ceil(math.sqrt(area/.25)/1.4)*1.4),6)
    ctx.update(core_area=[10,10,round(10+side,6),round(10+side,6)],die_area=[0,0,round(20+side,6),round(20+side,6)])
    route=root/'physical';route.mkdir();write(route/'context.json',ctx)
    specpath=route/'spec.json';write(specpath,spec)
    contracts.review(specpath,'programmatic complete-parent unchanged-state development review',identity(spec),demo=True)
    ws=route/'workspace';workspace.init(ws,specpath,frozen/'reference.v',frozen/'tb.v',frozen/'constraints.sdc',route/'context.json')
    candidates={}
    for name in task.NAMES:
        candidates[name]=workspace.add(ws,root/'candidates'/name/'rtl.v',None,dict(op='parent_shift_jam_control',name=name))['id']
    plan=sealed(root/'plan.json',dict(schema='s2g.fpu-parent-jam.v1.plan',created_at=stamp(),
        candidates=candidates,workspace=str(ws),workers=2,max_physical_runs=4,model_calls=0,period_ns=period,
        core_side_um=side,area_cap_ratio=1.25,qualification_sha256=q['report_sha256'],
        inputs=files_manifest([root/'intent.json',root/'qualification.json',ws/'freeze.json']),
        sources=files_manifest(tree_files(BASE/'s2g')+[Path(__file__),BASE/'scripts/transfer_physical_rewrites_v1.py'])))
    print('FROZEN',plan['report_sha256'],flush=True);return plan


def run(root):
    root=Path(root).resolve();plan=checked(root/'plan.json');ws=Path(plan['workspace'])
    require(not any((ws/'candidates').glob('*/run-*')),'parent batch already started; no automatic retries')
    write(root/'started.json',dict(plan_sha256=plan['report_sha256'],created_at=stamp()))
    with ThreadPoolExecutor(max_workers=plan['workers']) as pool:
        jobs={pool.submit(adapter.evaluate,ws,cid):name for name,cid in plan['candidates'].items()}
        for future in as_completed(jobs):
            name=jobs[future]
            try:result=future.result()
            except Exception as error:result=dict(status='FAILED',error=str(error))
            print('ROUTED',name,result['status'],result.get('error'),flush=True)
    return report(root)


def report(root):
    root=Path(root).resolve();plan=checked(root/'plan.json');q=checked(root/'qualification.json');rows=[];paths=[]
    from s2g.common import verify_manifest
    for name,cid in plan['candidates'].items():
        p=Path(plan['workspace'])/'candidates'/cid/'run-000';ledger=read(p/'ledger.json')
        require(ledger['status'] in ('COMPLETE','FAILED'),'parent run not terminal')
        verify_manifest(read(p/'evidence.json')['files'])
        risk=read(p/'risk.json') if (p/'risk.json').exists() else {}
        extracted=risk.get('parasitics',{}).get('provenance')=='detailed_route_extraction'
        accepted=read(p/'acceptance.json')['status']
        rows.append(dict(name=name,status=ledger['status'],acceptance=accepted,extracted=extracted,
            synth_area_um2=q['rows'][name]['synth_area_um2'],synth_slack_ns=q['rows'][name]['synth_slack_ns'],
            final_area_um2=risk.get('area_um2') if extracted else None,
            final_slack_ns=risk.get('setup_ws') if extracted else None,
            repair_net_edits=risk.get('repair',{}).get('net_edits'),error=ledger.get('error'),run=str(p),
            postroute_transition_proof=ledger.get('postroute_equivalence',{}).get('status')))
        paths += [p/n for n in ('ledger.json','evidence.json','acceptance.json')]
    base=next(r for r in rows if r['name']=='base')
    require(base['final_area_um2'] is not None,'parent baseline final area unavailable')
    for r in rows:
        measured=r['final_area_um2'] is not None and r['final_slack_ns'] is not None
        r['delta_area_pct']=(r['final_area_um2']/base['final_area_um2']-1)*100 if measured else None
        r['delta_slack_ps']=(r['final_slack_ns']-base['final_slack_ns'])*1000 if measured else None
        r['objective_legal']=r['acceptance']=='ACCEPTED' and measured and r['final_area_um2']<=1.25*base['final_area_um2']
    with (root/'summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    feasible=[r for r in rows if r['objective_legal']]
    winner=max(feasible,key=lambda r:r['final_slack_ns'])['name'] if feasible else None
    result=sealed(root/'report.json',dict(schema='s2g.fpu-parent-jam.v1.report',plan_sha256=plan['report_sha256'],
        rows=rows,winner=winner,evidence=files_manifest(paths),
        scope='complete pre_norm parent, fixed state boundary, one corner/clock/layout contract, no predictor or LLM benefit claim'))
    for r in rows:print(r['name'],r['acceptance'],r['delta_slack_ps'],r['delta_area_pct'],flush=True)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['prepare','run','report']);p.add_argument('--root',required=True)
    p.add_argument('--source',default=str(BASE.parent/'data/experiments/fpu_alignment_transfer_v1/qualification/source/pre_norm.v'))
    p.add_argument('--context',default=str(BASE/'configs/local-nangate45.json'));a=p.parse_args()
    result=prepare(a.root,a.source,a.context) if a.command=='prepare' else globals()[a.command](a.root)
    print('DONE',result['report_sha256'],flush=True)
