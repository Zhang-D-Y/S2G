#!/usr/bin/env python3
"""Golden-only clock calibration and portable comparison, without a threshold compiler."""
import argparse
import json
from pathlib import Path
import shutil
import sys
BASE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(BASE))
from s2g import evidence_portable_v1 as portable,synthesis,threshold_clock_v1 as clock,verify
from s2g.common import digest,files_manifest,identity,read,require,stamp,tree_files,verify_manifest,write,job

AUDITS=BASE.parent/'data/experiments/threshold_plan_revision_v0.2'


def compare(root):
    receipts=[]
    for name in ('checks','checks-rerun-01'):
        folder=AUDITS/name;raw=read(folder/'audit.json')
        require(identity({k:v for k,v in raw.items() if k!='audit_sha256'})==raw['audit_sha256'],'raw audit changed')
        r=portable.receipt(folder,raw['evidence']);write(root/(name+'-portable.json'),r);receipts.append(r)
    a,b=receipts
    same=a['portable_payload_sha256']==b['portable_payload_sha256']
    differing=[k for k in a['artifacts'] if a['artifacts'][k]['portable_sha256']!=b['artifacts'].get(k,{}).get('portable_sha256')]
    out={'schema':'s2g.threshold-audit-portability.v1','status':'PASS' if same else 'FAIL',
         'artifact_count':[len(r['artifacts']) for r in receipts],
         'raw_differences':sum(a['artifacts'][k]['raw_sha256']!=b['artifacts'].get(k,{}).get('raw_sha256') for k in a['artifacts']),
         'portable_differences':differing,'portable_payload_sha256':a['portable_payload_sha256'] if same else None,
         'raw_audits_unchanged':True,'normalization_version':portable.VERSION,
         'scope':'Evidence-payload equivalence after path and VVP symbol normalization, not historical toolchain certification.'}
    write(root/'portable-comparison.json',out);require(same,'portable evidence comparison failed');return out


def prepare(root):
    root=Path(root).resolve();require(root.is_relative_to(BASE.parent) and not root.exists(),'new root under S2G required')
    root.mkdir(parents=True);write(root/'clock-rule.json',clock.RULE)
    compare(root)
    ctx=read(BASE/'runs/alu-routed-landscape-current-v1/inputs/riscv32/context.json')
    ctx.update(timeout_s=120,candidate_budget=14,tool_run_budget=20)
    # No old pilot-specific runtime dependency is used by this contract.
    ctx.pop('typed_guard',None);ctx.pop('typed_rules',None)
    write(root/'context.json',ctx)
    source=[Path(__file__),BASE/'s2g/threshold_clock_v1.py',BASE/'s2g/evidence_portable_v1.py']+tree_files(BASE/'s2g')
    for w in (12,16):
        dst=root/f'w{w}'/'frozen';dst.mkdir(parents=True)
        src=AUDITS/'checks'/f'w{w}';audit=read(AUDITS/'checks/audit.json');verify_manifest(audit['evidence'])
        for name,target in [(f'fair{w}.v','reference.v'),('tb.v','tb.v'),('expected.mem','expected.mem')]:
            shutil.copy2(src/name,dst/target);source.append(src/name)
        spec={'top':'act','ports':{'x':{'direction':'input','width':w,'signed':True},
            'ch':{'direction':'input','width':2,'signed':False},'y':{'direction':'output','width':4,'signed':True}},
            'clocks':[],'resets':[],'latency_cycles':0,
            'verification':{'tb_top':'tb','pass_marker':'AUDIT','minimum_checks':4<<w}}
        write(dst/'spec.json',spec);(dst/'constraints.sdc').write_text(clock.sdc(clock.RULE['calibration_period_ns']))
    source += [Path(ctx['tools'][name]) for name in ('yosys','openroad','iverilog','vvp')]
    source += [Path(ctx['tools']['yosys']).with_name('yosys-abc')]
    source += tree_files(ctx['platform_dir'])
    man={'schema':'s2g.threshold-clock-calibration.v1','created_at':stamp(),'clock_rule':clock.RULE,
        'profiles':[12,16],'golden_repeats':2,'candidate_measurements_permitted':False,
        'scope':'Measurement adapters on audited golden RTL. This is not the fourteen-record qualified landscape.',
        'sources':files_manifest(source),'inputs':files_manifest(tree_files(root))}
    man['calibration_sha256']=identity(man);write(root/'calibration.json',man)
    return man


def evaluate(root):
    root=Path(root).resolve();man=read(root/'calibration.json')
    require(identity({k:v for k,v in man.items() if k!='calibration_sha256'})==man['calibration_sha256'],'calibration changed')
    verify_manifest(man['sources']);verify_manifest(man['inputs']);ctx=read(root/'context.json');measurements=[]
    for w in man['profiles']:
        base=root/f'w{w}';spec=read(base/'frozen/spec.json')
        for repeat in range(2):
            run=base/f'repeat-{repeat}';run.mkdir(exist_ok=True)
            require(not (run/'synthesis.log').exists(),'finished or interrupted calibration is not blindly rerun')
            shutil.copy2(base/'frozen/expected.mem',run/'expected.mem')
            functional=verify.functional(base,run,base/'frozen/reference.v',spec,ctx)
            mapped=verify.synth(base,run,base/'frozen/reference.v',spec,ctx)
            ev=synthesis.collect(base,run,spec,ctx,digest(base/'frozen/reference.v'))
            require(ev['mapping']['status']=='COMPLETE' and ev['timing']['status']=='VALID','invalid calibration evidence')
            m={'input_bits':w,'repeat':repeat,'functional':functional,'mapped':mapped,'run':str(run),
                'area_um2':ev['metrics']['mapped_area']['value'],'slack_at_50ns':ev['metrics']['setup_ws']['value'],
                'fingerprint':ev['structure']['fingerprint']}
            require(m['area_um2'] is not None,'missing area');measurements.append(m)
            write(run/'calibration-result.json',m)
            print('Measured golden',w,repeat,m['area_um2'],m['slack_at_50ns'],flush=True)
    for w in man['profiles']:
        rows=[r for r in measurements if r['input_bits']==w]
        require(len({r['fingerprint'] for r in rows})==len({r['area_um2'] for r in rows})==1,'golden mapping not repeatable')
    selection=clock.select([r['slack_at_50ns'] for r in measurements]);period=selection['selected_period_ns']
    frozen_sdc=root/'selected.sdc';frozen_sdc.write_text(clock.sdc(period));confirmed=[]
    for m in measurements:
        base=root/f'w{m["input_bits"]}';run=Path(m['run']);sta=run/'selected-clock-sta';sta.mkdir()
        script=sta/'sta.tcl';script.write_text(synthesis.sta_script(ctx,'act',run/'mapped.v',frozen_sdc,sta/'paths.json'))
        j=job([ctx['tools']['openroad'],'-exit','-no_splash',script],sta,sta/'sta.log',120)
        write(sta/'sta.job.json',j)
        paths=sta/'paths.json';parsed=synthesis.parse_sta((sta/'sta.log').read_text(),paths.read_text() if paths.exists() else '',j)
        require(parsed['status']=='VALID','selected-clock STA invalid')
        confirmed.append({**{k:m[k] for k in ('input_bits','repeat','area_um2')},'setup_ws_ns':round(parsed['setup_ws']*1e9,6)})
    require(clock.confirm(period,[r['setup_ws_ns'] for r in confirmed]),'golden margin rule failed; do not retune to candidates')
    result={'schema':'s2g.threshold-clock-result.v1','created_at':stamp(),'status':'PASS',**selection,
        'sdc_sha256':digest(frozen_sdc),'measurements':measurements,'confirmation':confirmed,
        'wire_model':synthesis.WIRE_MODEL,'calibration_sha256':man['calibration_sha256'],
        'candidate_results_used':False,'model_calls':0,'routing':'NOT_RUN',
        'evidence':files_manifest(tree_files(root))}
    result['result_sha256']=identity(result);write(root/'clock-result.json',result);return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=('prepare','evaluate'))
    p.add_argument('--root',required=True);a=p.parse_args()
    r=prepare(a.root) if a.command=='prepare' else evaluate(a.root)
    print(json.dumps({k:v for k,v in r.items() if k not in ('sources','inputs','evidence','measurements')},indent=2))


if __name__=='__main__':main()
