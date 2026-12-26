#!/usr/bin/env python3
"""Offline ALU factor statistics and bounded stronger-synthesis controls.

All outputs use new roots. No model, frozen source change, or routing is performed.
"""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import shutil
import statistics
import sys
import time

BASE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(BASE))
from s2g import synthesis, verify
from s2g.common import GateError, digest, files_manifest, identity, read, require, stamp, tree_files, verify_manifest, write, ys

LANDSCAPE=BASE/'runs/alu-routed-landscape-current-v1'
INDEX=LANDSCAPE/'analysis/cache-index.json'
RECIPES=('default','share_aggressive','resyn2_x4','resyn2_x16','deepsyn_30s','share_deepsyn_30s')
RESYN2='balance; rewrite; refactor; balance; rewrite; rewrite -z; balance; refactor -z; rewrite -z; balance'


def eta_squared(rows, dimensions):
    mean=statistics.mean(r['routed_area'] for r in rows)
    total=sum((r['routed_area']-mean)**2 for r in rows)
    groups=defaultdict(list)
    for r in rows:
        key=tuple(json.dumps(r['config'][d],sort_keys=True) for d in dimensions)
        groups[key].append(r['routed_area'])
    return sum(len(v)*(statistics.mean(v)-mean)**2 for v in groups.values())/total if total else None


def ranks(values):
    out=[None]*len(values);order=sorted(range(len(values)),key=values.__getitem__);i=0
    while i<len(order):
        j=i+1
        while j<len(order) and values[order[j]]==values[order[i]]:j+=1
        for k in order[i:j]:out[k]=(i+j-1)/2+1
        i=j
    return out


def spearman(x,y):
    x,y=ranks(x),ranks(y);mx,my=statistics.mean(x),statistics.mean(y)
    denom=math.sqrt(sum((v-mx)**2 for v in x)*sum((v-my)**2 for v in y))
    return sum((a-mx)*(b-my) for a,b in zip(x,y))/denom if denom else None


def entries(design):
    return read(INDEX)[design]['entries']


def statistics_report():
    designs={}
    for design in ('riscv32','kleine32'):
        table=entries(design);rows=[]
        golden=next(x['row'] for x in table.values() if x['config_key']=='__golden__')
        ga=golden['decision_signature']['physical']['area_um2']
        for x in table.values():
            row=x['row'];p=row['decision_signature']['physical']
            if x['config_key']=='__golden__' or p['acceptance']!='ACCEPTED':continue
            rows.append({'config':row['config'],'synth_area':row['area_um2'],'routed_area':p['area_um2']})
        predicates={'full':lambda c:True,'no_adder_sharing':lambda c:not c['addsub_share'],
                    'separate_shifters':lambda c:c['shifter']=='separate','case_select':lambda c:c['select']=='case'}
        designs[design]={'accepted_configurations':len(rows),'golden_routed_area_um2':ga,
            'group_mean_variance_fraction':{'fusion':eta_squared(rows,('addsub_share','shifter')),
                                            'style':eta_squared(rows,('shift_style','select'))},
            'spearman_synth_vs_route_area':spearman([r['synth_area'] for r in rows],[r['routed_area'] for r in rows]),
            'best_gain':{name:1-min(r['routed_area'] for r in rows if pred(r['config']))/ga for name,pred in predicates.items()}}
    return {'schema':'s2g.representation-statistics.v1','created_at':stamp(),'designs':designs,
            'definition':'Marginal group-mean eta-squared on accepted non-golden configurations, with mean tie ranks for Spearman.',
            'limitations':['Two-way interactions are not allocated; accepted-only filtering breaks exact factorial balance.',
                          'Grouped variance is descriptive and does not establish causation or a general architecture/style split.',
                          'Style dimensions do not represent the full space of logic synthesis.'],
            'sources':files_manifest([INDEX,LANDSCAPE/'analysis/report.json'])}


def script(ctx, top, rtl, run, recipe):
    require(recipe in RECIPES,'unknown recipe')
    lib=Path(ctx['platform_dir'])/ctx['liberty'];excludes=' '.join('-dont_use '+x for x in ctx['dont_use'])
    text=f'read_verilog -sv {ys(rtl)}\n'
    if recipe.startswith('share'):
        text+=f'hierarchy -top {top}\nproc\nflatten\nopt\nwreduce\nopt_share\nshare -aggressive\nopt -full\n'
    text+=f'synth -top {top} -flatten -run begin:fine\nwrite_json {ys(run/"coarse.json")}\n'
    text+=f'synth -top {top} -flatten -run fine:\ndfflibmap -liberty {ys(lib)}\n'
    abc=None
    if recipe.startswith('resyn2'):
        repeats=int(recipe.split('x')[-1]);abc='strash; '+(RESYN2+'; ')*repeats+'&get -n; &dch -f; &nf; &put'
    if 'deepsyn' in recipe:
        abc='strash; &get -n; &deepsyn -I 1000 -J 20 -T 30 -S 17; &dch -f; &nf; &put'
    if abc:(run/'abc.script').write_text(abc+'\n')
    text+=f'abc -liberty {ys(lib)} {excludes}'+(f' -script {ys(run/"abc.script")}' if abc else '')+'\n'
    text+='hilomap -singleton -hicell '+' '.join(ctx['tiehi'])+' -locell '+' '.join(ctx['tielo'])+'\n'
    text+='insbuf -buf '+' '.join(ctx['buffer'])+'\n'
    text+=f'clean\nread_liberty -lib {ys(lib)}\ncheck -assert\ntee -q -o stat.json stat -json -liberty {ys(lib)}\n'
    text+=f'stat -liberty {ys(lib)}\nwrite_verilog -noattr -noexpr {ys(run/"mapped.v")}\nwrite_json {ys(run/"mapped.json")}\n'
    return text


def prepare(root):
    root=Path(root).resolve();require(root.is_relative_to(BASE.parent) and not root.exists(),'root must be new and under S2G')
    root.mkdir(parents=True);tasks=[];outputs=[];sources=[INDEX,Path(__file__)]+tree_files(BASE/'s2g')
    for design in ('riscv32','kleine32'):
        table=entries(design);candidates=[x['row'] for x in table.values() if x['config_key']!='__golden__']
        golden=next(x['row'] for x in table.values() if x['config_key']=='__golden__')
        syn=[r for r in candidates if r['setup_ws_ns'] is not None and r['setup_ws_ns']>=0]
        route=[r for r in candidates if r['decision_signature']['physical']['acceptance']=='ACCEPTED']
        chosen={'golden':golden,'synthesis_best':min(syn,key=lambda r:r['area_um2']),
                'routed_best':min(route,key=lambda r:r['decision_signature']['physical']['area_um2'])}
        inputs=LANDSCAPE/'inputs'/design;dst=root/design/'frozen';dst.mkdir(parents=True)
        for path in inputs.iterdir():
            if path.is_file():shutil.copy2(path,dst/path.name);sources.append(path);outputs.append(dst/path.name)
        ctx=read(dst/'context.json')
        for path in (Path(ctx['platform_dir'])/ctx['liberty'],Path(ctx['platform_dir'])/ctx['cell_lef'],Path(ctx['tools']['yosys'])):sources.append(path)
        for label,row in chosen.items():
            src=Path(row['workspace'])/'candidates'/row['candidate']/'rtl.v';require(src.is_file(),'missing frozen candidate RTL')
            path=root/design/(label+'.v');shutil.copy2(src,path);sources.append(src);outputs.append(path)
            for recipe in RECIPES:tasks.append({'design':design,'source':label,'recipe':recipe,'rtl':str(path),
                'historical_synth_area':row['area_um2'],'historical_synth_ws':row['setup_ws_ns'],
                'historical_fingerprint':row['fingerprint'],'historical_routed_area':row['decision_signature']['physical']['area_um2']})
    m={'schema':'s2g.strong-synthesis-control.v1','created_at':stamp(),'model_calls':0,'tasks':tasks,'recipes':list(RECIPES),
       'limits':{'synthesis_timeout_s':120,'proof_timeout_s':120,'deepsyn_inner_timeout_s':30,'workers_max':4},
       'scope':'Fixed candidate set and six recipes. Synthesis/STA only; no claim of routed superiority under changed synthesis.',
       'fairness':'Both golden and two hindsight-selected representation controls receive every recipe. Default must reproduce historical synthesis evidence.',
       'code':files_manifest(sources),'outputs':files_manifest(outputs)}
    m['protocol_sha256']=identity(m);write(root/'protocol.json',m);write(root/'statistics.json',statistics_report())
    return m


def evaluate_one(root,task):
    started=time.monotonic()
    root=Path(root);folder=root/task['design'];run=folder/task['source']/task['recipe'];run.mkdir(parents=True,exist_ok=True)
    if (run/'result.json').exists():return read(run/'result.json')
    ctx=read(folder/'frozen/context.json');ctx['timeout_s']=120;spec=read(folder/'frozen/spec.json');rtl=Path(task['rtl'])
    result={**task,'status':'FAILED','functional':None,'mapped_proof':None,'area_um2':None,'setup_ws_ns':None,'error':None}
    try:
        verify.functional(folder,run,rtl,spec,ctx);result['functional']='PASS'
        verify.yosys_script(ctx,run,'synthesis',script(ctx,spec['top'],rtl,run,task['recipe']))
        lib=Path(ctx['platform_dir'])/ctx['liberty'];mapped=run/'mapped.v'
        verify.yosys_script(ctx,run,'canonical_netlist',f'read_liberty -lib {ys(lib)}\nread_verilog {ys(mapped)}\nhierarchy -check -top {spec["top"]}\nwrite_json {ys(run/"mapped.json")}')
        verify.proof(ctx,run,'mapped_equivalence',folder/'frozen/reference.v',mapped,spec['top'],True)
        result['mapped_proof']='PASS';ev=synthesis.collect(folder,run,spec,ctx,digest(rtl))
        for dest,name in (('area_um2','mapped_area'),('setup_ws_ns','setup_ws'),('depth','logic_depth')):
            result[dest]=ev['metrics'][name]['value'] if ev['metrics'][name]['status']=='VALID' else None
        result.update(status='COMPLETE',fingerprint=ev['structure']['fingerprint'],
                      synthesis_feasible=result['setup_ws_ns'] is not None and result['setup_ws_ns']>=0)
        if task['recipe']=='default':
            require(result['area_um2']==task['historical_synth_area'] and result['setup_ws_ns']==task['historical_synth_ws']
                    and result['fingerprint']==task['historical_fingerprint'],'default does not reproduce historical measurement')
        result['evidence']=files_manifest(tree_files(run))
    except (GateError,OSError,KeyError,ValueError) as e:result.update(status='FAILED',error=str(e))
    result['measurement_wall_s']=round(time.monotonic()-started,3)
    write(run/'result.json',result)
    print(task['design'],task['source'],task['recipe'],result['status'],result['area_um2'],result['setup_ws_ns'],result['error'] or '',flush=True)
    return result


def evaluate(root,workers):
    root=Path(root).resolve();m=read(root/'protocol.json')
    require(identity({k:v for k,v in m.items() if k!='protocol_sha256'})==m['protocol_sha256'],'protocol changed')
    verify_manifest(m['code']);verify_manifest(m['outputs']);require(1<=workers<=4,'workers must be 1..4')
    with ProcessPoolExecutor(workers) as pool:rows=list(pool.map(evaluate_one,[str(root)]*len(m['tasks']),m['tasks']))
    report={'schema':'s2g.strong-synthesis-results.v1','protocol_sha256':m['protocol_sha256'],'model_calls':0,'runs':rows,
            'completed':sum(r['status']=='COMPLETE' for r in rows),'scheduled':len(rows),'routing':'NOT_RUN'}
    write(root/'results.json',report);return report


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=('statistics','prepare','evaluate'))
    p.add_argument('--root',required=True);p.add_argument('--workers',type=int,default=4);a=p.parse_args()
    if a.command=='statistics':
        out=Path(a.root).resolve();require(out.is_relative_to(BASE.parent) and not out.exists(),'output must be new under S2G')
        result=statistics_report();write(out,result)
    elif a.command=='prepare':result=prepare(a.root)
    else:result=evaluate(a.root,a.workers)
    print(json.dumps({k:v for k,v in result.items() if k not in ('code','outputs','tasks','runs','sources')},indent=2))


if __name__=='__main__':main()
