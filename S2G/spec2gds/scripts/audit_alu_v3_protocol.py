#!/usr/bin/env python3
"""Recompute v3 utilization/ranks without altering any v3 record."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import statistics
import sys
BASE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(BASE))
from s2g import provider
from s2g.common import digest, files_manifest, read, require, stamp, write
import alu_v3


def rank(area, reference):
    strict=100*sum(x>area for x in reference)/len(reference)
    ties=100*sum(x==area for x in reference)/len(reference)
    return {'strict_percentile':strict,'midrank_percentile':strict+ties/2}


def audit(root):
    man=alu_v3.verify(root);index=read(alu_v3.INDEX);actions=Counter();samples=[];runs=[];sources=[]
    for r in man['runs']:
        folder=Path(r['workspace'])/'loops/main';state=read(folder/'state.json');summary=read(folder/'summary.json')
        sources += [folder/'state.json',folder/'summary.json']
        count=0
        table=index[r['design']]['entries']
        accepted=[v['row']['decision_signature']['physical']['area_um2'] for v in table.values()
                  if v['config_key']!='__golden__' and v['row']['decision_signature']['physical']['acceptance']=='ACCEPTED']
        require(len(accepted)=={'riscv32':420,'kleine32':427}[r['design']],'unexpected library denominator')
        for path in sorted((folder/'proposals').glob('*/request-*/response.json')):
            sources.append(path);obj=provider.extract_json(read(path).get('content')) or {}
            actions[obj.get('action','unparsed')]+=1
        for a in state['attempts']:
            cid=a.get('candidate')
            if not cid or a.get('outcome')=='DUPLICATE' or not state['candidates'].get(cid,{}).get('synth_run'):continue
            count+=1;sha=state['candidates'][cid]['rtl_sha256'] if 'rtl_sha256' in state['candidates'][cid] else a['rtl_sha256']
            require(sha in table,'evaluated candidate absent from landscape')
            row=table[sha]['row'];physical=row['decision_signature']['physical']
            require(physical['acceptance']=='ACCEPTED','percentile comparison scope changed')
            samples.append({'run':r['run'],'design':r['design'],'arm':r['arm'],'proposal':a['proposal'],
                'candidate':cid,'parent':a['parent'],'first_evaluated':count==1,'rtl_sha256':sha,
                'area_um2':physical['area_um2'],'accepted_denominator':len(accepted),**rank(physical['area_um2'],accepted)})
        runs.append({'run':r['run'],'evaluated':count,'confirmed_gain':summary['final']['confirmed_routed_gain_rel']})
    def means(rows):
        return {k:statistics.mean(x[k] for x in rows) if rows else None for k in ('strict_percentile','midrank_percentile')}
    result={'schema':'s2g.alu-v3-protocol-audit.v1','created_at':stamp(),'paid_calls':0,
        'registration_sha256':man['registration_sha256'],'requests':dict(actions),'requests_total':sum(actions.values()),
        'evaluated':len(samples),'zero_evaluated_runs':sum(x['evaluated']==0 for x in runs),
        'conditional_gain':{str(n):{'runs':sum(x['evaluated']>=n for x in runs),
            'mean':statistics.mean(x['confirmed_gain'] for x in runs if x['evaluated']>=n)} for n in (2,3)},
        'proposal_rank':{**means(samples),'strict_median':statistics.median(x['strict_percentile'] for x in samples),
                         'at_least_90':sum(x['strict_percentile']>=90 for x in samples)},
        'first_evaluated':{d:{'n':len(rows),**means(rows)} for d in ('riscv32','kleine32')
                           for rows in [[x for x in samples if x['design']==d and x['first_evaluated']]]},
        'by_arm':{a:{'n':len(rows),**means(rows)} for a in ('A2','A3') for rows in [[x for x in samples if x['arm']==a]]},
        'definition':'Strict rank = percent of accepted non-golden library rows with larger routed area; midrank assigns half credit to ties.',
        'qualification':'Post hoc conditional gains and correlated per-proposal ranks are descriptive; they do not prove a causal volume-only explanation or general ranking superiority.',
        'correction':'The claimed kleine first-move 87th percentile is not reproduced under this explicit definition.',
        'sources':files_manifest(sources+[alu_v3.INDEX]),'runs':runs,'proposals':samples}
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    out=Path(a.output).resolve();require(out.is_relative_to(BASE.parent/'data') and not out.exists(),'output must be new under S2G/data')
    result=audit(a.root);write(out,result)
    with out.with_suffix('.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(result['proposals'][0]));w.writeheader();w.writerows(result['proposals'])
    print(json.dumps({k:v for k,v in result.items() if k not in ('sources','runs','proposals')},indent=2))


if __name__=='__main__':main()
