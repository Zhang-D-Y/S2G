#!/usr/bin/env python3
"""Real-artifact v3 packet/cache smoke, with fresh final EDA confirmation; no model calls."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import sys
from pathlib import Path
BASE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(BASE))
from s2g import alu, controller_v3 as controller, measured_cache, provider
from s2g.common import digest, files_manifest, read, require, stamp, write
import alu_v3


def one(design,arm,root):
    root=Path(root);root.mkdir(parents=True)
    p=alu_v3.policy(design,'typed',4)
    ir=p['generation']['ir'];origin=ir['origin_config']
    first=dict(origin,addsub_share=list(alu.ADDER_OPS),shifter='reverse_right',shift_style='native',select='and_or')
    second=dict(first,shift_style='stages_msb_first')
    def edits(a,b):return [{'op':'set','dimension':k,'value':b[k]} for k in sorted(a) if a[k]!=b[k]]
    replies=[{'action':'alu','parent':'c0000','edits':edits(origin,first),'hypothesis':'scripted plumbing fixture'},
             {'action':'alu','parent':'c0001','edits':edits(first,second),'hypothesis':'scripted child of unpromoted parent'},
             {'action':'alu','parent':'c0000','edits':edits(origin,second),'hypothesis':'duplicate must be charged'},
             {'action':'stop','reason':'end of offline fixture'}]
    write(root/'policy.json',p);write(root/'responses.json',replies)
    ws=root/'workspace';alu_v3.fresh_workspace(ws,design,4)
    t=provider.Scripted([{'content':json.dumps(x)} for x in replies])
    controller.init(ws,'main',arm,root/'policy.json',t)
    loop=controller.Loop(ws,'main',t);st=loop.run();summary=read(ws/'loops/main/summary.json')
    require(st['state']=='COMPLETE' and st['final']['label']=='ACCEPTED_IMPLEMENTATION', 'fresh final confirmation failed')
    require(len(st['candidates'])==3 and summary['evaluation_cache']['hits']==6,'unexpected cache/candidate accounting')
    require([a['outcome'] for a in st['attempts']][-2:]==['DUPLICATE','MODEL_STOPPED'],'duplicate not charged')
    packet=read(ws/'loops/main/proposals/p004/packet.json')
    require({x['candidate_id'] for x in packet['evaluated_candidates']}==set(st['candidates']),'history is incomplete or foreign')
    for row in packet['evaluated_candidates']:
        require(('final_route' in row['metrics'])==(arm=='A3'),'cross-arm physical exposure')
        require(row['provenance']['source_kind']=='measured_cache' and not row['provenance']['fresh_tool_run'],'origin label missing')
    require(all(x['fresh'] and x['matches_search'] for x in st['final']['fresh_confirmation'].values()),'fresh/cache disagreement')
    # No prompt can query an unvisited table row. Only candidate-bound catalogs are delivered.
    require({q['candidate'] for q in packet['query_catalog']}<=set(st['candidates']),'foreign query catalog')
    result={'design':design,'arm':arm,'status':'PASS','model_calls':0,'cache_hits':summary['evaluation_cache']['hits'],
            'mechanism':summary['mechanism'],'final':st['final'],'outcomes':[a['outcome'] for a in st['attempts']],
            'prompt_files':files_manifest(list((ws/'loops/main/proposals').glob('*/request-*/request.json'))),
            'summary_sha256':digest(ws/'loops/main/summary.json')}
    write(root/'audit.json',result)
    print(design,arm,'PASS',flush=True)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',required=True)
    p.add_argument('--workers',type=int,default=4);a=p.parse_args()
    root=Path(a.root).resolve();require(not root.exists() and root.is_relative_to(BASE.parent),'smoke root must be new and under S2G')
    require(1<=a.workers<=4,'smoke workers must be 1..4');root.mkdir(parents=True)
    tasks=[(d,arm,str(root/d/arm)) for d in ('riscv32','kleine32') for arm in ('A2','A3')]
    with ProcessPoolExecutor(a.workers) as pool:
        fs=[pool.submit(one,*x) for x in tasks];rows=[f.result() for f in fs]
    write(root/'audit.json',{'schema':'s2g.alu-v3-smoke.v1','at':stamp(),'status':'PASS','model_calls':0,'runs':rows,
                            'scope':'inspected scripted fixtures; pipeline/feedback evidence, not an LLM improvement result'})
    print('All four v3 scripted smokes PASS; zero model calls',flush=True)


if __name__=='__main__':main()
