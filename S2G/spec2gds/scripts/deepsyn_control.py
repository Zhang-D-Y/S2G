#!/usr/bin/env python3
"""Corrected bounded DeepSyn control; retains the initial failed protocol/results."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import representation_audit as base
from s2g.common import digest, files_manifest, identity, read, require, verify_manifest, write

ORIGINAL_SCRIPT=base.script


def bounded_script(ctx,top,rtl,run,recipe):
    text=ORIGINAL_SCRIPT(ctx,top,rtl,run,recipe)
    if 'deepsyn' in recipe:
        path=run/'abc.script'
        path.write_text(path.read_text().replace('&deepsyn -I 1000','&deepsyn -I 1'))
    return text


def prepare(root):
    m=base.prepare(root);root=Path(root).resolve()
    write(root/'preparation-only.json',m)
    m['parent_preparation_sha256']=m.pop('protocol_sha256')
    m['tasks']=[t for t in m['tasks'] if 'deepsyn' in t['recipe']]
    m['recipes']=[r for r in base.RECIPES if 'deepsyn' in r]
    m['limits'].update(deepsyn_restarts=1,deepsyn_inner_timeout_s=30)
    m['correction']='ABC -T applies to each restart. I=1 bounds the search; the initial I=1000 outer-cap failures remain separate.'
    m['code'].update(files_manifest([Path(__file__)]))
    m['protocol_sha256']=identity(m);write(root/'protocol.json',m)
    return m


def one(root,task):
    base.script=bounded_script
    try:return base.evaluate_one(root,task)
    finally:base.script=ORIGINAL_SCRIPT


def evaluate(root,workers):
    root=Path(root).resolve();m=read(root/'protocol.json')
    require(identity({k:v for k,v in m.items() if k!='protocol_sha256'})==m['protocol_sha256'],'protocol changed')
    verify_manifest(m['code']);verify_manifest(m['outputs']);require(1<=workers<=4,'workers must be 1..4')
    with ProcessPoolExecutor(workers) as pool:rows=list(pool.map(one,[str(root)]*len(m['tasks']),m['tasks']))
    out={'schema':'s2g.strong-synthesis-results.v1','protocol_sha256':m['protocol_sha256'],'model_calls':0,
         'runs':rows,'scheduled':len(rows),'completed':sum(r['status']=='COMPLETE' for r in rows),'routing':'NOT_RUN'}
    write(root/'results.json',out);return out


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=('prepare','evaluate'))
    p.add_argument('--root',required=True);p.add_argument('--workers',type=int,default=4);a=p.parse_args()
    out=prepare(a.root) if a.command=='prepare' else evaluate(a.root,a.workers)
    print(json.dumps({k:v for k,v in out.items() if k not in ('code','outputs','tasks','runs')},indent=2))


if __name__=='__main__':main()
