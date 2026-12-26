#!/usr/bin/env python3
"""Explicitly live collector for the existing frozen v3 registration.

This launch layer does not edit the frozen controller, policies or registration.
It freezes its own executable/authorization receipt, serializes launches, bounds
parallelism, and uses the experiment's shared reserve-before-send cost ledger.
"""
import argparse
import fcntl
import json
import multiprocessing
import os
import shutil
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

BASE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(BASE))
import alu_v3
from s2g import controller_v3, cost, provider
from s2g.common import GateError,digest,files_manifest,identity,read,require,stamp,verify_manifest,write

SCHEMA='s2g.alu-v3-live-launch.v1'
TERMINAL=('COMPLETE','STOPPED')


def check_request(cfg,request,ledger,owner):
    require(cfg['base_url']=='https://api.deepseek.com' and cfg['model']=='deepseek-flash','unexpected provider')
    require(cfg.get('transport_retries')==0,'transport retries are not authorized')
    for key,value in {'model':'deepseek-flash','thinking':{'type':'disabled'},'temperature':1.0,'max_tokens':8192}.items():
        require(request.get(key)==value,'request differs from frozen configuration: '+key)
    require(ledger['ceiling']==10.0 and cost.Ledger.committed(ledger)<=10.0+1e-12,'currency ceiling mismatch')
    require(len(ledger['entries'])<=384,'global request ceiling reached')
    require(any(e['owner']==owner and e['status']=='RESERVED' for e in ledger['entries'].values()),
            'request has no reserved cost allowance')


class Transport(provider.OpenAICompatible):
    def __init__(self,cfg,root,owner):
        super().__init__(cfg);self.root=Path(root);self.owner=owner

    def send(self,request):
        launch=read(self.root/'live-launch.json')
        verify_manifest(launch['runtime'])
        require(identity({k:v for k,v in launch.items() if k!='launch_sha256'})==launch['launch_sha256'],
                'launch receipt changed')
        require(not (self.root/'STOP_NETWORK').exists(),'network calls stopped by the collector')
        check_request(self.cfg,request,read(self.root/'cost_ledger.json'),self.owner)
        result=super().send(request)
        # A provider ignoring the frozen thinking mode stops subsequent network work.
        choices=(result.get('response') or {}).get('choices') or []
        if choices and (choices[0].get('message') or {}).get('reasoning_content'):
            write(self.root/'STOP_NETWORK',{'at':stamp(),'reason':'provider returned reasoning with thinking disabled'})
            result['error']='provider returned reasoning with thinking disabled; network collection stopped'
        return result


def prepare(root,registration_sha,workers):
    root=Path(root).resolve();man=alu_v3.verify(root)
    require(man['registration_sha256']==registration_sha,'explicit registration acknowledgement differs')
    require(1<=workers<=4,'workers must be 1..4')
    account=read(root/'preflight-account.json');prices=read(root/'preflight-pricing.json')
    require(account['status']==prices['status']=='PASS' and account['balance_covers_ceiling'], 'preflight failed')
    require(account['registration_sha256']==registration_sha,'account preflight targets another registration')
    require(prices['rates']=={k:man['budget']['pricing'][k] for k in ('input_cache_hit','input_cache_miss','output','per_tokens')},
            'pricing changed; freeze a new registration before sending')
    ledger=read(root/'cost_ledger.json')
    require(ledger['ceiling']==10.0 and identity(ledger['pricing'])==identity(man['budget']['pricing']),'cost ledger changed')
    runtime={p:h for p,h in man['sources'].items() if '/s2g/' in p}
    runtime.update(files_manifest([Path(__file__),root/'registration.json']))
    auth={'user_instruction':'启动试验','scope':'the previously disclosed v3 C0 typed pilot: both designs, A2/A3, six repetitions',
          'registration_sha256':registration_sha,'request_ceiling':384,'currency':'CNY','currency_ceiling':10.0,
          'data_scope':'frozen ALU RTL, specification, synthesis evidence; A3 physical evidence for evaluated candidates only',
          'endpoint':'https://api.deepseek.com','model':'deepseek-flash','thinking':{'type':'disabled'}}
    launch={'schema':SCHEMA,'created_at':stamp(),'registration_sha256':registration_sha,'workers':workers,
            'cores_per_worker':4,'authorization':auth,'runtime':runtime,
            'preflight':files_manifest([root/'preflight-account.json',root/'preflight-pricing.json']),
            'execution':'submit registered runs in order; at most four independent loops at once; shared cost ceiling takes precedence'}
    launch['launch_sha256']=identity(launch)
    path=root/'live-launch.json'
    if path.exists():
        old=read(path);verify_manifest(old['runtime'])
        require(old['registration_sha256']==registration_sha and old['workers']==workers,'existing launch differs')
        require(identity({k:v for k,v in old.items() if k!='launch_sha256'})==old['launch_sha256'],'existing launch changed')
        return man,old
    write(path,launch)
    shutil.copy2(Path(__file__),root/'code_snapshot/scripts/collect_alu_v3.py')
    return man,launch


def worker_init(cpu_queue):
    os.sched_setaffinity(0,cpu_queue.get())


def run_one(root,run):
    root=Path(root);m=read(Path(run['workspace'])/'loops/main/manifest.json')
    loop=controller_v3.Loop(run['workspace'],'main',Transport(m['policy']['provider'],root,m['manifest_sha256']))
    state=loop.run()
    return {'run':run['run'],'state':state['state'],'stop_reason':state.get('stop_reason'),
            'label':(state.get('final') or {}).get('label')}


def launch_gate(man,ledger):
    if len(ledger['entries'])>=man['budget']['request_ceiling']:
        return 'global_request_ceiling'
    # Do not launch new cold loops if there is insufficient headroom even for a
    # maximal output reservation. Active loops still settle and confirm normally.
    cfg=read(man['runs'][0]['policy'])['provider']
    minimum=cost.Ledger.worst_case(ledger['pricing'],0,cfg['max_tokens'],1)
    if ledger['ceiling']-cost.Ledger.committed(ledger)<minimum:
        return 'global_currency_ceiling'
    return None


def collect(root,registration_sha,workers):
    root=Path(root).resolve();lock=(root/'collector.lock').open('a')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError as e:raise GateError('another collector is active') from e
    man,launch=prepare(root,registration_sha,workers)
    verify_manifest(launch['preflight'])
    require(shutil.disk_usage(root).free/2**30>=40,'less than 40 GiB disk headroom')
    cpus=sorted(os.sched_getaffinity(0));require(workers*4<=len(cpus),'insufficient CPU affinity')
    pending=[];results=[]
    for run in man['runs']:
        s=read(Path(run['workspace'])/'loops/main/state.json')
        if s['state'] in TERMINAL:
            results.append({'run':run['run'],'state':s['state'],'label':(s.get('final') or {}).get('label')})
        else:pending.append(run)
    active={};stop=None;start=time.monotonic()

    def checkpoint(status):
        led=read(root/'cost_ledger.json')
        write(root/'collector-status.json',{'schema':SCHEMA,'at':stamp(),'pid':os.getpid(),'status':status,
              'registration_sha256':registration_sha,'launch_sha256':launch['launch_sha256'],
              'workers':workers,'completed':results,'active':[r['run'] for r in active.values()],
              'pending':[r['run'] for r in pending],'request_reservations':len(led['entries']),
              'cost_upper_cny':cost.Ledger.committed(led),'currency_ceiling':led['ceiling'],
              'stop_reason':stop,'elapsed_s':round(time.monotonic()-start,1)})
        write(root/'score-live.json',alu_v3.score(root))

    ctx=multiprocessing.get_context('fork');queue=ctx.Queue()
    for n in range(workers):queue.put(cpus[4*n:4*(n+1)])
    checkpoint('STARTING')
    print('Live collector started',registration_sha,'workers',workers,flush=True)
    with ProcessPoolExecutor(workers,mp_context=ctx,initializer=worker_init,initargs=(queue,)) as pool:
        while pending or active:
            if (root/'STOP_NETWORK').exists():stop='network_safety_stop'
            stop=stop or launch_gate(man,read(root/'cost_ledger.json'))
            while pending and len(active)<workers and not stop:
                run=pending.pop(0);future=pool.submit(run_one,str(root),run);active[future]=run
                print('START',run['run'],flush=True)
            checkpoint('RUNNING' if active else ('BUDGET_STOPPED' if stop else 'COMPLETE'))
            if not active:break
            done,_=wait(active,timeout=30,return_when=FIRST_COMPLETED)
            for future in done:
                run=active.pop(future)
                try:result=future.result()
                except Exception as e:
                    # Do not retry network requests or change policy after an infrastructure failure.
                    result={'run':run['run'],'state':'COLLECTOR_ERROR','error_type':type(e).__name__}
                    stop='worker_error:'+type(e).__name__
                results.append(result);print('DONE',json.dumps(result),flush=True)
    checkpoint('COMPLETE' if not pending and not stop else 'STOPPED')
    print('Collector finished; all scheduled rows retained in score-live.json',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',required=True)
    p.add_argument('--registration-sha256',required=True);p.add_argument('--workers',type=int,default=4)
    p.add_argument('--live',action='store_true');p.add_argument('--prepare-only',action='store_true')
    a=p.parse_args();require(a.live,'explicit --live is required')
    if a.prepare_only:
        _,launch=prepare(a.root,a.registration_sha256,a.workers)
        print(json.dumps({'status':'PREPARED','launch_sha256':launch['launch_sha256'],'paid_calls':0}))
    else:collect(a.root,a.registration_sha256,a.workers)


if __name__=='__main__':main()
