#!/usr/bin/env python3
"""Offline v4 preparation and compliance gate. This CLI cannot send paid requests."""
import argparse
import json
import random
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
from s2g import controller_v4 as controller, generation, protocol_v4, provider, workspace
from s2g.common import GateError, digest, files_manifest, identity, read, require, stamp, tree_files, verify_manifest, write
import alu_v3

SCHEMA = 's2g.alu-registration.v4'
DESIGNS = ('riscv32', 'kleine32')
ARMS = ('A2', 'A3')


def policy(design, mode='typed', n=8):
    p = alu_v3.policy(design, mode, n)
    p.update(controller_version=controller.VERSION, policy_version=f'alu-v4-C0-{design}-{mode}-n{n}')
    p['budget'].update(model_requests=n, query_calls=0, query_chars=0)
    p['provider']['transport_retries'] = 0
    p['experiment'] = {'primary_metric': 'per-run freshly confirmed routed area gain over raw golden',
                       'goal_text': 'Minimize final routed area under the frozen acceptance gates.'}
    p['compliance'] = {'minimum_distinct': (3*n+3)//4, 'forbidden_formats': 0,
                       'definition': 'fixed N decisions; zero schema errors; at least ceil(0.75*N) distinct evaluated candidates'}
    return p


def fresh_workspace(path, design, n):
    # Reuse only C0 workspace construction. This never invokes the v3 prompt/controller.
    alu_v3.fresh_workspace(Path(path), design, n)


def new_root(root):
    root = Path(root).resolve()
    require(root.is_relative_to(BASE.parent) and not root.exists(), 'root must be new and under S2G')
    root.mkdir(parents=True)
    return root


def freeze(root):
    """Freeze an offline plan, not a live registration or a payment authorization."""
    root = new_root(root)
    outputs = []
    policies = {}
    for design in DESIGNS:
        policies[design] = {}
        for mode in ('typed', 'hybrid'):
            path = root/design/f'policy-{mode}-n8.json';write(path, policy(design, mode))
            policies[design][mode] = str(path);outputs.append(path)
    plans = []
    rng = random.Random(20261016)
    for repeat in range(1, 7):
        ds = list(DESIGNS);rng.shuffle(ds)
        for design in ds:
            arms = list(ARMS);rng.shuffle(arms)
            for arm in arms:
                plans.append({'run': f'{design}-{arm}-r{repeat}', 'design': design, 'arm': arm, 'repeat': repeat,
                              'policy': policies[design]['typed']})
    sources = tree_files(BASE/'s2g') + tree_files(BASE/'scripts') + tree_files(BASE/'tests') + [
        BASE/'configs/loop-policy-v1.json', BASE/'configs/local-nangate45.json',
        BASE/'configs/alu-actions-v1.json', BASE/'configs/pricing-deepseek-flash-2026-10-13.json',
        BASE.parent/'docs/ALU_A2A3_Protocol_v4_EN.md']
    sources += [BASE/'examples'/example/'alu_ir.json' for example in ('riscv_alu32','kleine_alu32')]
    sources += [alu_v3.INDEX, alu_v3.INDEX.parent/'report.json', alu_v3.INDEX.parent/'routed-projections.json',
                alu_v3.INDEX.parent/'landscape-summary.json']
    require(all(p.is_file() for p in sources), 'preparation sources must all exist before freezing')
    for path in sources:
        if path.is_relative_to(BASE/'s2g') or path.is_relative_to(BASE/'scripts') or path.is_relative_to(BASE/'tests'):
            dest = root/'code_snapshot'/path.relative_to(BASE)
            dest.parent.mkdir(parents=True, exist_ok=True);shutil.copy2(path, dest)
    outputs += tree_files(root/'code_snapshot')
    man = {'schema': SCHEMA, 'created_at': stamp(), 'status': 'OFFLINE_PLAN_FROZEN; LIVE_NOT_AUTHORIZED',
        'paid_calls': 0, 'controller_version': controller.VERSION, 'protocol_version': protocol_v4.VERSION,
        'policies': policies, 'runs': plans,
        'contract': 'C0 unchanged: designs, raw golden RTL, SDC, floorplan, corner, seed, vocabulary, checker and evaluator',
        'compliance_smoke': {'design': 'kleine32', 'arms': list(ARMS), 'runs': 2, 'decisions_per_run': 8,
            'maximum_requests': 16, 'zero_forbidden_formats': True, 'minimum_distinct_evaluated_per_run': 6,
            'gate': 'both live loops PASS before any primary request; no optimization-gain gate',
            'execution': 'search only; no fresh physical confirmation needed to assess protocol use',
            'failure': 'FAIL blocks primary. Any revision requires a new immutable protocol/plan and smoke.',
            'incomplete': 'transport, infrastructure or currency interruption is INCONCLUSIVE; no primary launch',
            'cost': 'CNY0.20 is an estimate, not a safe completion ceiling. Freeze an authorized hard ceiling, refreshed pricing and balance preflight before live.'},
        'primary': {'mode': 'typed', 'runs_per_arm_per_design': 6, 'decisions_per_run': 8,
            'maximum_requests': 192, 'search': 'hash/contract-verified cache for own submitted typed candidates only',
            'confirmation': 'fresh synthesis and routed confirmation for selected winner and raw golden',
            'selector': 'same routed-pool selector in both arms; unchanged online synthesis promotion',
            'readings': ['per-design confirmed gain vs fixed independent-sampling N=8 mean',
                         'per-design A3 minus A2 confirmed gain', 'recovered-candidate counts and final selection'],
            'missing': 'include all scheduled runs; unknown gains remain null, report coverage and utilization',
            'secondary': ['strict and midrank per-proposal percentiles including parent-conditioned descriptive slices',
                          'distinct configurations, schema failures, duplicates, repair edits, cost'],
            'scope': 'development pilot on already inspected landscapes; six repeats detect only large effects',
            'extension': 'ten repeats requires a separately frozen extension and explicit authorization; never auto-extend based on significance'},
        'secondary': {'hybrid': 'policy only; excluded from primary and compliance smoke'},
        'execution_order': {'seed': 20261016, 'kind': 'design and arm order shuffled within repeat blocks'},
        'live_requirements': ['explicit stage-specific authorization and data-sending scope',
                              'new live workspace registration and immutable pricing/budget ledger',
                              'model-list, current-price and balance preflight',
                              'verified two-loop compliance receipt before primary launch'],
        'budget_note': '8 requests per run, not the v3 16. Historical CNY2-3 estimates are not worst-case bounds.',
        'controls': {'source': str(alu_v3.INDEX.parent/'routed-projections.json'), 'budget': 8,
                     'seeds': [100000, 109999], 'kind': '10000-seed empirical reference, not a full random-search distribution'},
        'sources': files_manifest(sources), 'outputs': files_manifest(outputs)}
    man['registration_sha256'] = identity(man);write(root/'registration.json', man)
    return {'registration_sha256': man['registration_sha256'], 'runs_planned': len(plans),
            'maximum_primary_requests': 192, 'live_authorized': False, 'paid_calls': 0}


def verify(root):
    man = read(Path(root)/'registration.json')
    require(man['schema'] == SCHEMA and identity({k:v for k,v in man.items() if k != 'registration_sha256'}) == man['registration_sha256'],
            'v4 offline plan changed')
    verify_manifest(man['sources']);verify_manifest(man['outputs'])
    return man


def offline_smoke(root):
    """Real measured artifacts, random scripted decisions; no tools or model inference."""
    root = new_root(root);rows=[];outside=[]
    for arm in ARMS:
        folder=root/arm;p=policy('kleine32');write(folder/'policy.json',p)
        ws=folder/'workspace';fresh_workspace(ws,'kleine32',8)
        t=generation.RandomTransport('random_independent_sampling',7)
        controller.init(ws,'main',arm,folder/'policy.json',t)
        loop=controller.Loop(ws,'main',t)
        # Search-only smoke must not invoke an EDA command or publish an implementation label.
        for _ in range(500):
            if loop.state['state'] in ('FINAL_CONFIRMATION','COMPLETE','STOPPED'):break
            loop.run(max_steps=1)
        require(loop.state['state']=='FINAL_CONFIRMATION','smoke did not complete its search allocation')
        c=controller.compliance(loop.state,8,6);require(c['status']=='PASS','offline compliance failed')
        packet_paths=sorted((ws/'loops/main/proposals').glob('*/packet.json'))
        for path in packet_paths:
            packet=read(path)
            require('query_catalog' not in packet,'obsolete query catalog exposed')
            for row in packet['evaluated_candidates']:
                require(('final_route' in row['metrics'])==(arm=='A3'),'cross-arm packet exposure')
                require(row['provenance']['source_kind']=='measured_cache','unexpected fresh EDA')
        prompts=[];worst=[]
        from s2g.cost import Ledger
        pricing=read(BASE/'configs/pricing-deepseek-flash-2026-10-13.json')
        request_paths=sorted((ws/'loops/main/proposals').glob('*/request-*/request.json'))
        for path in request_paths:
            user=read(path)['payload']['messages'][1]['content']
            head,tail=user.split('# Evidence supplied automatically\n',1)
            prompts.append(head+tail.split('# Previous decisions\n',1)[1])
            worst.append(Ledger.worst_case(pricing,len((protocol_v4.SYSTEM+user).encode()),p['provider']['max_tokens'],1))
        outside.append(prompts)
        row={'arm':arm,'design':'kleine32','status':'PASS','compliance':c,'workspace':str(ws),
             'state':loop.state['state'],'fresh_confirmation':'NOT_RUN: search-only offline protocol test',
             'paid_calls':0,'fresh_tool_runs':0,'cache_hits':sum(loop.ws.costs(cid).get('cache_hits',0) for cid in loop.state['candidates']),
             'historical_worst_case_request_reservations_CNY':worst,
             'prompt_files':files_manifest(request_paths),'packet_files':files_manifest(packet_paths)}
        write(folder/'audit.json',row);rows.append(row)
    require(outside[0]==outside[1],'prompts differ outside the supplied evidence')
    result={'schema':'s2g.alu-v4-offline-smoke.v1','status':'PASS','created_at':stamp(),
            'paid_calls':0,'fresh_tool_runs':0,'arm_difference_only_in_packet':True,'runs':rows,
            'live_compliance_gate':'NOT_SATISFIED: random/scripted replies do not establish model compliance'}
    write(root/'audit.json',result);return result


def live_compliance_gate(plan_root, smoke_root):
    """Read-only gate. Offline/scripted smokes cannot unlock a paid primary stage."""
    plan=verify(plan_root);smoke_root=Path(smoke_root)
    run_rows=[]
    for arm in ARMS:
        ws=smoke_root/arm/'workspace';man=read(ws/'loops/main/manifest.json');state=read(ws/'loops/main/state.json')
        require(man['controller_version']==controller.VERSION and man['arm']==arm,'foreign smoke loop')
        require(man['provider'].get('paid') is True and man.get('cost_ledger'),'a paid live smoke is required')
        expected=read(plan['policies']['kleine32']['typed'])
        require(man['policy']==expected,'smoke policy does not match the frozen plan')
        # Identity-only stand-in: no credentials are loaded and no network method exists.
        transport=SimpleNamespace(identity=lambda:man['provider'],live=True)
        loop=controller.Loop(ws,'main',transport);loop.check_identity()
        require(man['protocol']=={'version':protocol_v4.VERSION,'response_schema':protocol_v4.response_schema('typed')},
                'foreign reply protocol')
        c=controller.compliance(state,8,6)
        if state['state'] not in ('FINAL_CONFIRMATION','COMPLETE'):c['status']='INCONCLUSIVE'
        # Re-open measured receipts, rather than trusting counters in state.json alone.
        loop.evaluated_snapshots()
        request_files=sorted((ws/'loops/main/proposals').glob('*/request-*/request.json'))
        require(len(request_files)<=8,'live smoke exceeded its request envelope')
        if len(request_files)!=8:c['status']='INCONCLUSIVE'
        for path in request_files:
            req=read(path)
            if not path.with_name('response.json').is_file():
                c['status']='INCONCLUSIVE';continue
            resp=read(path.with_name('response.json'))
            require(req['transport']==man['provider'],'smoke contains another transport')
            require(req['payload_sha256']==identity(req['payload']),'request identity mismatch')
            require(req['payload']['messages'][0]['content']==protocol_v4.SYSTEM,'foreign system prompt')
            require(req['payload']==provider.build_request(expected['provider'],protocol_v4.SYSTEM,
                        req['payload']['messages'][1]['content']),'request settings differ from the frozen policy')
            require(resp['request_id']==req['request_id'] and not resp['reasoning_content'],'foreign or thinking-enabled response')
            if not resp['error']:
                try: protocol_v4.parse(resp['content'],'typed')
                except GateError: c['status']='FAIL'
        run_rows.append({'arm':arm,'compliance':c,'manifest_sha256':man['manifest_sha256'],
                         'state_sha256':digest(ws/'loops/main/state.json'),
                         'requests':files_manifest(request_files),
                         'responses':files_manifest([p.with_name('response.json') for p in request_files])})
    status='PASS' if all(r['compliance']['status']=='PASS' for r in run_rows) else 'BLOCKED'
    return {'status':status,'primary_eligible':status=='PASS','authorization_granted':False,
            'registration_sha256':plan['registration_sha256'],'runs':run_rows}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=('freeze','verify','offline-smoke','check-live-compliance'))
    p.add_argument('--root',required=True);p.add_argument('--smoke-root');a=p.parse_args()
    if a.command=='freeze':result=freeze(a.root)
    elif a.command=='verify':result={'status':'PASS','registration_sha256':verify(a.root)['registration_sha256'],'paid_calls':0}
    elif a.command=='offline-smoke':result=offline_smoke(a.root)
    else:
        require(a.smoke_root,'--smoke-root is required');result=live_compliance_gate(a.root,a.smoke_root)
    print(json.dumps(result,indent=2))


if __name__=='__main__': main()
