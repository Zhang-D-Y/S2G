#!/usr/bin/env python3
"""Freeze/audit the C0 v3 pilot; live collection is a separate, explicitly gated action."""
import argparse
import copy
import json
import random
import shutil
import statistics
import sys
from pathlib import Path
from types import SimpleNamespace

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
from s2g import alu, controller_v3 as controller, cost, provider, workspace
from s2g.common import digest, files_manifest, identity, read, require, stamp, tree_files, verify_manifest, write
from freeze_alu_hybrid import build_policy
from report_routed_alu import percentile

CURRENT = BASE / 'runs/alu-routed-landscape-current-v1'
INDEX = CURRENT / 'analysis/cache-index.json'
SCHEMA = 's2g.alu-registration.v3'


def policy(design, mode='typed', n=8):
    example = {'riscv32': 'riscv_alu32', 'kleine32': 'kleine_alu32'}[design]
    ir = read(BASE / 'examples' / example / 'alu_ir.json')
    p = build_policy(ir, read(BASE / 'configs/alu-actions-v1.json'), n, mode)
    p.update(controller_version='s2g.controller.v3', policy_version=f'alu-v3-C0-{design}-{mode}-n{n}',
             evaluation_cache={'index': str(INDEX), 'design': design})
    p['budget'].update(physical_evaluations=n+3, wall_s=21600)
    p['feedback'].update(packet_chars=28000, recent_attempts=n, recent_attempt_chars=6000)
    p['experiment']['goal_text'] += (' This is a development pilot of recovering synthesis-timing-rejected but '
        'routed-accepted opportunities. All evaluated candidates remain available as typed parents; '
        'search promotion stays synthesis-based. Search observations may be reused from exact measured '
        'runs and are labeled with origin; final winner and golden require fresh confirmation.')
    return p


def fresh_workspace(path, design, n):
    inputs = CURRENT / 'inputs' / design
    ctx = read(inputs / 'context.json');ctx.update(candidate_budget=n+1, tool_run_budget=2*n+8)
    write(path.parent / 'context.json', ctx)
    workspace.init(path, inputs/'spec.json', inputs/'reference.v', inputs/'tb.v', inputs/'constraints.sdc',
                   path.parent/'context.json', inputs/'review.json')


def freeze(root):
    root = Path(root).resolve()
    require(root.is_relative_to(BASE.parent) and not root.exists(), 'registration root must be new and under S2G')
    root.mkdir(parents=True)
    pricing_path = BASE/'configs/pricing-deepseek-flash-2026-10-13.json'
    pricing = read(pricing_path)
    cost.create(root/'cost_ledger.json', 10.0, pricing)
    outputs, plans, policies = [], [], {}
    for design in ('riscv32', 'kleine32'):
        policies[design] = {}
        for mode in ('typed', 'hybrid'):
            path = root/design/f'policy-{mode}-n8.json';write(path,policy(design,mode))
            policies[design][mode] = str(path);outputs.append(path)
    order_rng=random.Random(20261015)
    for repeat in range(1,7):
        design_order=['riscv32','kleine32'];order_rng.shuffle(design_order)
        for design in design_order:
            arm_order=['A2','A3'];order_rng.shuffle(arm_order)
            for arm in arm_order:
                rid=f'{design}-{arm}-r{repeat}';ws=root/'primary'/rid/'workspace'
                fresh_workspace(ws,design,8)
                p=read(policies[design]['typed'])
                transport=SimpleNamespace(identity=lambda p=p:provider.live_identity(p['provider']))
                controller.init(ws,'main',arm,policies[design]['typed'],transport,cost_ledger=root/'cost_ledger.json')
                plans.append({'run':rid,'design':design,'arm':arm,'repeat':repeat,'workspace':str(ws),
                              'policy':policies[design]['typed']})
                outputs += [ws/'freeze.json',ws/'loops/main/manifest.json']
                print('Frozen',rid,flush=True)
    sources=[Path(__file__),BASE/'scripts/smoke_alu_v3.py',BASE/'tests/test_v3.py',
             BASE/'scripts/freeze_alu_hybrid.py',BASE/'scripts/report_routed_alu.py',
             BASE/'scripts/route_alu_landscape.py',INDEX,INDEX.parent/'report.json',
             INDEX.parent/'routed-projections.json',INDEX.parent/'landscape-summary.json',pricing_path]
    sources += tree_files(BASE/'s2g')
    sources += [BASE/'configs/alu-actions-v1.json']+[BASE/'examples'/e/'alu_ir.json' for e in ('riscv_alu32','kleine_alu32')]
    for path in tree_files(BASE/'s2g'):
        dest=root/'code_snapshot/s2g'/path.relative_to(BASE/'s2g');dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,dest)
    for path in sources:
        if path.is_relative_to(BASE/'scripts') or path.is_relative_to(BASE/'tests'):
            dest=root/'code_snapshot'/path.relative_to(BASE);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,dest)
    outputs += tree_files(root/'code_snapshot')
    man={'schema':SCHEMA,'created_at':stamp(),'contract':'C0: unchanged SDC, floorplan, corner and seed',
         'status':'OFFLINE_FROZEN; paid collection NOT authorized','paid_calls':0,'runs':plans,'policies':policies,
         'primary':{'mode':'typed','proposals':8,'runs_per_arm_per_design':6,'arms':['A2','A3'],
                    'metric':'per-run freshly confirmed routed area gain over raw golden',
                    'question':'Does physical feedback improve discovery of routed-better configurations rejected by synthesis timing?',
                    'mechanism':['negative synthesis slack AND routed accepted AND area gain >=0.5% AND changed fingerprint',
                                 'final selected candidate satisfies that conjunction','distinct typed configurations per run'],
                    'comparisons':['A3 minus A2 mean gain separately per design',
                                   'each arm vs fixed-seed independent sampling mean and midrank percentile',
                                   'fraction of the measured finite-library optimum gain'],
                    'missing':'unconfirmed/missing outcomes are null; retain every scheduled run and report coverage; no successful-only claim',
                    'interpretation':'small development pilot; imprecise or null differences do not establish equivalence'},
         'secondary':{'hybrid':'policy frozen for secondary work; NOT in the 24-run paid request envelope',
                      'metrics':['repair edits','routed timing','tool and model cost','validity','duplicate rate']},
         'controls':{'source':str(INDEX.parent/'routed-projections.json'),'budget':8,'seeds':[100000,109999],
                     'kind':'exact lookups for 10000 fixed seeds, an empirical reference distribution, not the random-search population',
                     'scope':'same typed generator, common synthesis incumbent, routed-pool selector, no free normalization',
                     'walk_caveat':'one edit vs 1..4 edits; differences cannot isolate the incumbent rule alone'},
         'execution_order':{'seed':20261015,'kind':'design and arm order shuffled within repeat blocks',
                            'repeat_index':'independent provider draws, not paired or provider-seeded replicates'},
         'budget':{'runs':24,'requests_per_run':16,'request_ceiling':384,'currency':'CNY','currency_ceiling':10.0,
                   'pricing':pricing,'pricing_status':'historical development snapshot; refresh and balance preflight required before authorization',
                   'historical_estimate_only':384*.013,
                   'output_only_upper_bound':384*8192*pricing['output']/pricing['per_tokens'],
                   'note':'currency ceiling takes precedence; 384 maximal-length outputs alone exceed CNY10; completing all runs is not guaranteed'},
         'isolation':'only submitted candidates enter prompt/query history; source cache rows never go to the proposer',
         'sources':files_manifest(sources),'outputs':files_manifest(outputs)}
    man['registration_sha256']=identity(man);write(root/'registration.json',man)
    return {'registration_sha256':man['registration_sha256'],'runs':len(plans),'paid_calls':0}


def verify(root):
    man=read(Path(root)/'registration.json')
    require(man['schema']==SCHEMA and identity({k:v for k,v in man.items() if k!='registration_sha256'})==man['registration_sha256'],
            'v3 registration changed')
    verify_manifest(man['sources']);verify_manifest(man['outputs'])
    return man


def score(root):
    man=verify(root);rows=[]
    optima=read(INDEX.parent/'landscape-summary.json')
    controls=read(INDEX.parent/'routed-projections.json')
    for r in man['runs']:
        f=Path(r['workspace'])/'loops/main/summary.json';s=read(f) if f.exists() else None
        final=(s or {}).get('final') or {};gain=final.get('confirmed_routed_gain_rel')
        if final.get('unmet_requirements') or final.get('label') not in ('ACCEPTED_IMPLEMENTATION','ORIGINAL_RETAINED'):
            gain=None
        row={**{k:r[k] for k in ('run','design','arm','repeat')},'gain':gain,'label':final.get('label'),
             'mechanism':(s or {}).get('mechanism')}
        if gain is not None:
            row['random_percentile']=percentile(CURRENT,r['design'],8,'random_independent_sampling',gain)
            # Summary field names are resolved explicitly from the frozen table.
            b=optima[r['design']];best=b['best_measured_gain_rel']
            row['fraction_of_library_optimum_gain']=gain/best if best else None
        rows.append(row)
    groups={}
    for d in ('riscv32','kleine32'):
        groups[d]={}
        ref=controls[d]['8']['random_independent_sampling']['routed_gain_rel']
        known_ref=[x for x in ref if x is not None]
        ref_mean=statistics.mean(known_ref) if len(known_ref)==len(ref) and ref else None
        groups[d]['independent_sampling']={'fixed_seed_runs':len(ref),'known':len(known_ref),
                                            'mean_gain':ref_mean,'kind':'fixed-seed empirical reference'}
        for a in ('A2','A3'):
            subset=[x for x in rows if x['design']==d and x['arm']==a];known=[x['gain'] for x in subset if x['gain'] is not None]
            groups[d][a]={'scheduled':len(subset),'known':len(known),'unknown':len(subset)-len(known),
                          'complete_mean_gain':statistics.mean(known) if len(known)==len(subset) else None,
                          'observed_mean_gain':statistics.mean(known) if known else None}
            mean=groups[d][a]['complete_mean_gain']
            groups[d][a]['complete_mean_minus_independent_sampling']=mean-ref_mean if mean is not None and ref_mean is not None else None
        aa=groups[d]
        aa['complete_mean_A3_minus_A2']=aa['A3']['complete_mean_gain']-aa['A2']['complete_mean_gain'] \
            if all(aa[a]['complete_mean_gain'] is not None for a in ('A2','A3')) else None
    return {'schema':'s2g.alu-v3-score.v1','registration_sha256':man['registration_sha256'],'runs':rows,'groups':groups}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=('freeze','verify','score'))
    p.add_argument('--root',required=True);a=p.parse_args()
    if a.command=='freeze':out=freeze(a.root)
    elif a.command=='verify':out={'status':'PASS','registration_sha256':verify(a.root)['registration_sha256'],'paid_calls':0}
    else:out=score(a.root)
    print(json.dumps(out,indent=2))


if __name__=='__main__':main()
