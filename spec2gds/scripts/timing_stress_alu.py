#!/usr/bin/env python3
"""Offline timing-stress pilot for the ALU landscapes (no model calls).

prepare: for every period in configs/alu-timing-stress-contracts-v1.json and both designs, a seeded
         sample (golden, C0 routed optimum, C0 synthesis-rule best, configurations promotable at that
         period, negative-slack configurations) in new workspaces whose SDC differs from C0 only in
         the virtual-clock period. Repeat workspaces check repeatability.
run    : delegated to stress_alu_landscape.run (bounded parallel production flows; resumable).
report : synthesis invariance check, routed outcomes and repair cost vs C0, and the predeclared
         per-design selection. Existing roots and scripts stay read-only.
"""
import argparse
import json
import random
import shutil
import statistics
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / 'scripts'))
import route_alu_landscape as R  # noqa: E402
import stress_alu_landscape as S  # noqa: E402
from s2g import workspace  # noqa: E402
from s2g.common import digest, files_manifest, identity, read, require, stamp, tree_files, write  # noqa: E402

SCHEMA = 's2g.alu-timing-stress-pilot.v1'
CURRENT_INPUTS = BASE / 'runs/alu-routed-landscape-current-v1/inputs'


def tag(p):
    return 'P' + f'{p:.3f}'.rstrip('0').rstrip('.').replace('.', 'p')


def shifted_promotable(row, golden, shift):
    if row['setup_ws_ns'] is None:
        return False
    return S.promotable(dict(row, setup_ws_ns=row['setup_ws_ns'] - shift), golden)


def sdc_for(c0_text, period, ref):
    old = f'create_clock -name virtual_io -period {ref}'
    require(c0_text.count(old) == 1, 'unexpected C0 SDC clock definition')
    return (f'# timing-stress pilot: virtual-clock period {period} ns (C0 {ref} ns); everything else unchanged\n'
            + c0_text.replace(old, f'create_clock -name virtual_io -period {period}'))


def prepare(root, contracts_path):
    root = Path(root).resolve()
    require(root.is_relative_to(BASE.parents[0]) and not root.exists(), 'root must be new and under S2G')
    cfg = read(contracts_path)
    require(cfg.get('schema') == 's2g.alu-timing-stress-contracts.v1', 'unknown contracts schema')
    ref, spec_s = cfg['reference_period_ns'], cfg['sample']
    tables = S.current_tables()
    root.mkdir(parents=True)
    rng = random.Random(spec_s['seed'])
    jobs, sample, sources = [], {}, [S.CURRENT / 'results.json', Path(contracts_path)]
    for design, src_name in S.DESIGNS.items():
        tab, src = tables[design], BASE / 'runs' / src_name
        index, old = read(src / 'index.json'), src / 'workspace'
        golden = tab[R.GOLD_KEY]
        _, _, named = S.choose_sample(tab, {'promotable_random': 0, 'negative_synthesis_slack_random': 0}, random.Random(0))
        base_ctx = read(old / 'frozen/context.json')
        c0_sdc = (CURRENT_INPUTS / design / 'constraints.sdc').read_text()
        require(digest(CURRENT_INPUTS / design / 'constraints.sdc') == digest(old / 'frozen/constraints.sdc'), 'C0 SDC mismatch')
        sources += [CURRENT_INPUTS / design / 'constraints.sdc']
        sample[design] = {}
        for period in cfg['periods_ns']:
            shift = round(ref - period, 9)
            full_prom = sorted(k for k in tab if k != R.GOLD_KEY and shifted_promotable(tab[k], golden, shift))
            require(len(full_prom) >= 20, f'{design} at {period} ns has only {len(full_prom)} promotable configurations')
            keys = list(dict.fromkeys([R.GOLD_KEY, named['routed_optimum_C0'], named['synthesis_rule_best_C0']]))
            pool = [k for k in full_prom if k not in keys]
            drawn = sorted(rng.sample(pool, spec_s['promotable_random']))
            neg = sorted(k for k in tab if k != R.GOLD_KEY and k not in keys and tab[k]['setup_ws_ns'] is not None
                         and tab[k]['setup_ws_ns'] - shift < 0)
            keys += drawn + sorted(rng.sample(neg, spec_s['negative_synthesis_slack_random']))
            require(len(set(keys)) == len(keys), 'duplicate sample keys')
            repeats = [R.GOLD_KEY, drawn[0]]
            sample[design][str(period)] = {'keys': keys, 'repeats': repeats, 'full_promotable': len(full_prom),
                                           'roles': {R.GOLD_KEY: 'golden', named['routed_optimum_C0']: 'routed_optimum_C0',
                                                     named['synthesis_rule_best_C0']: 'synthesis_rule_best_C0'}}
            inp = root / tag(period) / design / 'inputs'
            inp.mkdir(parents=True)
            for fn in ('spec.json', 'reference.v', 'tb.v', 'review.json'):
                shutil.copyfile(old / 'frozen' / fn, inp / fn)
                sources.append(old / 'frozen' / fn)
            (inp / 'constraints.sdc').write_text(sdc_for(c0_sdc, period, ref))
            for group, gkeys in (('main', keys), ('repeat', repeats)):
                d = root / tag(period) / design / group
                write(d / 'context.json', dict(base_ctx, candidate_budget=len(gkeys), tool_run_budget=len(gkeys)))
                ws = d / 'workspace'
                workspace.init(ws, inp / 'spec.json', inp / 'reference.v', inp / 'tb.v', inp / 'constraints.sdc',
                               d / 'context.json', inp / 'review.json')
                entries = {}
                for k in gkeys:
                    cid = index[k]['candidate']
                    path = old / 'candidates' / cid / 'rtl.v'
                    require(digest(path) == tab[k]['rtl_sha256'], 'source RTL changed: ' + k)
                    entries[k] = {'rtl': str(path), 'rtl_sha256': tab[k]['rtl_sha256'], 'config': index[k].get('config')}
                    sources.append(path)
                cids = R.bulk_import_new(ws, [(k, entries[k]) for k in gkeys])
                jobs += [{'id': f'{tag(period)}:{design}:{group}:{k}', 'period': period, 'design': design, 'group': group,
                          'key': k, 'workspace': str(ws), 'candidate': cids[k]} for k in gkeys]
    write(root / 'sample.json', sample)
    write(root / 'jobs.json', jobs)
    man = {'schema': SCHEMA, 'created_at': stamp(), 'model_calls': 0, 'contracts': cfg,
           'contracts_sha256': digest(contracts_path), 'source_files': files_manifest(sorted(set(sources))),
           'runtime_code': files_manifest(tree_files(BASE / 's2g') + [Path(__file__), Path(S.__file__), Path(R.__file__)]),
           'prepared': files_manifest([root / 'sample.json', root / 'jobs.json']), 'jobs': len(jobs),
           'workers_cap': 30, 'cores_per_worker': 4, 'min_free_gib': 40}
    man['manifest_sha256'] = identity(man)
    write(root / 'manifest.json', man)
    return {'root': str(root), 'jobs': len(jobs),
            'sample': {d: {p: len(v['keys']) for p, v in s.items()} for d, s in sample.items()}}


def report(root):
    root = Path(root).resolve()
    man = S.verify(root)
    cfg, sample, rows, cur = man['contracts'], read(root / 'sample.json'), read(root / 'results.json'), S.current_tables()
    ref = cfg['reference_period_ns']
    out = {'schema': 's2g.alu-timing-stress-report.v1', 'generated_at': stamp(), 'model_calls': 0,
           'manifest_sha256': man['manifest_sha256'], 'designs': {}}
    for design, per in sample.items():
        tab, golden0 = cur[design], cur[design][R.GOLD_KEY]
        res = {}
        for period in cfg['periods_ns']:
            s, shift = per[str(period)], round(ref - period, 9)
            got = {k: rows.get(f'{tag(period)}:{design}:main:{k}') for k in s['keys']}
            reps = {k: rows.get(f'{tag(period)}:{design}:repeat:{k}') for k in s['repeats']}
            known = {k: r for k, r in got.items() if r and r['routed']['outcome_known']}
            invariance = [k for k, r in got.items() if r and r['area_um2'] is not None and not (
                r['area_um2'] == tab[k]['area_um2'] and r['fingerprint'] == tab[k]['fingerprint']
                and abs(r['setup_ws_ns'] - (tab[k]['setup_ws_ns'] - shift)) <= 1e-6)]
            prom = [k for k in s['keys'] if k != R.GOLD_KEY and shifted_promotable(tab[k], golden0, shift)]
            rej = [k for k in prom if k in known and known[k]['routed']['acceptance'] != 'ACCEPTED']
            setup_fail = [k for k in rej if 'setup' in S._failed_gates(known[k]['routed'])]
            g = known.get(R.GOLD_KEY)
            acc = {k: r for k, r in known.items() if r['routed']['acceptance'] == 'ACCEPTED'}
            best = min(acc, key=lambda k: (acc[k]['routed']['area_um2'], k)) if acc else None
            pairs = [(cur[design][k]['routed'], r['routed']) for k, r in known.items()]
            edits = [b['repair_net_edits'] - a['repair_net_edits'] for a, b in pairs
                     if a['repair_net_edits'] is not None and b['repair_net_edits'] is not None]
            areas = [(b['area_um2'] - a['area_um2']) / a['area_um2'] for a, b in pairs if a['area_um2'] and b['area_um2']]
            res[str(period)] = {
                'jobs': len(got), 'known': len(known), 'unknown': sorted(k for k in got if k not in known),
                'synthesis_invariance_violations': invariance, 'full_promotable': s['full_promotable'],
                'golden': None if not g else {x: g['routed'][x] for x in ('acceptance', 'area_um2', 'setup_ws_ns', 'repair_net_edits', 'parasitics')}
                | {'failed_gates': S._failed_gates(g['routed'])},
                'promotable_sampled': len(prom), 'promotable_rejected': len(rej),
                'promotable_rejection_rate': round(len(rej) / len(prom), 4) if prom else None,
                'promotable_setup_failures': len(setup_fail),
                'rejected_causes': {k: S._failed_gates(r['routed']) for k, r in known.items() if r['routed']['acceptance'] != 'ACCEPTED'},
                'median_repair_edit_change_vs_C0': statistics.median(edits) if edits else None,
                'median_routed_area_change_vs_C0': round(statistics.median(areas), 6) if areas else None,
                'best_accepted': None if not best else {'key': best, 'area_um2': acc[best]['routed']['area_um2'],
                                                        'synthesis_promotable': best in prom,
                                                        'gain_vs_golden': round((g['routed']['area_um2'] - acc[best]['routed']['area_um2'])
                                                                                / g['routed']['area_um2'], 6) if g else None},
                'repeats_match': {k: bool(reps[k] and got.get(k) and reps[k]['decision_signature'] == got[k]['decision_signature'])
                                  for k in s['repeats']},
                'rows': {k: {'role': s['roles'].get(k, 'promotable' if k in prom else 'negative_synthesis_slack'),
                             'C0': {x: tab[k]['routed'][x] for x in ('acceptance', 'area_um2', 'setup_ws_ns', 'repair_net_edits')},
                             'stressed': None if not r else {x: r['routed'][x] for x in ('acceptance', 'area_um2', 'setup_ws_ns', 'repair_net_edits')}
                             | {'failed_gates': S._failed_gates(r['routed'])}} for k, r in got.items()}}
            v = res[str(period)]
            v['conditions'] = {
                'synthesis_invariance': not invariance,
                'golden_accepted_extracted': bool(g) and g['routed']['acceptance'] == 'ACCEPTED' and g['routed']['parasitics'] == 'detailed_route_extraction',
                'enough_promotable': s['full_promotable'] >= 20,
                'repeats_exact': all(v['repeats_match'].values()),
                'no_unknown_outcomes': not v['unknown'],
                'promotable_rejection_in_range': v['promotable_rejection_rate'] is not None and 0.15 <= v['promotable_rejection_rate'] <= 0.60}
            v['qualifies'] = all(v['conditions'].values())
        chosen = next((p for p in cfg['selection_rule']['order'] if res[str(p)]['qualifies']), None)
        out['designs'][design] = {'periods': res, 'chosen_period_ns': chosen,
                                  'note': None if chosen else 'no period satisfies the predeclared rule'}
    write(root / 'report.json', out)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('command', choices=('prepare', 'run', 'report'))
    ap.add_argument('--root', required=True)
    ap.add_argument('--contracts', default=str(BASE / 'configs/alu-timing-stress-contracts-v1.json'))
    ap.add_argument('--workers', type=int, default=30)
    a = ap.parse_args()
    if a.command == 'prepare':
        r = prepare(a.root, a.contracts)
    elif a.command == 'run':
        r = S.run(a.root, a.workers)
    else:
        r = report(a.root)
        r = {d: {'chosen_period_ns': v['chosen_period_ns'],
                 'periods': {p: {'qualifies': x['qualifies'], 'conditions': x['conditions']} for p, x in v['periods'].items()}}
             for d, v in r['designs'].items()}
    print(json.dumps(r, indent=2))


if __name__ == '__main__':
    main()
