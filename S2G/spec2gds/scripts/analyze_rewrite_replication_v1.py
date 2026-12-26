#!/usr/bin/env python3
"""Audit completed replication and compare fixed choices with synthesis ranking.

Full physical outcomes are used only by this evaluator. The synthesis policy
uses synthesis area/slack alone; it does not prefilter by measured final area.
"""
import argparse
import csv
from pathlib import Path
import sys

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
from s2g.common import digest, files_manifest, read, require, verify_manifest, write
from transfer_physical_rewrites_v1 import checked, sealed


def analyze(root):
    root = Path(root).resolve(); plan = checked(root / 'plan.json'); result = checked(root / 'report.json')
    require(result['plan_sha256'] == plan['report_sha256'], 'report belongs to a different plan')
    require(len(result['rows']) == len(plan['jobs']), 'missing results')
    seen = set(); by_case = {}; seed_rows = []
    for row in result['rows']:
        key = (row['case'], row['seed'], row['name'])
        require(key not in seen, 'duplicate result row'); seen.add(key)
        j = next(j for j in plan['jobs'] if (j['case'], j['seed'], j['name']) == key)
        require(Path(row['run']) == Path(j['workspace']) / 'candidates' / j['cid'] / 'run-000', 'run identity mismatch')
        p = Path(row['run']); ledger = read(p / 'ledger.json')
        verify_manifest(read(p / 'evidence.json')['files'])
        require(ledger['candidate'] == j['cid'], 'ledger candidate mismatch')
        require(row['functional'] == ledger.get('functional', {}).get('status'), 'functional field changed')
        if row['extracted']:
            risk = read(p / 'risk.json')
            require(row['area_um2'] == risk['area_um2'] and row['slack_ns'] == risk['setup_ws'], 'measurement mismatch')
        by_case.setdefault(row['case'], []).append(row)
    fixed = []
    for case, rows in by_case.items():
        d = plan['designs'][case]
        # This choice is made from synthesis evidence only, with no final-area
        # eligibility information. Failure consumes the evaluation, no free fallback.
        base_syn = d['synth_rows']['base']['synth_area_um2']
        eligible = [n for n in d['representatives'] if d['synth_rows'][n]['synth_area_um2'] <= 1.25*base_syn]
        synthesis_pick = sorted(eligible, key=lambda n: (-d['synth_rows'][n]['synth_setup_ws_ns'], n))[0]
        for seed in plan['seeds']:
            group = [r for r in rows if r['seed'] == seed]
            base = next(r for r in group if r['name'] == 'base')
            require(base['legal_result'], 'no qualified baseline for paired comparison')
            feasible = [r for r in group if r['legal_result']]
            best = sorted(feasible, key=lambda r: (-r['slack_ns'], r['name']))[0]
            selected = next(r for r in group if r['name'] == synthesis_pick)
            for r in group:
                expected = (r['slack_ns']-base['slack_ns'])*1000 if r['slack_ns'] is not None else None
                require(expected == r['delta_slack_ps'], 'incorrect paired timing delta')
                if r['area_um2'] is not None:
                    require(r['area_feasible'] == (r['area_um2'] <= 1.25*base['area_um2']), 'incorrect area feasibility')
            seed_rows.append(dict(case=case, seed=seed, synthesis_pick=synthesis_pick,
                synthesis_pick_legal=selected['legal_result'],
                synthesis_pick_delta_ps=selected['delta_slack_ps'] if selected['legal_result'] else None,
                measured_oracle_pick=best['name'], oracle_delta_ps=best['delta_slack_ps'],
                missed_gain_ps=(best['slack_ns']-selected['slack_ns'])*1000 if selected['legal_result'] else None))
        for name in d['representatives']:
            group = sorted([r for r in rows if r['name'] == name], key=lambda r: r['seed'])
            values = [r['delta_slack_ps'] for r in group]
            legal = all(r['legal_result'] for r in group)
            numeric = all(v is not None for v in values)
            fixed.append(dict(case=case, name=name, all_seeds_legal=legal,
                seed_deltas_ps=values, min_delta_ps=min(values) if numeric else None,
                max_delta_ps=max(values) if numeric else None,
                mean_delta_ps=sum(values)/len(values) if numeric else None,
                area_changes_pct=[r['delta_area_pct'] for r in group],
                robust_positive=legal and numeric and min(values)>1,
                robust_negative=legal and numeric and max(values)<-1))
    diversity = []; physical_files = []
    for case, d in plan['designs'].items():
        for name in d['representatives']:
            hashes = {}
            for j in plan['jobs']:
                if j['case'] != case or j['name'] != name: continue
                run = Path(j['workspace']) / 'candidates' / j['cid'] / 'run-000'
                defs = list(run.glob('backend/work/results/*/*/*/6_final.def'))
                require(len(defs) == 1, 'missing or ambiguous final DEF')
                hashes[str(j['seed'])] = digest(defs[0]); physical_files += defs
            diversity.append(dict(case=case, name=name, raw_final_def_sha256_by_seed=hashes,
                                  identical_final_def_across_seeds=len(set(hashes.values())) == 1))
    sealed(root / 'route-diversity.json', dict(schema='s2g.real-rewrite-replication.v1.route-diversity',
        plan_sha256=plan['report_sha256'], rows=diversity, evidence=files_manifest(physical_files),
        interpretation='Identical final DEF means these seeds produced no implementation diversity; repeats establish reproducibility, not robustness to changed physical realizations.'))
    evidence = files_manifest([root / 'plan.json', root / 'report.json', root / 'summary.csv', root / 'route-diversity.json'])
    output = sealed(root / 'analysis.json', dict(schema='s2g.real-rewrite-replication.v1.analysis',
        fixed_candidate_results=fixed, synthesis_policy_vs_physical_oracle=seed_rows,
        primary_B_positive_families=[r['case'] for r in fixed if r['name']=='B' and r['robust_positive']],
        unique_independent_source_families=len(by_case), detailed_route_seeds_per_case=len(plan['seeds']),
        physical_runs=len(result['rows']), circuit_accepted=sum(r['acceptance']=='ACCEPTED' for r in result['rows']),
        variants_with_identical_final_def_across_seeds=sum(r['identical_final_def_across_seeds'] for r in diversity),
        interpretation='finite candidate opportunity and fixed-rewrite replication; no learned generation claim',
        evidence=evidence))
    fields = ['case','seed','synthesis_pick','synthesis_pick_legal','synthesis_pick_delta_ps',
              'measured_oracle_pick','oracle_delta_ps','missed_gain_ps']
    with (root / 'selection.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader(); writer.writerows(seed_rows)
    lines = ['', '## Completed results', '',
             '| Source | Fixed variant | Paired timing change ps (17 / 23 / 47) | Area change % range | All seeds legal |',
             '| --- | --- | ---: | ---: | --- |']
    for row in fixed:
        if row['name'] == 'base': continue
        ds = ' / '.join('N/A' if v is None else f'{v:+.3f}' for v in row['seed_deltas_ps'])
        ars = row['area_changes_pct']; area = f'{min(ars):+.2f} to {max(ars):+.2f}' if all(a is not None for a in ars) else 'N/A'
        lines.append(f"| {row['case']} | {row['name']} | {ds} | {area} | {row['all_seeds_legal']} |")
    lines += ['', 'Positive deltas mean improved setup slack at the same clock and constraints. ',
              'Raw timing deltas remain visible for area-infeasible candidates; they are not legal wins. ',
              'Area cap is +25% versus the same-seed golden. ',
              'Three detailed-router seeds do not establish placement or design-population generality.','',
              f"Final DEF diversity audit: {sum(r['identical_final_def_across_seeds'] for r in diversity)}/{len(diversity)} fixed variants have byte-identical final DEFs across all seeds. ",
              'The executed seed arguments differ, but these repeats produced the same physical implementations. ',
              'They establish repeatability under this contract, not stability across perturbed physical realizations. ',
              'See [route-diversity.json](route-diversity.json) for file-bound hashes.','',
              f"Circuit-accepted physical runs: {output['circuit_accepted']}/{output['physical_runs']}. ",
              'Full measurements: [summary.csv](summary.csv). Synthesis-only decisions and full-library physical oracle: ',
              '[selection.csv](selection.csv). Identity-checked analysis: [analysis.json](analysis.json).','',
              'The oracle evaluates the full measured finite space; it is not an online prediction or a free selection policy.','']
    record = root / 'README.md'; current = record.read_text()
    current = current.split('\n## Completed results')[0]
    current = current.replace('Status: physical batch running; no model or paid calls.', 'Status: physical batch complete; no model or paid calls.')
    record.write_text(current.rstrip()+'\n'+'\n'.join(lines))
    return output


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root', required=True)
    a=p.parse_args();result=analyze(a.root)
    for r in result['fixed_candidate_results']:
        print(r['case'], r['name'], r['seed_deltas_ps'], 'legal',r['all_seeds_legal'], 'robust+',r['robust_positive'])
    print('receipt',result['report_sha256'])
