#!/usr/bin/env python3
"""Audit existing ALU evidence, replay timing choices and record shadow predictions.

No driver changes, model transport, EDA invocation or training. Outputs must be new.
"""
import argparse
from collections import Counter
import csv
from dataclasses import asdict
import json
from pathlib import Path
import shutil
import statistics
import sys

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
from s2g import prediction_shadow_v1 as shadow, timing_replay_v1 as timing
from s2g.common import digest, files_manifest, identity, read, require, stamp, verify_manifest, write


def signed_identity(obj, name):
    require(obj.get(name) == identity({k: v for k, v in obj.items() if k != name}),
            'signed identity mismatch: ' + name)


def metric(evidence, name):
    m = evidence.get('metrics', {}).get(name, {})
    return m.get('value') if m.get('status') == 'VALID' else None


def audit_landscape(root):
    """Recheck scalar evidence and proof statuses; do not rehash GDS or re-run proofs."""
    root = Path(root).resolve()
    man, report = read(root/'manifest.json'), read(root/'analysis/report.json')
    signed_identity(man, 'manifest_sha256');signed_identity(report, 'report_sha256')
    require(report['source_manifest_sha256'] == man['manifest_sha256'], 'report/manifest mismatch')
    for name in ('source_files', 'runtime_code', 'prepared_inputs'):
        verify_manifest(man[name])
    verify_manifest(report['outputs']);verify_manifest(report['analysis_code'])
    cache = read(root/'analysis/cache-index.json')
    jobs = [j for j in read(root/'jobs.json') if j['phase'] == 'full']
    require(len({j['id'] for j in jobs}) == len(jobs), 'duplicate full job')
    with (root/'analysis/landscape.csv').open() as stream:
        csv_rows = list(csv.DictReader(stream))
    scalar = {(r['design'], r['config']): r for r in csv_rows}
    require(len(scalar) == len(csv_rows) == len(jobs), 'CSV job coverage differs')
    public, outcomes, contracts, receipts = {}, {}, {}, []
    for design, index in cache.items():
        require(index['contract_key'] == identity(index['contract']), 'contract key mismatch')
        workspace = root/'full'/design/'workspace'
        freeze = read(workspace/'freeze.json')
        for name in ('spec.json', 'context.json', 'constraints.sdc'):
            path = workspace/'frozen'/name
            require(freeze['files'].get(str(path)) == digest(path), 'frozen task changed: ' + name)
        contracts[design] = {'contract_sha256': index['contract_key'],
            'sdc_sha256': digest(workspace/'frozen/constraints.sdc'),
            'context': index['contract']['context_without_budgets'],
            'freeze_sha256': digest(workspace/'freeze.json'),
            'sdc_path': str(workspace/'frozen/constraints.sdc')}
        public[design], outcomes[design] = [], {}
        for job in (j for j in jobs if j['design'] == design):
            require(Path(job['workspace']).resolve() == workspace, 'foreign workspace')
            key, rtl_sha = job['key'], job['rtl_sha256']
            cached = index['entries'][rtl_sha]
            require(cached['config_key'] == key, 'cache/job configuration mismatch')
            row = cached['row'];folder = workspace/'candidates'/job['candidate']
            rec = read(folder/'record.json');run = folder/row['run']
            require(rec['status'] in ('EVALUATED', 'FAILED') and rec['last_run'] == row['run'],
                    'nonterminal or changed candidate')
            require(rec['rtl_hash'] == rtl_sha == digest(folder/'rtl.v'), 'candidate RTL changed')
            require(digest(run/'evidence.json') == row['evidence_sha256'], 'run evidence changed')
            evidence = read(run/'evidence.json')
            names = ('ledger.json', 'risk.json', 'acceptance.json', 'synthesis_evidence.json')
            checked = {}
            for name in names:
                path = run/name
                require(evidence['files'].get(str(path)) == digest(path), 'scalar evidence changed: ' + name)
                checked[str(path)] = digest(path)
            led, risk, acceptance, synth = (read(run/name) for name in names)
            require(led['freeze_hash'] == digest(workspace/'freeze.json'), 'run/freeze mismatch')
            require(led['status'] == row['status'] and led['functional']['status'] == row['functional'] == 'PASS'
                    and led['synthesis']['mapped_proof'] == row['mapped_proof'] == 'PASS', 'proof/status mismatch')
            require(led['synthesis']['netlist_sha256'] == row['mapped_netlist_sha256'], 'netlist identity mismatch')
            require(synth['structure']['fingerprint'] == row['fingerprint'], 'structure identity mismatch')
            for field, metric_name in (('area_um2', 'mapped_area'), ('setup_ws_ns', 'setup_ws'),
                                       ('logic_depth', 'logic_depth'), ('cells', 'cell_count')):
                require(row[field] == metric(synth, metric_name), 'synthesis value mismatch: ' + field)
            physical = row['routed']
            require(acceptance['status'] == physical['acceptance'] and acceptance['gates'] == physical['gates']
                    and risk['area_um2'] == physical['area_um2'] and risk['setup_ws'] == physical['setup_ws_ns']
                    and risk['parasitics']['provenance'] == physical['parasitics'], 'routed scalar mismatch')
            require(not physical['outcome_known'] or led['status'] == 'COMPLETE' and not physical['timed_out'],
                    'known outcome contradicts execution status')
            exported = scalar[(design, key)]
            expected = {'rtl_sha256': rtl_sha, 'synth_area_um2': row['area_um2'],
                'synth_setup_ws_ns': row['setup_ws_ns'], 'routed_status': led['status'],
                'acceptance': acceptance['status'], 'routed_area_um2': risk['area_um2'],
                'routed_setup_ws_ns': risk['setup_ws'], 'repair_net_edits': physical['repair_net_edits'],
                'outcome_known': physical['outcome_known']}
            for field, value in expected.items():
                actual = exported[field]
                require(actual == '' if value is None else
                        float(actual) == value if type(value) in (float, int) else actual == str(value),
                        'CSV/raw scalar mismatch: ' + field)
            cid = design + ':' + key
            candidate = timing.Candidate(cid, design, rtl_sha, rec.get('parent'),
                json.dumps(row['config'], sort_keys=True), index['contract_key'],
                contracts[design]['sdc_sha256'], digest(run/'synthesis_evidence.json'),
                row['mapped_netlist_sha256'], row['area_um2'], row['setup_ws_ns'], row['logic_depth'], row['cells'])
            public[design].append(candidate)
            outcomes[design][cid] = timing.Outcome(physical['outcome_known'], acceptance['status'],
                risk['area_um2'], risk['setup_ws'], physical['parasitics'])
            receipts.append({'candidate_id': cid, 'evidence_sha256': row['evidence_sha256'], 'files': checked,
                             'mapped_netlist_sha256': row['mapped_netlist_sha256']})
    require(set(scalar) == {(d, c.candidate_id.split(':', 1)[1]) for d, cs in public.items() for c in cs},
            'unexpected CSV rows')
    return public, outcomes, contracts, {'schema': 's2g.timing-source-audit.v1',
        'source_manifest_sha256': man['manifest_sha256'], 'source_report_sha256': report['report_sha256'],
        'source_csv_sha256': digest(root/'analysis/landscape.csv'), 'full_jobs_verified': len(receipts),
        'counts': {d: dict(Counter(o.acceptance for o in os.values())) for d, os in outcomes.items()},
        'known_outcomes': sum(o.known for os in outcomes.values() for o in os.values()),
        'verification_scope': 'current hash-bound scalar files, retained proof statuses and RTL bindings; '
                              'no new proofs and no full GDS/SPEF rehash', 'receipts': receipts}


def shadow_summary(candidates, outcomes, records):
    """Post-hoc evaluator-only diagnostics, never policy inputs."""
    errors = {'area_um2': [], 'setup_ws_ns': []}
    for c in candidates:
        actual = outcomes[c.candidate_id]
        if not actual.known:
            continue
        for field in errors:
            prediction = records[c.candidate_id]['predictions'][field]['value']
            value = getattr(actual, field)
            if prediction is not None and value is not None:
                errors[field].append(abs(prediction - value))
    return {field: {'n': len(values), 'mae': statistics.mean(values) if values else None}
            for field, values in errors.items()}


def build(landscape, output, *, seeds=32, budgets=(1, 2, 4, 8), ratios=(1., .9)):
    root, source = Path(output).resolve(), Path(landscape).resolve()
    require(root.is_relative_to(BASE.parent) and not root.exists(), 'output must be new and under S2G')
    require(type(seeds) is int and 1 <= seeds <= 10000, 'seed count must be 1..10000')
    require(budgets and all(type(n) is int and n > 0 for n in budgets), 'invalid replay budgets')
    require(ratios and all(timing.finite(r) and 0 < r <= 1 for r in ratios), 'invalid area ratios')
    root.mkdir(parents=True)
    code = files_manifest([Path(__file__), BASE/'s2g/timing_replay_v1.py',
                           BASE/'s2g/prediction_shadow_v1.py', BASE/'s2g/common.py'])
    write(root/'replay-policy.json', {'version': timing.VERSION, 'created_at': stamp(), 'code': code,
        'budgets': list(budgets), 'ratios': list(ratios), 'seeds': list(range(100000, 100000 + seeds)),
        'objective': 'maximize measured worst setup slack under final area and complete acceptance gates',
        'synthesis_selector': 'descending synthesis slack, synthesis area <= ratio * golden synthesis area',
        'actual_area_cap': 'ratio * known golden routed area; baseline measurement counted separately',
        'information': 'all candidate syntheses known upfront; only visited backend labels are revealed',
        'tie_breaking': 'policy: candidate id; final selector: golden then visit order',
        'scope': 'development reanalysis after inspecting these landscapes; not a preregistered held-out study',
        'controller_changes': False, 'actual_new_eda_runs': 0, 'model_calls': 0})
    candidates, outcomes, contracts, audit = audit_landscape(source)
    write(root/'source-audit.json', audit)
    export = root/'evidence';export.mkdir()
    for original, target in (('analysis/landscape.csv', 'landscape.csv'),
                             ('analysis/report.json', 'source-report.json'),
                             ('analysis/landscape-summary.json', 'source-summary.json'),
                             ('manifest.json', 'source-manifest.json'), ('determinism.json', 'determinism.json')):
        shutil.copyfile(source/original, export/target)
    model = shadow.model_spec(model_id='synthesis-identity-control', version='1',
        artifact_sha256=digest(BASE/'s2g/prediction_shadow_v1.py'), training_manifest_sha256=None)
    write(root/'shadow-model.json', model)
    runs, summaries, public_rows = [], [], []
    for design, cs in candidates.items():
        contract = contracts[design]
        contract_out = export/'contracts'/design
        write(contract_out/'context.json', contract['context'])
        shutil.copyfile(contract['sdc_path'], contract_out/'constraints.sdc')
        write(contract_out/'identity.json', {k: v for k, v in contract.items() if k not in ('context', 'sdc_path')})
        public_rows.extend(c.public() for c in cs)
        recorded = {c.candidate_id: shadow.record(root/'predictions'/design, c, model,
                    shadow.synthesis_identity, observation_id='offline-candidate-snapshot') for c in cs}
        gold = next(c for c in cs if c.candidate_id.endswith(':__golden__'))
        gold_out = outcomes[design][gold.candidate_id]
        for ratio in ratios:
            for dedup in (False, True):
                for budget in budgets:
                    for policy in (timing.synthesis_slack, timing.independent_sampling):
                        trials = []
                        for seed in range(100000, 100000 + (seeds if policy == timing.independent_sampling else 1)):
                            result = timing.replay(cs, outcomes[design], golden_id=gold.candidate_id,
                                policy=policy, budget=budget, area_cap_um2=ratio*gold_out.area_um2,
                                synth_area_cap_um2=ratio*gold.synth_area_um2, seed=seed, dedup=dedup)
                            result.update(design=design, area_ratio=ratio)
                            trials.append(result);runs.append(result)
                        known_regrets = [r['regret_ns'] for r in trials if r['regret_ns'] is not None]
                        summaries.append({'design': design, 'area_ratio': ratio, 'budget': budget,
                            'dedup': dedup, 'strategy': policy.__name__, 'trials': len(trials),
                            'feasible_trials': sum(r['status'] == 'FEASIBLE' for r in trials),
                            'known_regrets': len(known_regrets),
                            'mean_regret_ns': statistics.mean(known_regrets) if known_regrets else None,
                            'first_selected': trials[0]['trace'][0]['selected'] if trials[0]['trace'] else None,
                            'first_trial_slack_ns': trials[0]['known_best_slack_ns'],
                            'oracle_slack_ns': trials[0]['oracle_best_slack_ns'],
                            'ranking_regret_ns': trials[0]['ranking_regret_within_synthesis_screen_ns'],
                            'area_screening_gap_ns': trials[0]['synthesis_area_screening_gap_ns']})
        write(root/'shadow-diagnostics'/f'{design}.json', {
            'model_kind': 'untrained_baseline', 'evaluation_role': 'development',
            'learned_predictor_benefit': 'NOT_TESTED', 'errors': shadow_summary(cs, outcomes[design], recorded)})
    write(root/'selector-inputs.json', {'schema': timing.VERSION + '.public', 'candidates': public_rows})
    write(root/'replay-results.json', {'runs': runs, 'summary': summaries})
    with (root/'summary.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summaries[0]));writer.writeheader();writer.writerows(summaries)
    fields = '''# Landscape scalar fields and access rules

`design`, `config`, `rtl_sha256` identify a row. `synth_area_um2` is mapped
area in um^2; `synth_setup_ws_ns` is raw constrained synthesis worst setup
slack in ns, including positive values. These are available before selection.

Evaluator-only fields: `routed_status` (execution), `acceptance` (circuit gates),
`routed_area_um2`, `routed_setup_ws_ns`, `repair_net_edits`, `outcome_known`.
COMPLETE does not imply ACCEPTED. Missing values are unknown, never zero.
Only selected candidates' labels enter history. Raw golden is a disclosed warm
start; stricter area caps may make it infeasible. Oracle scans occur after replay.

The bundled complete CSV is evaluator evidence, not a selector input. Selectors
receive `selector-inputs.json` data and their own revealed histories. This is a
cooperative API boundary, not a sandbox against malicious Python/file access.
Mapped-byte deduplication is a separate analysis mode, not metric-point merging.

The scalar audit rehashes retained RTL, ledger, synthesis evidence, risk and
acceptance files. It does not re-run formal proofs or rehash every GDS/SPEF file.
Original absolute locators in source receipts are retained; bundled hashes support
portable scalar inspection, not full reconstruction of the excluded EDA archive.
'''
    (export/'FIELDS.md').write_text(fields)
    (root/'README.md').write_text('''# Timing Decision Replay and Shadow Interface v1

Development-only reanalysis on already inspected Nangate45 C0 ALU landscapes.
No model training, model calls, new EDA runs or controller changes. The source
audit verifies actual completed scalar records; it does not infer execution from
the planned 433-entry workspaces. See `source-audit.json` for scope and counts.

`summary.csv` and `replay-results.json` separate synthesis timing selection from
uniform sampling. All mapped candidates are known upfront, so these measure
backend-label allocation, not faster generation/synthesis or adaptive rewriting.
The golden costs one warm-start lookup in addition to the search budget. Random
summaries cover the declared fixed seeds, not a population expectation.

`predictions/` contains write-once PREDICTED records with input/model/contract/SDC
bindings, null uncertainty and no measured-cache entries. The synthesis-identity
control is deliberately untrained and has no demonstrated physical calibration.
Its predictions never reach selectors. Training-group metadata is declared; a
future learned model requires an audited training manifest and family separation.

The `evidence/` folder contains the small landscape CSV, field definitions,
source reports and per-design constraints/configuration for independent review.
The full table must remain evaluator-only in subsequent selection experiments.

Live observation hooks, learned prediction ranking and prediction-directed
generation are not implemented by this offline interface. Integrating any of
them requires a new policy/protocol; v4 fixed physical evaluation is unchanged.
''')
    verify_manifest(code)
    receipt = {'schema': 's2g.timing-shadow-report.v1', 'at': stamp(), 'model_calls': 0,
        'actual_new_eda_runs': 0, 'code': code, 'source_report_sha256': audit['source_report_sha256'],
        'full_jobs_scalar_verified': audit['full_jobs_verified'], 'known_outcomes': audit['known_outcomes'],
        'prediction_records': len(public_rows), 'replay_runs': len(runs), 'learned_predictor_benefit': 'NOT_TESTED',
        'outputs': files_manifest(p for p in root.rglob('*') if p.is_file())}
    receipt['report_sha256'] = identity(receipt);write(root/'report.json', receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--landscape', default=str(BASE/'runs/alu-routed-landscape-current-v1'))
    parser.add_argument('--root', required=True);parser.add_argument('--seeds', type=int, default=32)
    args = parser.parse_args()
    result = build(args.landscape, args.root, seeds=args.seeds)
    print(json.dumps({k: v for k, v in result.items() if k not in ('outputs', 'code')}, indent=2))


if __name__ == '__main__':
    main()
