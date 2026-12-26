#!/usr/bin/env python3
"""Compare final-area screens using existing measured landscapes; no new EDA.

Whole RTL sources are separated for calibration and evaluation. Both sources
were already inspected, so this is development transfer, not held-out evidence.
"""
import argparse
from dataclasses import asdict
import csv
import json
from pathlib import Path
import sys

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
from s2g import area_feasibility_v1 as area, prediction_shadow_v1 as shadow
from s2g.common import digest, files_manifest, identity, read, require, stamp, verify_manifest, write
import replay_timing_v1 as source_io


def build(landscape, output):
    root = Path(output).resolve();landscape = Path(landscape).resolve()
    require(root.is_relative_to(BASE.parent) and not root.exists(), 'output must be new and under S2G')
    root.mkdir(parents=True)
    paths = [Path(__file__), BASE/'scripts/replay_timing_v1.py', BASE/'s2g/area_feasibility_v1.py',
             BASE/'s2g/timing_replay_v1.py', BASE/'s2g/prediction_shadow_v1.py', BASE/'s2g/common.py']
    code = files_manifest(paths)
    policy = {'schema': area.VERSION + '.policy', 'at': stamp(), 'code': code,
        'budgets': [1, 2, 4, 8], 'area_ratios': [1., .9], 'strategies': list(area.STRATEGIES),
        'relaxation_grid': list(area.RELAXATION_GRID), 'relaxed_training_area_recall_target': .95,
        'relaxation_rule': 'smallest training-only grid factor attaining target recall; '
                           'otherwise largest factor with explicit target_met=false',
        'ratio_fit': 'median(final_area / synth_area) on exact-mapped representatives',
        'linear_fit': 'ordinary least squares with intercept; ratio fallback for degenerate/nonpositive slope',
        'split': 'calibrate on all variants of one source, evaluate the other, then reverse; '
                 'both inspected sources remain development data',
        'ranking': 'unchanged descending synthesis setup slack; candidate-id tie break',
        'actual_area_cap': 'area_ratio * known evaluation golden routed area',
        'synth_area_cap': 'area_ratio * known evaluation golden synthesis area',
        'training': 'exclude raw golden from regression; deduplicate exact mapped bytes; '
                    'retain known final-area labels from rejected circuits',
        'cost': 'every queried candidate spends a lookup, including over-area/gate-failing/unknown; '
                'known golden costs one warm-start lookup; all synthesis is already available',
        'failure': 'golden is not a feasible fallback when over cap; missing quality/regret remains null',
        'inference': 'no uncertainty calibration; no test-label tuning or online refitting',
        'model_calls': 0, 'new_backend_flows': 0, 'controller_changes': False,
        'scope': 'retrospective development diagnosis, not independent design repetitions or online RTL generation'}
    write(root/'policy.json', policy)
    candidates, outcomes, contracts, audit = source_io.audit_landscape(landscape)
    require(len(candidates) == 2, 'v1 requires the declared two-source development landscape')
    write(root/'source-audit.json', audit);audit_sha = digest(root/'source-audit.json')
    results, summary, training_info = [], [], {}
    prediction_count = 0
    for evaluation in sorted(candidates):
        training = next(d for d in candidates if d != evaluation)
        train_cs, eval_cs = candidates[training], candidates[evaluation]
        train_gold = next(c for c in train_cs if c.candidate_id.endswith(':__golden__'))
        eval_gold = next(c for c in eval_cs if c.candidate_id.endswith(':__golden__'))
        calibration, training_manifest = area.fit(train_cs, outcomes[training],
            golden_id=train_gold.candidate_id, evaluation_family=evaluation,
            ratios=tuple(policy['area_ratios']), source_audit_sha256=audit_sha)
        folder = root/'calibration'/evaluation
        write(folder/'training-manifest.json', training_manifest)
        write(folder/'calibration.json', calibration)
        train_sha = digest(folder/'training-manifest.json')
        training_info[evaluation] = {'training_source': training, 'evaluation_source': evaluation,
            'training_records_available': len(train_cs), 'fit_samples': calibration['training_samples'],
            'training_manifest_sha256': train_sha, 'calibration_sha256': digest(folder/'calibration.json')}
        for strategy in ('predicted_ratio', 'predicted_linear'):
            artifact = {'strategy': strategy, 'calibration': calibration,
                        'training_manifest_sha256': train_sha}
            artifact_path = folder/(strategy+'.json');write(artifact_path, artifact)
            metadata = shadow.model_spec(model_id=strategy, version=area.VERSION,
                artifact_sha256=digest(artifact_path), training_manifest_sha256=train_sha,
                training_groups=calibration['training_groups'], kind='learned', evaluation_role='development')
            write(folder/(strategy+'-identity.json'), metadata)
            def predict(features):
                value = area.prediction(features, calibration, strategy)
                return {'area_um2': {'value': value, 'reason': None if value is not None else
                                    'missing synthesis input or nonpositive/nonfinite extrapolation'},
                        'setup_ws_ns': {'value': None, 'reason': 'no timing predictor; synthesis ranking unchanged'}}
            for c in eval_cs:
                shadow.record(root/'predictions'/evaluation/strategy, c, metadata, predict,
                              observation_id='source-separated-area-calibration')
                prediction_count += 1
        for ratio in policy['area_ratios']:
            for dedup in (False, True):
                for strategy in area.STRATEGIES:
                    for budget in policy['budgets']:
                        result = area.evaluate(eval_cs, outcomes[evaluation], golden_id=eval_gold.candidate_id,
                            strategy=strategy, model=calibration, ratio=ratio, budget=budget, dedup=dedup)
                        result['calibration_manifest_sha256'] = train_sha
                        results.append(result)
                        summary.append({'evaluation': evaluation, 'training': training, 'area_ratio': ratio,
                            'dedup': dedup, 'strategy': strategy, 'budget': budget,
                            'status': result['status'], 'found_feasible': result['status'] == 'FEASIBLE',
                            'best_slack_ns': result['known_best_slack_ns'], 'regret_ns': result['regret_ns'],
                            'selected_area_um2': result['selected_area_um2'],
                            'oracle_slack_ns': result['oracle_best_slack_ns'],
                            'search_queries': result['search_lookups'],
                            'first_feasible_query': result['first_feasible_search_query'],
                            'golden_is_feasible': result['golden_is_feasible'],
                            'unused_search_budget': result['unused_search_budget'],
                            **result['query_costs'], **result['area_confusion']})
    write(root/'results.json', {'schema': area.VERSION + '.results', 'runs': results})
    with (root/'summary.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]));writer.writeheader();writer.writerows(summary)
    aggregates = []
    for ratio in policy['area_ratios']:
        for dedup in (False, True):
            for strategy in area.STRATEGIES:
                for budget in policy['budgets']:
                    group = [r for r in summary if r['area_ratio'] == ratio and r['dedup'] == dedup
                             and r['strategy'] == strategy and r['budget'] == budget]
                    aggregates.append({'area_ratio': ratio, 'dedup': dedup, 'strategy': strategy, 'budget': budget,
                        'development_sources': len(group), 'feasible_sources': sum(r['found_feasible'] for r in group),
                        'feasible_fraction': sum(r['found_feasible'] for r in group)/len(group),
                        'scope': 'descriptive fraction of two already inspected development sources; '
                                 'not independent repeated trials or a generalization probability'})
    write(root/'aggregate.json', {'cells': aggregates})
    write(root/'calibration-provenance.json', {'folds': training_info,
        'new_label_collection_flows': 0, 'training_labels_are_historical_backend_results': True})
    readout = ['# Final-Area Feasibility Development Replay v1', '',
        'Date: 2026-10-18, Asia/Shanghai. No paid calls, neural-network training,',
        'new backend flows or live/controller changes. This is a retrospective',
        'two-source development transfer with scalar ratio and linear calibration.', '',
        '## Fixed comparisons and budget', '',
        'Five methods cover four screening families: synthesis hard cap, relaxed',
        'synthesis cap, no area prefilter, and predicted final area using ratio or',
        'linear calibration. All retain the identical synthesis-slack ranking.',
        'Each evaluation source is excluded as a whole from its calibration data.',
        'The relaxation factor is fitted on the other source only. Rejected',
        'circuits remain valid final-area labels when their area is known.', '',
        'Every failed/over-area query spends budget. Golden is a disclosed warm',
        'start but is not a feasible fallback under a 90% area cap. All 433',
        'syntheses per source were already available. Training-label collection',
        'and upfront synthesis are not counted as saved tool work.', '',
        '## Main 90% area-cap readout (all configurations)', '',
        '| Evaluation | Screen | N=1 slack | N=2 slack | N=4 slack | N=8 slack |',
        '| --- | --- | ---: | ---: | ---: | ---: |']
    for evaluation in sorted(candidates):
        for strategy in area.STRATEGIES:
            group = [r for r in summary if r['evaluation'] == evaluation and r['area_ratio'] == .9
                     and not r['dedup'] and r['strategy'] == strategy]
            scores = ['%.6f' % r['best_slack_ns'] if r['best_slack_ns'] is not None else
                      'NO_FEASIBLE_VISITED' for r in sorted(group, key=lambda r:r['budget'])]
            readout.append('| '+evaluation+' | '+strategy+' | '+' | '.join(scores)+' |')
    readout += ['', 'All slack values are actual measured worst setup slack in ns. A blank',
        'quality/regret in summary.csv is null, not zero gain. `area_false_reject`',
        'and `area_false_admit` describe the complete screened pool; queried waste',
        'is separately recorded by `queried_area_over_cap`, other gate failure',
        'and unknown outcome. Pool errors are not free replacement queries.', '',
        '## Evidence limits', '',
        'There are two development sources, not 160 independent design trials.',
        'The 40 ps riscv example and both source tables were already inspected.',
        'Source separation prevents variant-level fitting leakage but does not',
        'create an unseen test suite or prove neural-predictor value. These simple',
        'calibrators must also beat relaxation and no-prefilter baselines before',
        'a more complex model is justified. Predictions have no calibrated uncertainty.', '',
        'The historical source audit rechecks 866 scalar records and retained',
        'proof statuses; it does not re-execute proofs or rehash every GDS/SPEF.',
        'Use policy.json, calibration manifests, summary.csv and results.json to',
        'reproduce the choices and costs. Old replay and frozen roots are unchanged.', '',
        'Prediction files are separate from measured_cache. Timing prediction is',
        'explicitly absent. Online prediction-guided RTL generation remains future work.']
    (root/'README.md').write_text('\n'.join(readout)+'\n')
    verify_manifest(code)
    report = {'schema': area.VERSION + '.report', 'at': stamp(), 'code': code,
        'source_csv_sha256': audit['source_csv_sha256'], 'source_report_sha256': audit['source_report_sha256'],
        'full_source_scalar_records_verified': audit['full_jobs_verified'], 'calibration_directions': 2,
        'development_design_sources': len(candidates), 'deterministic_replay_cells': len(results),
        'prediction_records': prediction_count, 'training': 'median ratio and scalar affine calibration only',
        'new_backend_flows': 0, 'model_calls': 0, 'online_generation': 'NOT_IMPLEMENTED',
        'outputs': files_manifest(p for p in root.rglob('*') if p.is_file())}
    report['report_sha256'] = identity(report);write(root/'report.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--landscape', default=str(BASE/'runs/alu-routed-landscape-current-v1'))
    parser.add_argument('--root', required=True);args = parser.parse_args()
    result = build(args.landscape, args.root)
    print(json.dumps({k:v for k,v in result.items() if k not in ('code','outputs')}, indent=2))


if __name__ == '__main__':
    main()
