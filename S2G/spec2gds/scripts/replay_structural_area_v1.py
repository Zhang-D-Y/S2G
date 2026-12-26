#!/usr/bin/env python3
"""Fixed structural-feature ablation on retained ALU data; no tool/model invocation."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import sys

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
from s2g import structural_area_v1 as study, timing_replay_v1 as timing, prediction_shadow_v1 as shadow
from s2g.common import digest, files_manifest, identity, read, require, stamp, verify_manifest, write
import replay_timing_v1 as source_io


def extract_job(job):
    candidate, entry = job
    row = entry['row'];workspace = Path(row['workspace'])
    folder = workspace/'candidates'/row['candidate']/row['run']
    require(digest(folder/'evidence.json') == row['evidence_sha256'], 'run evidence changed')
    receipt = read(folder/'evidence.json')
    paths = [folder/'mapped.json', folder/'synthesis_evidence.json', folder/'mapped.v']
    checked = {str(p): receipt['files'][str(p)] for p in paths}
    verify_manifest(checked)
    require(digest(paths[2]) == candidate.mapped_netlist_sha256 and
            digest(paths[1]) == candidate.synthesis_source_sha256, 'candidate synthesis binding changed')
    config = json.loads(candidate.config_json)
    require(config == row['config'], 'configuration differs from source RTL annotation')
    features = study.extract(read(paths[0]), read(workspace/'frozen/spec.json')['top'], read(paths[1]), config)
    require(features['synth_area_um2'] == candidate.synth_area_um2, 'synthesis area mismatch')
    return candidate.candidate_id, features, {'candidate_id':candidate.candidate_id,
        'rtl_sha256':candidate.rtl_sha256, 'mapped_netlist_sha256':candidate.mapped_netlist_sha256,
        'synthesis_source_sha256':candidate.synthesis_source_sha256,
        'evidence_sha256':row['evidence_sha256'], 'checked_files':checked,
        'top_spec_sha256':digest(workspace/'frozen/spec.json')}


def build(landscape, output):
    root, landscape = Path(output).resolve(), Path(landscape).resolve()
    require(root.is_relative_to(BASE.parent) and not root.exists(), 'output must be new and under S2G')
    root.mkdir(parents=True)
    paths = [Path(__file__), BASE/'s2g/structural_area_v1.py', BASE/'s2g/netlist.py',
        BASE/'s2g/timing_replay_v1.py', BASE/'s2g/prediction_shadow_v1.py', BASE/'s2g/common.py',
        BASE/'scripts/replay_timing_v1.py', BASE/'tests/test_structural_area_v1.py',
        BASE.parent/'docs/Structural_Area_Feature_Ablation_v1_EN.md']
    require(all(p.is_file() for p in paths), 'declared code/protocol files missing')
    code = files_manifest(paths)
    policy = {'schema':study.VERSION+'.policy', 'at':stamp(), 'code':code,
        'groups':list(study.GROUPS), 'ridge_alpha':1.,
        'ridge_objective':'sum squared errors + alpha*||beta||^2; intercept unpenalized',
        'normalization':'training-source non-golden numeric population mean/std only; zero std -> 1',
        'shifter_vocabulary':list(study.SHIFTERS), 'reference_category':'separate',
        'dummy_scaling':False, 'target':'final_area_um2',
        'ranking':'descending synthesis setup slack then candidate id; negative synthesis slack permitted',
        'screen':'predicted final area <= ratio * evaluation golden measured final area; no margin',
        'hard_baseline':'synthesis area <= ratio * evaluation golden synthesis area',
        'area_ratios':[.9,1.], 'primary_area_ratio':.9, 'budgets':[1,2,4,8],
        'split':'whole-source swap; both sources already inspected; development only',
        'dedup':'exact mapped.v bytes per contract; one canonical lexicographic representative',
        'training':'all deduplicated non-golden variants with known finite final area, including rejected circuits',
        'golden':'measured warm start costs one lookup; no invented shifter label; excluded from fit/features',
        'feature_definitions':{'mux_fraction':'mapped MUX-prefixed cells / all mapped cells, Nangate45',
            'internal_fanout_p95':'nearest-rank 95th percentile of cell-output bit-net pin-bit sink counts; '
                'includes top output terminals and zero loads, excludes constants and PI drivers; aliases counted once',
            'shifter':'frozen candidate structural config; not inferred from physical results'},
        'cost':'all attempted search queries charged including over-area/failed/unknown; no free replacements; '
            'all 433 synthesis records per source and historical training labels are already paid',
        'continuation':'primary90 paired both sources and N1/2/4/8; structural model must be nonworse in '
            'feasibility, slack, over-area cost and first-feasible position in all comparisons vs both hard and area-only, '
            'and improve at least one against each; slack tolerance1e-6ns, meaningful gain0.01ns; '
            'cost gain >=1 query; no MAE criterion; not statistical significance or online authorization',
        'new_backend_flows':0, 'paid_model_calls':0, 'controller_changes':False}
    write(root/'policy.json',policy)
    candidates,outcomes,contracts,audit = source_io.audit_landscape(landscape)
    require(set(candidates)=={'riscv32','kleine32'}, 'unexpected development sources')
    write(root/'source-audit.json',audit)
    audit_sha=digest(root/'source-audit.json')
    cache=read(landscape/'analysis/cache-index.json')
    entries={d+':'+v['config_key']:v for d,x in cache.items() for v in x['entries'].values()}
    pools, labels, golds, coverage = {}, {}, {}, {}
    for design, cs in sorted(candidates.items()):
        gold=next(c for c in cs if c.candidate_id.endswith(':__golden__'))
        variants=[c for c in cs if c != gold];unique=timing.deduplicate(variants)
        require(gold.mapped_netlist_sha256 not in {c.mapped_netlist_sha256 for c in unique},
                'golden duplicates a variant; warm-start accounting needs review')
        by_hash={}
        for c in variants:
            by_hash.setdefault(c.mapped_netlist_sha256,[]).append(c)
        for aliases in by_hash.values():
            require(len({outcomes[design][c.candidate_id] for c in aliases})==1,
                    'mapped-identical aliases disagree on measured outcome')
        pools[design]=(gold,)+unique;golds[design]=gold
        labels[design]={c.candidate_id:outcomes[design][c.candidate_id] for c in pools[design]}
        coverage[design]={'raw_records_including_golden':len(cs),'unique_variants':len(unique),
            'deduplicated_pool_including_golden':len(pools[design]),
            'aliases':{sha:[c.candidate_id for c in members] for sha,members in by_hash.items()}}
    jobs=[(c,entries[c.candidate_id]) for design,pool in sorted(pools.items()) for c in pool if c != golds[design]]
    features,provenance={},[]
    with ThreadPoolExecutor(max_workers=4) as executor:
        for index,(cid,row,receipt) in enumerate(executor.map(extract_job,jobs),1):
            features[cid]=row;provenance.append(receipt)
            if index%50==0 or index==len(jobs):print('synthesis features verified: %d/%d'%(index,len(jobs)),flush=True)
    write(root/'features.json',{'schema':study.VERSION+'.features','stage':'mapped_synthesis',
        'records':features,'physical_labels_included':False,'golden_features':'absent; raw RTL has no typed shifter annotation'})
    write(root/'feature-provenance.json',{'receipts':provenance})
    write(root/'deduplication.json',coverage)
    # Check the previously diagnosed cases for consistency, never use them as a selected training subset.
    diagnosis=BASE.parent/'data/experiments/area_candidate_diagnosis_v1/candidate_details.json'
    case_check={'available':diagnosis.exists(),'cases_checked':0}
    if diagnosis.exists():
        cases=read(diagnosis)['cases'];case_check['source_sha256']=digest(diagnosis)
        by_hash={c.mapped_netlist_sha256:features[c.candidate_id] for d,pool in pools.items() for c in pool if c!=golds[d]}
        all_cs={c.candidate_id:c for cs in candidates.values() for c in cs}
        for case in cases:
            actual=case['visible_at_synthesis'];f=by_hash[all_cs[case['candidate_id']].mapped_netlist_sha256]
            require(f['synth_area_um2']==actual['area_um2'] and
                f['mux_fraction']==actual['mux_count']/actual['cell_count'] and
                f['internal_fanout_p95']==actual['fanout']['cell_output']['p95_nearest_rank'] and
                f['shifter']==actual['config']['shifter'], 'diagnosis feature definitions differ')
        case_check['cases_checked']=len(cases)
    write(root/'case-consistency.json',case_check)
    summaries,results,metrics=[],[],[];prediction_count=0
    for evaluation in sorted(pools):
        training=next(d for d in pools if d!=evaluation)
        train_features={c.candidate_id:features[c.candidate_id] for c in pools[training] if c!=golds[training]}
        eval_features={c.candidate_id:features[c.candidate_id] for c in pools[evaluation] if c!=golds[evaluation]}
        models={}
        for group in study.GROUPS:
            model,manifest=study.fit(pools[training],train_features,labels[training],
                golden_id=golds[training].candidate_id,evaluation_family=evaluation,group=group,
                source_audit_sha256=audit_sha,ridge_alpha=policy['ridge_alpha'])
            folder=root/'models'/evaluation/group
            write(folder/'training-manifest.json',manifest);write(folder/'model.json',model)
            models[group]=model
            metadata=shadow.model_spec(model_id=group,version=study.VERSION,artifact_sha256=digest(folder/'model.json'),
                training_manifest_sha256=digest(folder/'training-manifest.json'),training_groups=model['training_groups'],
                kind='learned',evaluation_role='development')
            errors=[]
            for c in pools[evaluation]:
                if c==golds[evaluation]:continue
                def predict(public):
                    value=study.predict(eval_features[public['candidate_id']],model,design_family=public['design_family'])
                    return {'area_um2':{'value':value,'reason':None if value is not None else 'nonpositive or nonfinite extrapolation'},
                            'setup_ws_ns':{'value':None,'reason':'no timing prediction; synthesis ranking unchanged'}}
                record=shadow.record(root/'predictions'/evaluation/group,c,metadata,predict,
                    observation_id='structural-area-development-before-reveal')
                prediction_count+=1
                value=record['predictions']['area_um2']['value'];actual=labels[evaluation][c.candidate_id]
                if value is not None and actual.known and timing.finite(actual.area_um2):errors.append(value-actual.area_um2)
            metrics.append({'evaluation':evaluation,'training':training,'group':group,'fit_samples':model['training_samples'],
                'n':len(errors),'mae_um2':sum(abs(e) for e in errors)/len(errors) if errors else None,
                'rmse_um2':(sum(e*e for e in errors)/len(errors))**.5 if errors else None,
                'scope':'auxiliary; not continuation criterion or independent test evidence'})
        for ratio in policy['area_ratios']:
            for strategy in ('synthesis_hard',)+study.GROUPS:
                selector=timing.synthesis_slack if strategy=='synthesis_hard' else study.selector(models[strategy],eval_features)
                for budget in policy['budgets']:
                    result,summary=study.evaluate(pools[evaluation],labels[evaluation],golden_id=golds[evaluation].candidate_id,
                        policy=selector,budget=budget,ratio=ratio)
                    context={'design':evaluation,'training':training,'strategy':strategy,'budget':budget,'area_ratio':ratio}
                    results.append(dict(context,replay=result))
                    summaries.append(dict(context,**summary,upfront_synthesis_records=len(candidates[evaluation])))
    write(root/'results.json',{'runs':results})
    write(root/'prediction-metrics.json',{'folds':metrics})
    write(root/'continuation.json',study.continuation(summaries))
    with (root/'summary.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(summaries[0]));writer.writeheader();writer.writerows(summaries)
    readout=['# Structural Area Feature Ablation v1','',
        'Date: 2026-10-18, Asia/Shanghai. Retrospective development diagnosis on two inspected sources.',
        'No new backend flows, paid calls, threshold search, neural network or online generation.',
        'All settings and continuation criteria were written to policy.json before feature extraction and fitting.','',
        '548 exact-mapped variant representatives supply features; the two untyped original RTLs are separate',
        'warm starts and area-cap references, with no fabricated shifter category. Training excludes originals.',
        'Historical training labels and all 433 synthesis records per evaluation source are already paid.',
        'One golden lookup is separate from N charged search queries. An infeasible golden cannot be a fallback.','',
        '## Primary 90% final-area cap','',
        '| Evaluation | Screen | Slack N1 / N2 / N4 / N8 (ns) | First feasible | Over-area N1 / N2 / N4 / N8 |',
        '| --- | --- | --- | --- | --- |']
    for design in sorted(pools):
        for strategy in ('synthesis_hard',)+study.GROUPS:
            rows=[r for r in summaries if r['design']==design and r['strategy']==strategy and r['area_ratio']==.9]
            scores=['%.6f'%r['best_slack_ns'] if r['best_slack_ns'] is not None else 'NO_FEASIBLE_VISITED' for r in rows]
            positions=[str(r['first_feasible_query']) if r['first_feasible_query'] is not None else 'none' for r in rows]
            readout.append('| %s | %s | %s | %s | %s |'%(design,strategy,' / '.join(scores),
                ' / '.join(positions),' / '.join(str(r['over_area_queries']) for r in rows)))
    readout+=['','Exact deduplicated-pool oracles and regret, feasibility, wasted queries, failures,',
        'unknowns and unused budget are in summary.csv; complete charged traces are in results.json.',
        'Area predictions and actual measurements remain separate. The unchanged replay engine computes',
        'hard-screen oracle fields for context; these are reference diagnostics, not model-specific oracles.',
        'The 100% area-cap secondary check is included without further threshold tuning.','',
        '## Continuation gate','']
    for group,value in study.continuation(summaries)['models'].items():readout.append('- '+group+': '+value['label'])
    readout+=['','The gate describes engineering tradeoffs across these two development sources, not statistical',
        'significance. Lower MAE alone does not pass it. Passing would justify a new untouched-design',
        'confirmation, not an online generation claim. The 64 replay cells and 1,644 prediction records',
        'are bookkeeping on two source libraries, not independent experiments.','',
        'Feature provenance rehashes mapped JSON and synthesis evidence for every representative.',
        'The source audit rechecks 866 historical scalar records and retained proof statuses; it does',
        'not rerun equivalence or rehash all GDS/SPEF. Frozen roots and old experiment outputs are preserved.']
    (root/'README.md').write_text('\n'.join(readout)+'\n')
    verify_manifest(code)
    report={'schema':study.VERSION+'.report','at':stamp(),'code':code,
        'source_csv_sha256':audit['source_csv_sha256'],'source_report_sha256':audit['source_report_sha256'],
        'source_records_audited':audit['full_jobs_verified'],'feature_records':len(features),
        'unique_variants':{d:coverage[d]['unique_variants'] for d in pools},'warm_start_originals':2,
        'fitted_models':len(study.GROUPS)*len(pools),'prediction_records':prediction_count,
        'deterministic_replay_cells':len(results),'development_sources':2,'new_backend_flows':0,
        'paid_model_calls':0,'online_generation':False,
        'outputs':files_manifest(p for p in root.rglob('*') if p.is_file())}
    report['report_sha256']=identity(report);write(root/'report.json',report)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--landscape',default=str(BASE/'runs/alu-routed-landscape-current-v1'))
    parser.add_argument('--root',required=True);args=parser.parse_args()
    report=build(args.landscape,args.root)
    print(json.dumps({k:v for k,v in report.items() if k not in ('outputs','code')},indent=2))


if __name__=='__main__':main()
