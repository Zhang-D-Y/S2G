#!/usr/bin/env python3
"""One retrospective candidate table plus deduplicated oracle/cost checks.

Reads retained synthesis/physical artifacts only. No threshold scan, model fit,
EDA invocation or changes to existing replay code and frozen outputs.
"""
import argparse
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path
import re
import sys

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
from s2g import netlist, timing_replay_v1 as timing
from s2g.common import digest, files_manifest, identity, read, require, stamp, verify_manifest, write
import replay_timing_v1 as source_io


def distribution(values):
    values = sorted(values)
    return {'nets': len(values), 'max': max(values) if values else None,
            'p95_nearest_rank': values[math.ceil(.95*len(values))-1] if values else None,
            'nets_ge_16': sum(x >= 16 for x in values)}


def fanout(graph):
    """Pin-bit loads including top output terminals, excluding constant nets.

    Alias names do not create additional nets. Repeated input pins remain distinct
    physical pin loads. Internal drivers and primary-input drivers are separated.
    """
    internal, primary, detail = [], [], []
    for bit, driver in graph.driver.items():
        if type(bit) is not int:
            continue
        loads = len(graph.sinks.get(bit, ()))
        category = 'primary_input' if driver[0].startswith('port:input:') else 'cell_output'
        (primary if category == 'primary_input' else internal).append(loads)
        detail.append({'bit': bit, 'driver_kind': category, 'pin_loads': loads,
                       'net_alias': list(graph.netname.get(bit, ()))})
    return {'cell_output': distribution(internal), 'primary_input': distribution(primary),
            'top_nets': sorted(detail, key=lambda x: (-x['pin_loads'], x['bit']))[:8],
            'stage': 'mapped_synthesis', 'basis': 'pin-bit load count, not electrical capacitance'}


def extract(entry):
    row = entry['row'];workspace = Path(row['workspace'])
    folder = workspace/'candidates'/row['candidate']/row['run']
    require(digest(folder/'evidence.json') == row['evidence_sha256'], 'run evidence changed')
    evidence = read(folder/'evidence.json')
    paths = [folder/n for n in ('mapped.json', 'synthesis_evidence.json', 'risk.json', 'acceptance.json')]
    checked = {str(p): evidence['files'][str(p)] for p in paths}
    verify_manifest(checked)
    top = read(workspace/'frozen/spec.json')['top']
    graph = netlist.Mapped(read(folder/'mapped.json'), top, {})
    require(not graph.unknown, 'mapped cell lacks pin directions')
    synth, risk = read(folder/'synthesis_evidence.json'), read(folder/'risk.json')
    cells = Counter(c['type'] for c in graph.cells.values())
    require(dict(cells) == synth['cell_histogram'] and sum(cells.values()) == row['cells'],
            'cell composition differs from retained synthesis evidence')
    require(graph.logic_depth() == row['logic_depth'], 'recomputed logic depth differs')
    strengths = Counter()
    for name, count in cells.items():
        strength = re.search(r'_X(\d+)$', name)
        strengths[strength.group(1) if strength else 'other'] += count
    repair = risk.get('repair') or {}
    events = repair.get('events')
    repair_valid = repair.get('valid') is True and isinstance(events, list) and all(
        type(e.get(k)) is int and e[k] >= 0 for e in events for k in ('inserted','removed','master_changed'))
    return {'visible_at_synthesis': {'config': row['config'], 'area_um2': row['area_um2'],
                'setup_ws_ns': row['setup_ws_ns'], 'cell_count': row['cells'], 'logic_depth': row['logic_depth'],
                'mux_count': sum(n for c,n in cells.items() if c.startswith('MUX')),
                'buffer_count': sum(n for c,n in cells.items() if c.startswith(('BUF','CLKBUF'))),
                'inverter_count': sum(n for c,n in cells.items() if c.startswith('INV')),
                'drive_x2_or_more': sum(n for s,n in strengths.items() if s != 'other' and int(s) >= 2),
                'cell_histogram': dict(sorted(cells.items())), 'drive_strength_histogram': dict(strengths),
                'fanout': fanout(graph)},
            'posthoc_only': {'area_um2': risk['area_um2'], 'setup_ws_ns': risk['setup_ws'],
                'area_change_um2': risk['area_um2']-row['area_um2'],
                'area_change_percent': 100*(risk['area_um2']/row['area_um2']-1),
                'wrapped_insert_operations': sum(e['inserted'] for e in events) if repair_valid else None,
                'wrapped_master_change_operations': sum(e['master_changed'] for e in events) if repair_valid else None,
                'repair_event_scope': repair.get('scope'),
                'acceptance': read(folder/'acceptance.json')['status']},
            'provenance': {'rtl_sha256': row['rtl_sha256'], 'mapped_netlist_sha256': row['mapped_netlist_sha256'],
                'mapped_json_sha256': digest(folder/'mapped.json'), 'evidence_sha256': row['evidence_sha256'],
                'checked_files': checked}}


def best(pool, outcomes, cap):
    legal = [c for c in pool if outcomes[c.candidate_id].qualified(cap)]
    return max(legal, key=lambda c: outcomes[c.candidate_id].setup_ws_ns) if legal else None


def build(landscape, replay_root, output):
    output, replay_root = Path(output).resolve(), Path(replay_root).resolve()
    require(output.is_relative_to(BASE.parent) and not output.exists(), 'output must be new and under S2G')
    output.mkdir(parents=True)
    code = files_manifest([Path(__file__), BASE/'s2g/netlist.py', BASE/'s2g/timing_replay_v1.py',
                           BASE/'s2g/common.py', BASE/'scripts/replay_timing_v1.py'])
    policy = {'schema':'s2g.area-candidate-diagnosis.v1.policy','at':stamp(),'code':code,
        'area_ratio':.9,'budget_for_case_selection':8,'deduplication':'exact mapped bytes, per contract',
        'case_rule':{'missed_better':'at most 2 excluded, fully qualified candidates above the hard pick; '
                                    'sort by measured slack descending, identifier ascending',
                     'hard_good':'first fully qualified queried candidate in the hard-cap trace',
                     'relaxed_over_area':'first 2 actual over-area queries in the relaxed trace'},
        'scope':'post-hoc error diagnosis on inspected development sources; no training or causal claims',
        'new_backend_flows':0,'model_calls':0,'new_thresholds':False,'model_training':False}
    write(output/'selection-policy.json',policy)
    report=read(replay_root/'report.json');source_io.signed_identity(report,'report_sha256')
    verify_manifest(report['code']);verify_manifest(report['outputs'])
    cs,outcomes,contracts,audit=source_io.audit_landscape(landscape)
    cache=read(Path(landscape)/'analysis/cache-index.json')
    entries={d+':'+v['config_key']:v for d,x in cache.items() for v in x['entries'].values()}
    prior=read(replay_root/'results.json')['runs'];cases=[];coverage={};oracles=[];budget_rows=[]
    for design,candidates in sorted(cs.items()):
        by_id={c.candidate_id:c for c in candidates};gold=next(c for c in candidates if c.candidate_id.endswith(':__golden__'))
        variants=tuple(c for c in candidates if c.candidate_id!=gold.candidate_id)
        unique=timing.deduplicate(variants);dedup_pool=(gold,)+unique
        classes=defaultdict(list)
        for c in variants:classes[c.mapped_netlist_sha256].append(c)
        inconsistent=[]
        for sha,members in classes.items():
            signatures={(outcomes[design][c.candidate_id].known,outcomes[design][c.candidate_id].acceptance,
                         outcomes[design][c.candidate_id].area_um2,outcomes[design][c.candidate_id].setup_ws_ns)
                        for c in members}
            if len(signatures)>1:inconsistent.append(sha)
        require(not inconsistent,'identical mapped bytes have inconsistent observed physical outcomes')
        require(gold.mapped_netlist_sha256 not in classes,'golden-identical structure needs separate query accounting')
        scoped=[r for r in prior if r['evaluation_family']==design and r['deduplicate_exact_mapped_bytes']]
        for ratio in (1.,.9):
            cap=ratio*outcomes[design][gold.candidate_id].area_um2
            full_opt=best(candidates,outcomes[design],cap);dedup_opt=best(dedup_pool,outcomes[design],cap)
            require(full_opt and dedup_opt,'known feasible oracle required for this diagnosis')
            full_slack=outcomes[design][full_opt.candidate_id].setup_ws_ns
            dedup_slack=outcomes[design][dedup_opt.candidate_id].setup_ws_ns
            require(full_slack==dedup_slack,'deduplication changed physical optimum; review earlier scores')
            oracles.append({'design':design,'area_ratio':ratio,'configurations':len(variants),
                'unique_variants':len(unique),'golden_additional':1,'duplicate_outcome_mismatches':len(inconsistent),
                'full_optimum_id':full_opt.candidate_id,'dedup_optimum_id':dedup_opt.candidate_id,
                'full_optimum_slack_ns':full_slack,'dedup_optimum_slack_ns':dedup_slack})
            for run in (r for r in scoped if r['area_ratio']==ratio):
                seen={gold.mapped_netlist_sha256};valid=[gold.candidate_id] if outcomes[design][gold.candidate_id].qualified(cap) else []
                counts=Counter();first=None
                for step in run['trace']:
                    cid=step['selected'];sha=by_id[cid].mapped_netlist_sha256
                    require(sha not in seen,'duplicate mapped circuit spent another query')
                    seen.add(sha);actual=outcomes[design][cid]
                    if not actual.known or actual.area_um2 is None:counts['unknown']+=1
                    elif actual.area_um2>cap:counts['over_area']+=1
                    elif actual.qualified(cap):
                        counts['feasible']+=1;valid.append(cid)
                        if first is None:first=step['decision']
                    else:counts['other_gate']+=1
                winner=max(valid,key=lambda cid:outcomes[design][cid].setup_ws_ns) if valid else None
                slack=outcomes[design][winner].setup_ws_ns if winner else None
                regret=dedup_slack-slack if slack is not None else None
                require(sum(counts.values())==len(run['trace'])==run['search_lookups'],'query accounting mismatch')
                require(first==run['first_feasible_search_query'],'first feasible query mismatch')
                require(slack==run['known_best_slack_ns'] and (regret is None and run['regret_ns'] is None or
                        regret is not None and abs(regret-run['regret_ns'])<1e-12),'quality/oracle mismatch')
                require(counts['over_area']==run['query_costs']['queried_area_over_cap'],'waste accounting mismatch')
                budget_rows.append({'design':design,'area_ratio':ratio,'strategy':run['area_screen'],
                    'budget':run['requested_search_lookups'],'found_feasible':winner is not None,
                    'golden_feasible':outcomes[design][gold.candidate_id].qualified(cap),
                    'first_feasible_query':first,'search_queries':len(run['trace']),
                    'over_area_queries':counts['over_area'],'other_gate_queries':counts['other_gate'],
                    'unknown_queries':counts['unknown'],'best_slack_ns':slack,'dedup_regret_ns':regret})
        cap=.9*outcomes[design][gold.candidate_id].area_um2;synth_cap=.9*gold.synth_area_um2
        hard=next(r for r in scoped if r['area_ratio']==.9 and r['area_screen']=='synthesis_hard' and r['requested_search_lookups']==8)
        relaxed=next(r for r in scoped if r['area_ratio']==.9 and r['area_screen']=='synthesis_relaxed' and r['requested_search_lookups']==8)
        hard_good=[s for s in hard['trace'] if outcomes[design][s['selected']].qualified(cap)]
        require(hard_good,'hard strategy did not find a qualified comparison candidate')
        reference=hard_good[0]['selected'];reference_slack=outcomes[design][reference].setup_ws_ns
        missed=sorted([c for c in unique if c.synth_area_um2>synth_cap and outcomes[design][c.candidate_id].qualified(cap)
                       and outcomes[design][c.candidate_id].setup_ws_ns>reference_slack],
                      key=lambda c:(-outcomes[design][c.candidate_id].setup_ws_ns,c.candidate_id))
        false_queries=[s for s in relaxed['trace'] if outcomes[design][s['selected']].area_um2>cap]
        chosen=[('missed_better',c.candidate_id,None) for c in missed[:2]]
        chosen += [('hard_good',reference,hard_good[0]['decision'])]
        chosen += [('relaxed_over_area',s['selected'],s['decision']) for s in false_queries[:2]]
        coverage[design]={'missed_better_available':len(missed),'missed_better_selected':min(2,len(missed)),
                          'hard_good_selected':1,'relaxed_over_area_selected':min(2,len(false_queries))}
        prefix='R' if design=='riscv32' else 'K';group_counts=Counter()
        for group,cid,position in chosen:
            group_counts[group]+=1;label=prefix+'-'+{'missed_better':'M','hard_good':'G','relaxed_over_area':'F'}[group]+str(group_counts[group])
            details=extract(entries[cid]);public=details['visible_at_synthesis'];post=details['posthoc_only'];cfg=public['config']
            cases.append({'id':label,'design':design,'group':group,'candidate_id':cid,'query_position':position,
                'configuration':cfg,'area_cap_um2':cap,'synth_cap_um2':synth_cap,**details})
    flat=[]
    for c in cases:
        s,p=c['visible_at_synthesis'],c['posthoc_only'];fo=s['fanout']
        flat.append({'id':c['id'],'design':c['design'],'group':c['group'],'candidate_id':c['candidate_id'],
            'share':'+'.join(s['config']['addsub_share']) or 'none','shifter':s['config']['shifter'],
            'shift_style':s['config']['shift_style'],'select':s['config']['select'],
            'synth_area_um2':s['area_um2'],'final_area_um2':p['area_um2'],'area_delta_um2':p['area_change_um2'],
            'area_growth_percent':p['area_change_percent'],'synth_slack_ns':s['setup_ws_ns'],
            'final_slack_ns':p['setup_ws_ns'],'cells':s['cell_count'],'mux_cells':s['mux_count'],
            'buf_cells':s['buffer_count'],'inv_cells':s['inverter_count'],'drive_x2_plus':s['drive_x2_or_more'],
            'logic_depth':s['logic_depth'],'internal_fanout_max':fo['cell_output']['max'],
            'internal_fanout_p95':fo['cell_output']['p95_nearest_rank'],
            'internal_nets_fanout_ge16':fo['cell_output']['nets_ge_16'],
            'primary_input_fanout_max':fo['primary_input']['max'],
            'posthoc_wrapped_inserts':p['wrapped_insert_operations'],
            'posthoc_wrapped_master_changes':p['wrapped_master_change_operations'],
            'cell_histogram_json':json.dumps(s['cell_histogram'],sort_keys=True)})
    for name,rows in (('candidate_comparison.csv',flat),('budget_metrics.csv',budget_rows)):
        with (output/name).open('w') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    write(output/'candidate_details.json',{'cases':cases,'coverage':coverage})
    write(output/'dedup_oracle_audit.json',{'oracles':oracles,'budget_rows_rechecked':len(budget_rows),
        'duplicate_queries':0,'all_retained_regrets_match':True,'scope':'observed byte-identical classes only; no global determinism claim'})
    lines=['# Area-Screen Candidate Diagnosis v1','','Date: 2026-10-18, Asia/Shanghai.',
        'Retrospective case selection only. No new thresholds, model fitting, backend runs or model calls.',
        'All source/replay code and frozen outputs are unchanged.','','## One candidate comparison table','',
        'M = excluded but fully qualified and faster than the hard first good pick;',
        'G = hard first qualified query; F = first two relaxed over-area queries.',
        'The rules select at most eight cases; absent classes are not fabricated.',
        'Areas are um^2; slack is ns. Features through fanout are synthesis-visible.',
        'Final area/slack and wrapped repair operations are POST-HOC ONLY.','',
        '| ID | Share / shifter / style / select | Synth -> final area (growth) | Synth -> final slack | Cells (MUX/BUF/INV/X2+) | Depth | Internal fanout max/p95/#>=16 | PI max | Post-hoc insert/master changes |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for r in flat:
        config=' / '.join(r[k] for k in ('share','shifter','shift_style','select'))
        lines.append('| '+r['id']+' | '+config+' | %.3f -> %.3f (+%.1f%%) | %.6f -> %.6f | %d (%d/%d/%d/%d) | %d | %s/%s/%s | %s | %s/%s |' %
            (r['synth_area_um2'],r['final_area_um2'],r['area_growth_percent'],r['synth_slack_ns'],r['final_slack_ns'],
             r['cells'],r['mux_cells'],r['buf_cells'],r['inv_cells'],r['drive_x2_plus'],r['logic_depth'],
             r['internal_fanout_max'],r['internal_fanout_p95'],r['internal_nets_fanout_ge16'],r['primary_input_fanout_max'],
             r['posthoc_wrapped_inserts'],r['posthoc_wrapped_master_changes']))
    lines += ['', 'See candidate_comparison.csv for full identifiers and histograms, and',
        'candidate_details.json for top fanout nets, stage labels and checked-file hashes.',
        'Fanout counts pin-bit loads and top output terminals, excludes constants and',
        'counts alias bits once. Cell-output nets and primary-input nets are separate.',
        'p95 uses nearest rank. Wrapped repair counts are operations, not unique cells,',
        'and omit unwrapped placer/router edits; total area growth cannot be attributed',
        'to these logged operations alone. This is not a causal feature-importance study.',
        '', '## Two accounting checks', '',
        'The optimum was independently recomputed on exactly the deduplicated pool,',
        'including the original as a separately checked reference. The 100%/90%',
        'optima match the complete library; riscv32 retains the 40 ps hard-cap gap',
        'at the 90% cap. No repeated mapped structure spends another query in the',
        '80 deduplicated strategy/budget cells. Raw golden has no duplicate in the',
        'variant pool. Byte-identical variants have matching observed scalar outcomes.', '',
        'budget_metrics.csv reports feasibility, first feasible query, incurred waste,',
        'known-best slack and deduplicated regret together at budgets 1/2/4/8.',
        'An over-cap golden is not a feasible fallback. These are descriptive',
        'rechecks of two inspected sources, not additional independent experiments.', '',
        'No model is trained from the selected cases. Any structural hypothesis',
        'must be evaluated on the complete source-separated development sets; final',
        'physical information may explain cases but must not become early inputs.']
    (output/'README.md').write_text('\n'.join(lines)+'\n')
    verify_manifest(code)
    result={'schema':'s2g.area-candidate-diagnosis.v1.report','at':stamp(),'code':code,
        'source_manifest_sha256':audit['source_manifest_sha256'],'area_replay_report_sha256':report['report_sha256'],
        'candidate_cases':len(cases),'budget_cells_rechecked':len(budget_rows),'new_backend_flows':0,
        'model_calls':0,'model_training':False,'threshold_sweep':False,
        'outputs':files_manifest(p for p in output.rglob('*') if p.is_file())}
    result['report_sha256']=identity(result);write(output/'report.json',result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--landscape',default=str(BASE/'runs/alu-routed-landscape-current-v1'))
    parser.add_argument('--replay',default=str(BASE.parent/'data/experiments/area_feasibility_replay_v1'))
    parser.add_argument('--root',required=True);args=parser.parse_args()
    result=build(args.landscape,args.replay,args.root)
    print(json.dumps({k:v for k,v in result.items() if k not in ('code','outputs')},indent=2))


if __name__=='__main__':main()
