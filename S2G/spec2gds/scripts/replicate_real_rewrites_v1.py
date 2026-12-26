#!/usr/bin/env python3
"""Bounded, offline, independent-source and detailed-router-seed replication.

prepare qualifies all binary domains, extracts parent receiver loads, selects
clocks from golden synthesis only, then freezes all routes before running any.
run resumes only jobs never started; failed/interrupted jobs are not retried.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import json
import math
from pathlib import Path
import re
import shutil
import sys

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
from s2g import contracts, graphs, pipeline, verify, workspace
from s2g import real_shift_cases_v1 as task
from s2g.common import GateError, digest, files_manifest, identity, read, require, stamp, tree_files, write, ys
from transfer_physical_rewrites_v1 import checked, measure, new_root, sealed

SEEDS = (17, 23, 47)
EXTERNAL = Path('/data1/zhangdy/RTL/external_benchmarks_nangate45_expand_success_rtl_2026-04-12')
ORIGINS = {
    'picorv32': [EXTERNAL / 'picorv32_core/rtl/picorv32.v'],
    'axispacker': [EXTERNAL / 'wb2axip_axispacker/rtl/axispacker.v', EXTERNAL / 'wb2axip_axispacker/rtl/skidbuffer.v'],
}


def qualify_new(root, case, context):
    root.mkdir(parents=True)
    c = task.CASES[case]; ctx = read(context)
    ctx.pop('typed_rules', None); ctx.pop('typed_guard', None)
    ctx.update(threads=1, timeout_s=600, candidate_budget=len(c['names']), tool_run_budget=len(c['names']))
    write(root / 'context.json', ctx)
    source = root / 'source'; source.mkdir()
    for origin in ORIGINS[case]: shutil.copyfile(origin, source / origin.name)
    raw = (source / ORIGINS[case][0].name).read_text()
    frozen = root / 'frozen'; frozen.mkdir()
    for name in c['names']:
        folder = root / 'candidates' / name; folder.mkdir(parents=True)
        (folder / 'rtl.v').write_text(task.render(case, raw, name))
    shutil.copyfile(root / 'candidates/base/rtl.v', frozen / 'reference.v')
    (frozen / 'tb.v').write_text(task.testbench(case))
    spec = task.spec(case); contracts.validate_spec(spec); write(frozen / 'spec.json', spec)
    parent = root / 'parent-context'; parent.mkdir()
    lib = Path(ctx['platform_dir']) / ctx['liberty']
    script = 'read_verilog ' + ' '.join(ys(p) for p in sorted(source.glob('*.v'))) + '\n'
    if case == 'picorv32': script += 'chparam -set BARREL_SHIFTER 1 picorv32\n'
    script += (f"hierarchy -top {c['parent']}\nproc\nexpose -input {c['parent']}/w:{c['target']}\n"
               f"synth -top {c['parent']} -flatten\ndfflibmap -liberty {ys(lib)}\nabc -liberty {ys(lib)}\n"
               f"clean\nread_liberty -lib {ys(lib)}\ncheck -assert\nwrite_json {ys(parent / 'mapped.json')}\n")
    verify.yosys_script(ctx, parent, 'parent', script)
    db = graphs.parser(ctx, 'liberty').load_liberty_db([str(lib)])
    loads = task.actual_loads(case, read(parent / 'mapped.json'), db)
    loads.update(parent_functional_qualification='NOT_PERFORMED; connectivity only',
                 parent_parameters={'BARREL_SHIFTER': 1} if case == 'picorv32' else {'C_AXIS_DATA_WIDTH': 32},
                 evidence=files_manifest(tree_files(source) + tree_files(parent) + [lib]))
    sealed(root / 'actual-loads.json', loads)
    calibration = root / 'calibration'; (calibration / 'frozen').mkdir(parents=True)
    for p in frozen.iterdir(): shutil.copyfile(p, calibration / 'frozen' / p.name)
    (calibration / 'frozen/constraints.sdc').write_text(task.sdc(case, loads, 50))
    folder = calibration / 'candidate'; folder.mkdir(); shutil.copyfile(frozen / 'reference.v', folder / 'rtl.v')
    cal = measure(calibration, folder, ctx, spec); require(cal['status'] == 'PASS', 'golden calibration failed')
    delay = 50 - cal['synth_setup_ws_ns']; period = math.ceil(max(delay/.8, delay+.5)*10)/10
    require(0 < period < 50, 'invalid clock calibration')
    (frozen / 'constraints.sdc').write_text(task.sdc(case, loads, period))
    rows = {}
    for name in c['names']:
        rows[name] = measure(root, root / 'candidates' / name, ctx, spec)
        print('qualified', case, name, {k: rows[name].get(k) for k in ('status', 'synth_area_um2', 'synth_setup_ws_ns', 'error')}, flush=True)
    require(all(r['status'] == 'PASS' for r in rows.values()), 'candidate qualification failed')
    negative = root / 'negative-control'; negative.mkdir()
    text = (frozen / 'reference.v').read_text()
    token, mutant = ('>>>', '>>') if case == 'picorv32' else ('mid_fill * 8', 'mid_fill * 4')
    require(token in text, 'mutation site absent'); bad = negative / 'wrong.v'; bad.write_text(text.replace(token, mutant, 1))
    sim_rejected = sat_rejected = False
    try: verify.functional(root, negative, bad, spec, ctx)
    except GateError:
        p = negative / 'candidate_sim.log'
        sim_rejected = p.exists() and bool(re.search(r'failures=[1-9][0-9]*', p.read_text()))
    try: verify.proof(ctx, negative, 'negative_sat', frozen / 'reference.v', bad, spec['top'])
    except GateError: sat_rejected = 'proof did fail' in (negative / 'negative_sat.log').read_text().lower()
    require(sim_rejected and sat_rejected, 'negative control not caught by both gates')
    # Only merge when the emitted canonical mapped Verilog is byte-identical
    # too. A structural fingerprint alone is not an identity proof.
    classes = {}
    for name, row in rows.items():
        key = (row['fingerprint'], digest(root / 'candidates' / name / 'run-000/mapped.v'))
        classes.setdefault(key, []).append(name)
    return sealed(root / 'qualification.json', dict(case=case, period_ns=period, rows=rows,
        fingerprint_classes=list(classes.values()), calibration=cal,
        negative_control=dict(simulation_rejected=sim_rejected, sat_rejected=sat_rejected),
        source_origins=[str(p) for p in ORIGINS[case]],
        evidence=files_manifest(tree_files(root))))


def prepare(output, context, fpu):
    root = new_root(output); root.mkdir(parents=True)
    # Record design/action/seed choices before even new-source qualification.
    sealed(root / 'intent.json', dict(created_at=stamp(), seeds=list(SEEDS),
        cases={'fpu': ['base', 'A', 'B', 'AB'], **{k: v['names'] for k, v in task.CASES.items()}},
        area_cap_ratio=1.25, baseline_paired_by_seed=True, max_physical_runs=33, workers=4, model_calls=0,
        primary_check='fixed B (MSB-first shared shift) against native base in every family and seed',
        secondary_check='all finite alternatives; report each fixed alternative, not only per-seed winners',
        evidence_scope='development replication; FPU already inspected; new families not an unseen statistical test',
        benefit_threshold_ps=1, threshold_scope='descriptive practical tolerance, not statistical significance',
        seed_scope='OR_SEED controls detailed routing only; no independent placement claim',
        clock_rule='golden only: ceil_0.1ns(max(D/0.8,D+0.5)), D=50ns-golden constrained synthesis slack',
        floorplan_rule='golden only: square at 25% utilization, rounded upward to 1.4um and minimum40um',
        io_scope='assumed .1/.02ns IO and BUF_X1 driver; extracted parent receiving-pin caps, no external wires'))
    for case in task.CASES: qualify_new(root / 'qualification' / case, case, context)
    fpu = Path(fpu).resolve(); checked(fpu / 'qualification/qualification.json')
    designs = {'fpu': fpu / 'qualification', **{c: root / 'qualification' / c for c in task.CASES}}
    jobs = []; design_records = {}
    for case, qualification in designs.items():
        q = checked(qualification / 'qualification.json'); ctx = read(qualification / 'context.json')
        ctx.update(threads=1, timeout_s=600)
        classes = q['fingerprint_classes']; representatives = [g[0] for g in classes]
        aliases = {n: g[0] for g in classes for n in g}
        ctx.update(candidate_budget=len(representatives), tool_run_budget=len(representatives))
        area = q['rows']['base']['synth_area_um2']
        side = round(max(40, math.ceil(math.sqrt(area/.25)/1.4)*1.4), 6)
        ctx.update(core_area=[10, 10, round(10+side, 6), round(10+side, 6)],
                   die_area=[0, 0, round(20+side, 6), round(20+side, 6)])
        design_records[case] = dict(qualification_root=str(qualification),
            qualification_sha256=q['report_sha256'], aliases=aliases, representatives=representatives,
            synth_rows=q['rows'], core_side_um=side, period_ns=q['period_ns'])
        for seed in SEEDS:
            folder = root / 'physical' / case / str(seed); folder.mkdir(parents=True)
            ctx['route_seed'] = seed; write(folder / 'context.json', ctx)
            specpath = folder / 'spec.json'; write(specpath, read(qualification / 'frozen/spec.json'))
            contracts.review(specpath, 'programmatic independent-source development-cone adapter', identity(read(specpath)), demo=True)
            frozen = qualification / 'frozen'; ws = folder / 'workspace'
            workspace.init(ws, specpath, frozen / 'reference.v', frozen / 'tb.v', frozen / 'constraints.sdc', folder / 'context.json')
            for name in representatives:
                cid = workspace.add(ws, qualification / 'candidates' / name / 'rtl.v', None,
                                    dict(op='independent_real_shift_replication', name=name, case=case))['id']
                jobs.append(dict(case=case, seed=seed, name=name, workspace=str(ws), cid=cid))
    require(len(jobs) <= 33, 'physical budget exceeded')
    plan = dict(schema='s2g.real-rewrite-replication.v1', created_at=stamp(), jobs=jobs, designs=design_records,
        seeds=list(SEEDS), workers=4, max_runs=len(jobs), model_calls=0, area_cap_ratio=1.25,
        identity=files_manifest([root / 'intent.json'] + [p for p in root.glob('physical/*/*/workspace/freeze.json')]),
        sources=files_manifest(tree_files(BASE / 's2g') + [Path(__file__), BASE / 'scripts/transfer_physical_rewrites_v1.py']),
        inputs=files_manifest([d / 'qualification.json' for d in designs.values()]))
    sealed(root / 'plan.json', plan)
    print('FROZEN', len(jobs), 'routes', {k: v['aliases'] for k, v in design_records.items()}, flush=True)
    return plan


def run(root):
    root = Path(root).resolve(); plan = checked(root / 'plan.json')
    # Explicitly check workspace freezes too: cached results and arbitrary
    # historical candidates are never substituted for this replication.
    from s2g.common import verify_manifest
    verify_manifest(plan['identity'])
    pending = []
    for job in plan['jobs']:
        runpath = Path(job['workspace']) / 'candidates' / job['cid'] / 'run-000'
        if not runpath.exists(): pending.append(job)
        else:
            require((runpath / 'ledger.json').exists() and read(runpath / 'ledger.json')['status'] in ('COMPLETE', 'FAILED'),
                    'interrupted run requires audit; no automatic retry: ' + str(runpath))
    with ThreadPoolExecutor(max_workers=plan['workers']) as pool:
        futures = {pool.submit(pipeline.evaluate, Path(j['workspace']), j['cid']): j for j in pending}
        for future in as_completed(futures):
            j = futures[future]
            try: result = future.result()
            except Exception as error: result = dict(status='FAILED', error=str(error))
            print('ROUTED', j['case'], j['seed'], j['name'], result.get('status'), result.get('error', ''), flush=True)
    return report(root)


def report(root):
    root = Path(root).resolve(); plan = checked(root / 'plan.json'); rows = []
    from s2g.common import verify_manifest
    for j in plan['jobs']:
        p = Path(j['workspace']) / 'candidates' / j['cid'] / 'run-000'
        ledger = read(p / 'ledger.json'); require(ledger['status'] in ('COMPLETE', 'FAILED'), 'unfinished job')
        verify_manifest(read(p / 'evidence.json')['files'])
        risk = read(p / 'risk.json') if (p / 'risk.json').exists() else {}
        accepted = read(p / 'acceptance.json') if (p / 'acceptance.json').exists() else {}
        measured = risk.get('parasitics', {}).get('provenance') == 'detailed_route_extraction'
        row = dict(case=j['case'], seed=j['seed'], name=j['name'], status=ledger['status'],
                   acceptance=accepted.get('status'), area_um2=risk.get('area_um2') if measured else None,
                   slack_ns=risk.get('setup_ws') if measured else None, extracted=measured,
                   functional=ledger.get('functional', {}).get('status'),
                   mapped_proof=ledger.get('synthesis', {}).get('mapped_proof'),
                   postroute_proof=ledger.get('postroute_equivalence', {}).get('status'),
                   error=ledger.get('error'), run=str(p))
        logs = list((p / 'backend/work/logs').glob('*/*/*/5_2_route.log'))
        require(len(logs) <= 1, 'ambiguous route logs')
        row['seed_verified'] = bool(logs and re.search(r'\bdetailed_route\s[^\n]*-or_seed\s+' + str(j['seed']) + r'\b', logs[0].read_text()))
        if measured: require(row['seed_verified'], 'route seed not found in actual executed command')
        syn = plan['designs'][j['case']]['synth_rows'][j['name']]
        row.update(synth_area_um2=syn['synth_area_um2'], synth_slack_ns=syn['synth_setup_ws_ns'])
        if (p / 'synthesis_evidence.json').exists():
            require(read(p / 'synthesis_evidence.json')['structure']['fingerprint'] == syn['fingerprint'], 'synthesis structure changed')
        rows.append(row)
    for row in rows:
        base = next(r for r in rows if r['case'] == row['case'] and r['seed'] == row['seed'] and r['name'] == 'base')
        measured = row['slack_ns'] is not None and base['slack_ns'] is not None
        row['delta_slack_ps'] = (row['slack_ns']-base['slack_ns'])*1000 if measured else None
        row['delta_area_pct'] = (row['area_um2']/base['area_um2']-1)*100 if measured else None
        row['area_feasible'] = row['area_um2'] is not None and base['area_um2'] is not None and row['area_um2'] <= 1.25*base['area_um2']
        row['legal_result'] = row['acceptance'] == 'ACCEPTED' and row['area_feasible'] and measured
    comparisons = []
    for case, d in plan['designs'].items():
        for name in d['representatives']:
            if name == 'base': continue
            group = [r for r in rows if r['case'] == case and r['name'] == name]
            vals = [r['delta_slack_ps'] for r in group if r['legal_result']]
            comparisons.append(dict(case=case, name=name, legal_seeds=len(vals), total_seeds=len(SEEDS),
                deltas_ps=vals, min_ps=min(vals) if vals else None, max_ps=max(vals) if vals else None,
                mean_ps=sum(vals)/len(vals) if vals else None,
                robust_positive=len(vals) == len(SEEDS) and min(vals) > 1,
                robust_negative=len(vals) == len(SEEDS) and max(vals) < -1))
    with (root / 'summary.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    return sealed(root / 'report.json', dict(schema='s2g.real-rewrite-replication.v1.report',
        plan_sha256=plan['report_sha256'], rows=rows, fixed_candidate_comparisons=comparisons,
        evidence=files_manifest([Path(r['run']) / n for r in rows for n in ('ledger.json', 'evidence.json')]),
        scope='three source families, three detailed-route seeds, fixed finite structural choices; no learned or LLM generation claim'))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['prepare', 'run', 'report']); p.add_argument('--root', required=True)
    p.add_argument('--context', default=str(BASE / 'configs/local-nangate45.json'))
    p.add_argument('--fpu', default=str(BASE.parent / 'data/experiments/fpu_alignment_transfer_v1'))
    a = p.parse_args()
    result = prepare(a.root, a.context, a.fpu) if a.command == 'prepare' else globals()[a.command](a.root)
    print('DONE', result['report_sha256'], flush=True)
