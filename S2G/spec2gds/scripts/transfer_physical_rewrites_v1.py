#!/usr/bin/env python3
"""Qualify structural experience transfer to a real FPU alignment cone.

No model calls. Parent receiver loads are measured from actual mapped source
connectivity. Four exhaustive structural choices are implemented once; any
budget projections are replays, not independent online/model experiments.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import itertools
import json
from pathlib import Path
import shutil
import sys
import math

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
from s2g import contracts, graphs, pipeline, synthesis, verify, workspace
from s2g import fpu_alignment_transfer_v1 as task, physical_rewrite_v1 as experiments
from s2g.common import (GateError, digest, files_manifest, identity, read, require, stamp,
                        tree_files, verify_manifest, write, ys)


def sealed(path, data):
    data['report_sha256'] = identity(data); write(path, data); return data


def checked(path):
    r = read(path)
    require(identity({k: v for k, v in r.items() if k != 'report_sha256'}) == r['report_sha256'],
            'record identity changed: ' + str(path))
    for key in ('evidence', 'inputs', 'sources', 'unit_evidence', 'normalizer_implementation'):
        if key in r: verify_manifest(r[key])
    return r


def new_root(root):
    root = Path(root).resolve()
    require(root.is_relative_to(BASE.parent) and not root.exists(), 'new output directory under S2G required')
    return root


def prepare(root, source, knowledge, context):
    root = new_root(root); original = Path(source).resolve(); kpath = Path(knowledge).resolve()
    k = checked(kpath); generation = task.transfer_plan(k)
    root.mkdir(parents=True)
    raw = root / 'source/pre_norm.v'; raw.parent.mkdir(); shutil.copyfile(original, raw)
    # Execution will only read the archived copy, never depend on RTL outside S2G.
    ctx = read(context); ctx.pop('typed_rules', None); ctx.pop('typed_guard', None)
    ctx.update(candidate_budget=4, tool_run_budget=4, timeout_s=300, threads=1)
    write(root / 'context.json', ctx)
    generation.update(source_knowledge_file=str(kpath), source_knowledge_file_sha256=digest(kpath),
                      target_source_sha256=digest(raw), target_measurements_visible=False, created_at=stamp())
    sealed(root / 'generation-plan.json', generation)
    frozen = root / 'frozen'; frozen.mkdir()
    for name in ['base'] + generation['priority']:
        folder = root / 'candidates' / name; folder.mkdir(parents=True)
        rtl, regions = task.render(raw.read_text(), name)
        (folder / 'rtl.v').write_text(rtl)
        regions['rtl_sha256'] = digest(folder / 'rtl.v'); write(folder / 'regions.json', regions)
    shutil.copyfile(root / 'candidates/base/rtl.v', frozen / 'reference.v')
    (frozen / 'tb.v').write_text(task.testbench()); write(frozen / 'spec.json', task.spec())
    contracts.validate_spec(task.spec())
    sources = tree_files(BASE / 's2g') + [Path(__file__)]
    sources += tree_files(ctx['graph_parser_dir'])
    sources += [Path(ctx['tools'][n]) for n in ('yosys', 'openroad', 'iverilog', 'vvp')]
    sources += [Path(ctx['tools']['yosys']).with_name('yosys-abc')]
    sources += [Path(ctx['platform_dir']) / ctx[n] for n in ('liberty', 'tech_lef', 'cell_lef')]
    return sealed(root / 'prepare.json', {'schema': task.SCHEMA + '.prepare', 'created_at': stamp(),
        'source_origin': str(original), 'archived_source_sha256': digest(raw),
        'knowledge_receipt': generation['source_knowledge_sha256'],
        'scheduling': {'max_new_physical_runs': 4, 'workers': 2, 'model_calls': 0, 'area_cap_ratio': 1.25},
        'clock_rule': 'golden-only T=ceil_0.1ns(max(D/0.8,D+0.5)), D=50ns-golden worst slack; same loads for all',
        'boundary': 'original pre_norm opa/opb to internal adj_op_out_sft; sequential parent used only for connectivity',
        'io_timing': '0.1ns max and 0.02ns min IO delays, BUF_X1 driving cell: engineering assumptions, not measured system constraints',
        'sources': files_manifest(sources), 'inputs': files_manifest(tree_files(root)),
        'scope': 'deterministic structural generation transfer; no learned predictor, full-FPU or LLM efficacy claim'})


def parent_loads(root):
    root = Path(root).resolve(); checked(root / 'prepare.json')
    ctx = read(root / 'context.json'); run = root / 'parent-context'
    require(not run.exists(), 'parent context already started'); run.mkdir()
    lib = Path(ctx['platform_dir']) / ctx['liberty']
    # ABC can absorb the internal boundary entirely. Expose it as an analysis
    # input before mapping the receiving parent logic; no keep/dont_touch is
    # added to any candidate or its actual implementation flow.
    script = (f'read_verilog {ys(root / "source/pre_norm.v")}\nhierarchy -top pre_norm\nproc\n'
              f'expose -input pre_norm/w:{task.TARGET}\nsynth -top pre_norm -flatten\n')
    script += f'dfflibmap -liberty {ys(lib)}\nabc -liberty {ys(lib)}\nclean\nread_liberty -lib {ys(lib)}\n'
    script += f'check -assert\nwrite_json {ys(run / "mapped.json")}\n'
    verify.yosys_script(ctx, run, 'parent', script)
    db = graphs.parser(ctx, 'liberty').load_liberty_db([str(lib)])
    report = task.actual_loads(read(run / 'mapped.json'), db)
    report.update(created_at=stamp(), parent_functional_qualification='NOT_PERFORMED; connectivity extraction only',
                  partition='original parent with adj_op_out_sft exposed as an analysis input before mapping its receiving logic',
                  unpartitioned_flat_load_claim=False,
                  source_sha256=digest(root / 'source/pre_norm.v'),
                  evidence=files_manifest(tree_files(run) + [root / 'source/pre_norm.v', lib]))
    sealed(root / 'actual-loads.json', report)
    print('Actual receiver loads fF', min(x['load_ff'] for x in report['bits']), max(x['load_ff'] for x in report['bits']), flush=True)
    return report


def measure(root, folder, ctx, spec):
    run = folder / 'run-000'; require(not run.exists(), 'candidate already measured'); run.mkdir()
    result = {'functional': 'NOT_RUN', 'mapped_proof': 'NOT_RUN', 'status': 'FAIL'}
    try:
        result['functional'] = verify.functional(root, run, folder / 'rtl.v', spec, ctx)['status']
        result['mapped_proof'] = verify.synth(root, run, folder / 'rtl.v', spec, ctx)['mapped_proof']
        ev = synthesis.collect(root, run, spec, ctx, digest(folder / 'rtl.v'))
        require(ev['timing']['status'] == 'VALID' and ev['metrics']['mapped_area']['status'] == 'VALID', 'invalid evidence')
        result.update(status='PASS', fingerprint=ev['structure']['fingerprint'],
                      synth_area_um2=ev['metrics']['mapped_area']['value'],
                      synth_setup_ws_ns=ev['metrics']['setup_ws']['value'],
                      logic_depth=ev['metrics']['logic_depth']['value'])
    except (GateError, OSError, KeyError, ValueError) as error:
        result['error'] = str(error)
    result['evidence'] = files_manifest(tree_files(run) + [folder / 'rtl.v'])
    write(run / 'observation.json', result)
    return result


def qualify(root):
    root = Path(root).resolve(); plan = checked(root / 'prepare.json'); loads = checked(root / 'actual-loads.json')
    gen = checked(root / 'generation-plan.json'); ctx = read(root / 'context.json'); spec = read(root / 'frozen/spec.json')
    calibration = root / 'calibration'; require(not calibration.exists(), 'calibration already started')
    frozen = calibration / 'frozen'; frozen.mkdir(parents=True)
    for name in ('reference.v', 'tb.v', 'spec.json'): shutil.copyfile(root / 'frozen' / name, frozen / name)
    (frozen / 'constraints.sdc').write_text(task.sdc(loads, 50.0))
    candidate = calibration / 'candidate'; candidate.mkdir(); shutil.copyfile(frozen / 'reference.v', candidate / 'rtl.v')
    cal = measure(calibration, candidate, ctx, spec); require(cal['status'] == 'PASS', 'golden calibration failed')
    d = 50.0 - cal['synth_setup_ws_ns']; period = math.ceil(max(d/.8, d+.5)*10) / 10
    require(0 < period < 50, 'invalid golden-only clock selection')
    (root / 'frozen/constraints.sdc').write_text(task.sdc(loads, period))
    rows = {}
    for name in ['base'] + gen['priority']:
        row = measure(root, root / 'candidates' / name, ctx, spec)
        row.update(candidate_id=name, config=task.CONFIGS[name], rtl_sha256=digest(root / 'candidates' / name / 'rtl.v'))
        rows[name] = row; print('qualified', name, row, flush=True)
    require(all(row['status'] == 'PASS' for row in rows.values()), 'candidate qualification failed')
    classes = {}
    for name, row in rows.items(): classes.setdefault(row['fingerprint'], []).append(name)
    # Qualify the source-cone extraction against an independent integer oracle
    # and reject a real selection mutation with both simulation and SAT.
    negative = root / 'negative-control'; negative.mkdir()
    bad = negative / 'wrong.v'; text = (root / 'frozen/reference.v').read_text()
    require('expa > expb' in text, 'expected original comparison missing')
    bad.write_text(text.replace('expa > expb', 'expa < expb', 1))
    sim_rejected = sat_rejected = False
    try: verify.functional(root, negative, bad, spec, ctx)
    except GateError:
        log = negative / 'candidate_sim.log'; sim_rejected = log.exists() and 'failures=0' not in log.read_text()
    try: verify.proof(ctx, negative, 'negative_sat', root / 'frozen/reference.v', bad, spec['top'])
    except GateError: sat_rejected = 'proof did fail' in (negative / 'negative_sat.log').read_text().lower()
    require(sim_rejected and sat_rejected, 'negative control was not rejected by both gates')
    return sealed(root / 'qualification.json', {'schema': task.SCHEMA + '.qualification', 'status': 'PASS',
        'period_ns': period, 'calibration': cal, 'rows': rows, 'fingerprint_classes': list(classes.values()),
        'negative_control': {'simulation_rejected': sim_rejected, 'sat_rejected': sat_rejected},
        'generation_plan_sha256': gen['report_sha256'], 'load_report_sha256': loads['report_sha256'],
        'scope': plan['scope'], 'evidence': files_manifest(tree_files(root))})


def prepare_route(root, output):
    root = Path(root).resolve(); out = new_root(output); checked(root / 'prepare.json')
    q = checked(root / 'qualification.json'); require(q['status'] == 'PASS' and len(q['fingerprint_classes']) > 1, 'no distinct validated structures')
    out.mkdir(parents=True); ctx = read(root / 'context.json'); write(out / 'context.json', ctx)
    specpath = out / 'spec.json'; write(specpath, read(root / 'frozen/spec.json'))
    # Explicit development extraction review; never represent this as user attestation.
    contracts.review(specpath, 'programmatic real-source combinational-cone development adapter', identity(read(specpath)), demo=True)
    ws = out / 'workspace'; frozen = root / 'frozen'
    workspace.init(ws, specpath, frozen / 'reference.v', frozen / 'tb.v', frozen / 'constraints.sdc', out / 'context.json')
    ids = {}
    for name in ('base', 'A', 'B', 'AB'):
        parent = ids.get('A' if name == 'AB' else 'base')
        ids[name] = workspace.add(ws, root / 'candidates' / name / 'rtl.v', parent,
            {'op': 'real_fpu_alignment_rewrite', 'config': task.CONFIGS[name], 'name': name})['id']
    return sealed(out / 'route-plan.json', {'schema': task.SCHEMA + '.route-plan', 'qualification_root': str(root),
        'qualification_sha256': q['report_sha256'], 'created_at': stamp(), 'candidates': ids,
        'max_runs': 4, 'workers': 2, 'threads_per_run': 1, 'repeats': 1, 'model_calls': 0,
        'objective': 'maximum accepted routed setup worst slack at final area <=1.25 * golden final area',
        'area_cap_ratio': 1.25, 'final_confirmation': 'NOT_SCHEDULED; development transfer probe only',
        'inputs': files_manifest([root / 'qualification.json', root / 'generation-plan.json', ws / 'freeze.json'] + tree_files(ws / 'frozen')),
        'sources': files_manifest(tree_files(BASE / 's2g') + [Path(__file__)])})


def run_route(root):
    root = Path(root).resolve(); plan = checked(root / 'route-plan.json'); ws = root / 'workspace'
    require(not any((ws / 'candidates').glob('*/run-*')), 'batch already started; no automatic resubmission')
    write(root / 'started.json', {'created_at': stamp(), 'plan': plan['report_sha256']})
    results = {}
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = {pool.submit(pipeline.evaluate, ws, cid): name for name, cid in plan['candidates'].items()}
        for future in as_completed(futures):
            name = futures[future]
            try: results[name] = future.result()
            except Exception as error: results[name] = {'status': 'FAILED', 'error': str(error)}
            write(root / 'progress.json', results); print('physical', name, results[name]['status'], flush=True)
    return report(root)


def report(root):
    root = Path(root).resolve(); plan = checked(root / 'route-plan.json')
    source = Path(plan['qualification_root']); q = checked(source / 'qualification.json')
    gen = checked(source / 'generation-plan.json'); rows = {}; evidence = []
    for name, cid in plan['candidates'].items():
        run = root / 'workspace/candidates' / cid / 'run-000'
        require((run / 'ledger.json').exists(), 'candidate physical run missing')
        ledger = read(run / 'ledger.json'); require(ledger['status'] in ('COMPLETE', 'FAILED'), 'physical batch is not terminal')
        verify_manifest(read(run / 'evidence.json')['files'])
        row = dict(q['rows'][name]); row.update(routed_area_um2=None, routed_setup_ws_ns=None, acceptance=None)
        row['physical_status'] = 'NOT_MEASURED'; row['physical_run'] = str(run)
        if (run / 'risk.json').exists():
            risk = read(run / 'risk.json')
            if risk.get('parasitics', {}).get('provenance') == 'detailed_route_extraction':
                row.update(routed_area_um2=risk['area_um2'], routed_setup_ws_ns=risk['setup_ws'], physical_status='MEASURED_EXTRACTED')
        row['acceptance'] = read(run / 'acceptance.json')['status']
        row['functional'] = ledger.get('functional', {}).get('status', 'NOT_RUN')
        row['mapped_proof'] = ledger.get('synthesis', {}).get('mapped_proof', 'NOT_RUN')
        row['postroute_proof'] = ledger.get('postroute_equivalence', {}).get('status', 'NOT_RUN')
        row['elapsed_s'] = ledger.get('elapsed_s'); row['error'] = ledger.get('error')
        current = read(run / 'synthesis_evidence.json') if (run / 'synthesis_evidence.json').exists() else {}
        require(not current or current['structure']['fingerprint'] == row['fingerprint'], 'physical-run synthesis structure changed')
        rows[name] = row; evidence += [run / n for n in ('evidence.json', 'ledger.json', 'acceptance.json', 'risk.json')]
    baseline = rows['base']; area = baseline['routed_area_um2']; require(experiments.finite(area), 'baseline area unavailable')
    cap = plan['area_cap_ratio'] * area
    synth_cap = plan['area_cap_ratio'] * baseline['synth_area_um2']
    synth_priority = sorted([n for n in ('A', 'AB', 'B') if rows[n]['synth_area_um2'] <= synth_cap],
                            key=lambda n: (-rows[n]['synth_setup_ws_ns'], n))
    projections = []
    for budget in (1, 2):
        for method, priority in [('historical_physical_knowledge', gen['priority']), ('target_synthesis_screen_and_rank', synth_priority)]:
            projections.append(dict(method=method, **task.replay(rows, priority, budget, cap)))
    random = [task.replay(rows, list(p), budget, cap) for budget in (1, 2) for p in itertools.permutations(('A', 'AB', 'B'))]
    with (root / 'summary.csv').open('w', newline='') as stream:
        fields = ['candidate', 'synth_area_um2', 'synth_setup_ws_ns', 'routed_area_um2', 'routed_setup_ws_ns', 'acceptance']
        writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader()
        for name in ('base', 'A', 'B', 'AB'): writer.writerow(dict(candidate=name, **{k: rows[name].get(k) for k in fields[1:]}))
    eligible = [n for n in rows if rows[n]['acceptance'] == 'ACCEPTED' and experiments.finite(rows[n]['routed_area_um2']) and
                rows[n]['routed_area_um2'] <= cap and experiments.finite(rows[n]['routed_setup_ws_ns'])]
    winner = max(eligible, key=lambda n: rows[n]['routed_setup_ws_ns']) if eligible else None
    return sealed(root / 'report.json', {'schema': task.SCHEMA + '.physical-report',
        'status': 'PASS' if all(r['physical_status'] == 'MEASURED_EXTRACTED' and r['postroute_proof'] == 'PASS' for r in rows.values()) else 'INCOMPLETE',
        'rows': rows, 'area_cap_um2': cap, 'winner': winner, 'generation_priority': gen['priority'],
        'target_synthesis_priority': synth_priority,
        'first_choice_changed': bool(synth_priority) and gen['priority'][0] != synth_priority[0],
        'projections': projections, 'random_permutation_projections': random,
        'projected_budget_semantics': 'nonbaseline candidate backend queries; one common baseline; all failures and over-area queries charged',
        'projection_scope': 'exact four-record table replays, not independently executed online/model runs; synthesis rank had all four syntheses available',
        'oracle': winner, 'physical_runs': 4, 'model_calls': 0,
        'knowledge_source_sha256': gen['source_knowledge_sha256'],
        'generation_plan_sha256': gen['report_sha256'], 'route_plan_sha256': plan['report_sha256'],
        'evidence': files_manifest(evidence + [root / 'route-plan.json', root / 'summary.csv', source / 'generation-plan.json']),
        'scope': 'single real-source combinational cone with measured parent pin loads; no whole-FPU, learned predictor, or LLM claim'})


def main():
    parser = argparse.ArgumentParser(description=__doc__); sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('prepare'); p.add_argument('--root', required=True); p.add_argument('--source', required=True)
    p.add_argument('--knowledge', required=True); p.add_argument('--context', default=str(BASE / 'configs/local-nangate45.json'))
    for name in ('parent-loads', 'qualify', 'run-route', 'report'):
        p = sub.add_parser(name); p.add_argument('--root', required=True)
    p = sub.add_parser('prepare-route'); p.add_argument('--root', required=True); p.add_argument('--out', required=True)
    a = parser.parse_args()
    try:
        if a.command == 'prepare': r = prepare(a.root, a.source, a.knowledge, a.context)
        elif a.command == 'parent-loads': r = parent_loads(a.root)
        elif a.command == 'qualify': r = qualify(a.root)
        elif a.command == 'prepare-route': r = prepare_route(a.root, a.out)
        elif a.command == 'run-route': r = run_route(a.root)
        else: r = report(a.root)
        print(json.dumps({k: r[k] for k in ('schema', 'status', 'report_sha256', 'winner', 'first_choice_changed') if k in r}, indent=2))
        return 1 if r.get('status') in ('FAIL', 'INCOMPLETE') else 0
    except (GateError, OSError, ValueError, KeyError) as error:
        print(str(error), file=sys.stderr); return 2


if __name__ == '__main__': raise SystemExit(main())
