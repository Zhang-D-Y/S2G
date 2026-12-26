#!/usr/bin/env python3
"""Qualify complete structural interventions and trace existing routed evidence.

smoke: TB + RTL SAT + mapped SAT + constrained synthesis STA, without routing.
trace: read an existing final ODB/SPEF, write only a new sidecar, never place/route.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import sys

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
from s2g import physical_rewrite_v1 as knowledge, selection_shift_v1 as fixture, synthesis, verify
from s2g.common import (GateError, checked_job, digest, files_manifest, identity, read,
                        require, stamp, tcl, tree_files, verify_manifest, write, ys)


def new_root(path):
    path = Path(path).resolve()
    require(path.is_relative_to(BASE.parent) and not path.exists(), 'output must be a new directory under S2G')
    return path


def prepare(root, width, context):
    root = new_root(root)
    ctx = read(context)
    ctx.pop('typed_guard', None); ctx.pop('typed_rules', None)
    ctx.update(timeout_s=120, candidate_budget=4, tool_run_budget=4)
    root.mkdir(parents=True)
    write(root / 'context.json', ctx)
    frozen = root / 'frozen'; frozen.mkdir()
    tb, count, exhaustive = fixture.testbench(width)
    (frozen / 'reference.v').write_text(fixture.reference(width))
    (frozen / 'tb.v').write_text(tb)
    (frozen / 'constraints.sdc').write_text(fixture.sdc())
    write(frozen / 'spec.json', fixture.spec(width, count))
    for name, config in fixture.CONFIGS.items():
        folder = root / 'candidates' / name; folder.mkdir(parents=True)
        rtl, regions = fixture.render(width, config)
        (folder / 'rtl.v').write_text(rtl)
        regions.update(rtl_sha256=digest(folder / 'rtl.v'))
        write(folder / 'regions.json', regions)
    sources = tree_files(BASE / 's2g') + [Path(__file__), Path(ctx['tools']['yosys']),
               Path(ctx['tools']['iverilog']), Path(ctx['tools']['vvp']), Path(ctx['tools']['openroad']),
               Path(ctx['tools']['yosys']).with_name('yosys-abc')]
    sources += [Path(ctx['platform_dir']) / ctx[k] for k in ('liberty', 'tech_lef', 'cell_lef')]
    sources += tree_files(ctx['graph_parser_dir'])
    record = {'schema': knowledge.VERSION + '.qualification', 'created_at': stamp(),
              'width': width, 'configurations': fixture.CONFIGS,
              'actions': {'A': 'selection before/after the variable shifter; shared/duplicated computation',
                          'B': 'LSB/MSB first order of equivalent shift stages'},
              'tb': {'checks': count, 'exhaustive': exhaustive},
              'scope': 'single synthetic development fixture; widths share lineage; no generalization claim',
              'sources': files_manifest(sources), 'inputs': files_manifest(tree_files(root)),
              'routing': 'NOT_AUTHORIZED_BY_THIS_COMMAND', 'model_calls': 0}
    record['qualification_sha256'] = identity(record)
    write(root / 'qualification.json', record)
    return record


def smoke(root):
    root = Path(root).resolve()
    manifest = read(root / 'qualification.json')
    require(identity({k: v for k, v in manifest.items() if k != 'qualification_sha256'}) ==
            manifest['qualification_sha256'], 'qualification identity changed')
    verify_manifest(manifest['sources']); verify_manifest(manifest['inputs'])
    require(not any((root / 'candidates').glob('*/run-000')), 'smoke already started; use a new output root')
    ctx = read(root / 'context.json'); spec = read(root / 'frozen/spec.json'); rows = {}
    contract = identity({'qualification': manifest['qualification_sha256'], 'spec': spec,
                         'sdc': digest(root / 'frozen/constraints.sdc')})
    for name, config in fixture.CONFIGS.items():
        folder = root / 'candidates' / name; run = folder / 'run-000'; run.mkdir()
        row = {'candidate_id': name, 'parent_id': None if name == 'base' else ('A' if name == 'AB' else 'base'),
               'contract_id': contract, 'rtl_sha256': digest(folder / 'rtl.v'), 'config': config,
               'context': {'operator': 'unsigned variable left shift', 'width': manifest['width'],
                           'input_max_delay_ns': {'a': 1.0, 'b': 1.0, 'sh': 1.0, 'sel': 3.0},
                           'clock_period_ns': 10.0, 'output_delay_ns': 2.0, 'output_load_pf': 0.005,
                           'sdc_sha256': digest(root / 'frozen/constraints.sdc'),
                           'context_sha256': identity(ctx), 'region_id': 'select_shift_dataflow'},
               'functional': 'NOT_RUN', 'mapped_proof': 'NOT_RUN', 'fingerprint': None,
               'physical_status': 'NOT_RUN', 'acceptance': None,
               'measurements': {'synth_area_um2': None, 'synth_setup_ws_ns': None,
                                'routed_area_um2': None, 'routed_setup_ws_ns': None}}
        try:
            row['functional'] = verify.functional(root, run, folder / 'rtl.v', spec, ctx)['status']
            row['mapped_proof'] = verify.synth(root, run, folder / 'rtl.v', spec, ctx)['mapped_proof']
            ev = synthesis.collect(root, run, spec, ctx, row['rtl_sha256'])
            require(ev['mapping']['status'] == 'COMPLETE' and ev['timing']['status'] == 'VALID',
                    'mapped metrics are not qualified')
            row['fingerprint'] = ev['structure']['fingerprint']
            row['measurements'].update(synth_area_um2=ev['metrics']['mapped_area']['value'],
                                       synth_setup_ws_ns=ev['metrics']['setup_ws']['value'])
            row['logic_depth'] = ev['metrics']['logic_depth']['value']
            row['cell_count'] = ev['metrics']['cell_count']['value']
            region_doc = read(folder / 'regions.json')
            regions = knowledge.bound_regions(region_doc, row['rtl_sha256'])
            structure_trace = knowledge.trace_paths(read(run / 'sta/paths.json')['checks'],
                read(run / 'mapped.json'), read(run / 'mapped.json'), read(run / 'coarse.json'),
                read(run / 'candidate.json'), spec['top'], regions)
            structure_trace.update(stage='synthesis', evidence_kind='MEASURED_SYNTHESIS',
                                   rtl_sha256=row['rtl_sha256'],
                                   region_document_sha256=digest(folder / 'regions.json'))
            write(run / 'structure-trace.json', structure_trace)
            row['status'] = 'PASS'
        except (GateError, OSError, KeyError, ValueError) as error:
            row.update(status='FAIL', error=str(error))
        row['evidence'] = files_manifest(tree_files(run) + [folder / 'rtl.v', folder / 'regions.json'])
        rows[name] = row
        write(run / 'observation.json', row)
        print(name, row['status'], row['measurements'], flush=True)
    # A deliberately inverted selector must be rejected by both the independent
    # simulator and SAT, not just by a static implementation-mirroring check.
    neg = root / 'negative-control'; neg.mkdir()
    mutant = neg / 'wrong.v'
    mutant.write_text(fixture.reference(manifest['width']).replace('sel ? b : a', 'sel ? a : b'))
    sim_rejected = sat_rejected = False
    try:
        verify.functional(root, neg, mutant, spec, ctx)
    except GateError:
        sim_rejected = (neg / 'candidate_sim.log').is_file() and 'failures=0' not in (neg / 'candidate_sim.log').read_text()
    try:
        verify.proof(ctx, neg, 'mutant_sat', root / 'frozen/reference.v', mutant, spec['top'])
    except GateError:
        sat_rejected = 'proof did fail' in (neg / 'mutant_sat.log').read_text().lower()
    pairs = []
    for name in ('A', 'B', 'AB'):
        child = rows[name]; parent = rows[child['parent_id']]
        edits = [{'dimension': key, 'before': parent['config'][key], 'after': value}
                 for key, value in child['config'].items() if parent['config'][key] != value]
        pairs.append(knowledge.comparison(parent, child, edits=edits))
    classes = {}
    for name, row in rows.items():
        if row['fingerprint']:
            classes.setdefault(row['fingerprint'], []).append(name)
    result = {'schema': knowledge.VERSION + '.smoke', 'created_at': stamp(),
              'status': 'PASS' if all(r['status'] == 'PASS' for r in rows.values()) and sim_rejected and sat_rejected else 'FAIL',
              'qualification_sha256': manifest['qualification_sha256'], 'rows': rows, 'paired_experiments': pairs,
              'fingerprint_classes': list(classes.values()),
              'distinct_fingerprints': len(classes),
              'negative_control': {'simulation_rejected': sim_rejected, 'sat_rejected': sat_rejected},
              'interaction': knowledge.interaction(rows, 'routed_setup_ws_ns'),
              'model_calls': 0, 'new_placement_routing_runs': 0,
              'physical_gain_claim': False, 'evidence': files_manifest(tree_files(root))}
    result['report_sha256'] = identity(result)
    write(root / 'smoke.json', result)
    return result


def trace(run, output, regions_path=None):
    out = new_root(output)
    root, rec, spec, ctx, results, inputs = knowledge.checked_run(run)
    run = Path(run).resolve()
    require(not out.is_relative_to(root), 'sidecar must not be inside the historical workspace')
    regions = []
    if regions_path:
        regions_path = Path(regions_path).resolve()
        regions = knowledge.bound_regions(read(regions_path), rec['rtl_hash'])
        inputs[str(regions_path)] = digest(regions_path)
    out.mkdir(parents=True)
    script = out / 'trace.tcl'; paths = out / 'paths.json'
    script.write_text('\n'.join([
        f'read_liberty {tcl(Path(ctx["platform_dir"]) / ctx["liberty"])}',
        f'read_db {tcl(run / "stages/finish/design.odb")}',
        f'read_sdc {tcl(results / "6_final.sdc")}', f'read_spef {tcl(results / "6_final.spef")}',
        'puts S2G_CHECK_SETUP_BEGIN',
        'check_setup -verbose -unconstrained_endpoints -no_clock -loops -generated_clocks',
        'puts S2G_CHECK_SETUP_END', 'puts "S2G_ENDPOINTS [llength [sta::endpoints]]"',
        f'report_checks -path_delay max -group_count 8 -endpoint_count 1 -fields {{input_pin slew cap fanout}} -format json > {tcl(paths)}',
        'puts "S2G_SETUP_WS [sta::worst_slack_cmd max]"',
        'puts "S2G_HOLD_WS [sta::worst_slack_cmd min]"',
        'puts "S2G_SETUP_TNS [sta::total_negative_slack_cmd max]"',
        f'write_verilog -remove_cells {{FILLCELL* TAPCELL*}} {tcl(out / "final.v")}',
        'puts S2G_STA_COMPLETE', '']))
    j = checked_job([ctx['tools']['openroad'], '-exit', '-no_splash', script], out, out / 'sta.log',
                    min(ctx['timeout_s'], 120), 'S2G_STA_COMPLETE')
    parsed = synthesis.parse_sta((out / 'sta.log').read_text(), paths.read_text(), j)
    require(parsed['status'] == 'VALID' and parsed['paths'], 'routed path replay is not valid constrained STA')
    verify.yosys_script(ctx, out, 'final_netlist',
                        f'read_liberty -lib {ys(Path(ctx["platform_dir"]) / ctx["liberty"])}\n'
                        f'read_verilog {ys(out / "final.v")}\nhierarchy -check -top {spec["top"]}\n'
                        f'write_json {ys(out / "final.json")}')
    result = knowledge.trace_paths(parsed['paths'], read(run / 'mapped.json'), read(out / 'final.json'),
                                   read(run / 'coarse.json'), read(run / 'candidate.json'), spec['top'], regions)
    risk = read(run / 'risk.json')
    result.update(candidate_id=rec['id'], run=run.name, rtl_sha256=rec['rtl_hash'],
                  source_workspace=str(root), source_run=str(run), created_at=stamp(),
                  evidence_kind='MEASURED_ROUTED_REPLAY', setup_ws_ns=parsed['setup_ws'] * 1e9,
                  original_setup_ws_ns=risk['setup_ws'],
                  replay_delta_ns=parsed['setup_ws'] * 1e9 - risk['setup_ws'],
                  model_calls=0, new_placement_routing_runs=0,
                  original_inputs=inputs,
                  implementation=files_manifest(tree_files(BASE / 's2g') + [Path(__file__)]),
                  output_evidence=files_manifest(tree_files(out)),
                  scope='read-only final ODB/SPEF STA replay; not a fresh implementation or causal diagnosis')
    verify_manifest(inputs)  # original files must remain unchanged after tool use
    result['report_sha256'] = identity(result)
    write(out / 'trace.json', result)
    return result


def prepare_route(qualification, output):
    """Freeze exactly four physical runs, with builtin-demo review scope only."""
    from s2g import contracts, workspace
    qualification = Path(qualification).resolve(); out = new_root(output)
    man = read(qualification / 'qualification.json'); report = read(qualification / 'smoke.json')
    require(identity({k: v for k, v in report.items() if k != 'report_sha256'}) == report['report_sha256'],
            'smoke report identity mismatch')
    require(report['status'] == 'PASS' and report['distinct_fingerprints'] == 4,
            'four verified distinct operator candidates required before routing')
    verify_manifest(man['sources']); verify_manifest(man['inputs']); verify_manifest(report['evidence'])
    require(report['qualification_sha256'] == man['qualification_sha256'], 'smoke belongs to another qualification')
    out.mkdir(parents=True)
    ctx = read(qualification / 'context.json'); ctx.update(candidate_budget=4, tool_run_budget=4, timeout_s=300)
    write(out / 'context.json', ctx)
    frozen = qualification / 'frozen'
    # Do not write a review into the completed qualification root.
    spec_path = out / 'spec.json'; write(spec_path, read(frozen / 'spec.json'))
    contracts.review(spec_path, 'builtin selection-shift operator fixture author', identity(read(spec_path)), demo=True)
    ws = out / 'workspace'
    workspace.init(ws, spec_path, frozen / 'reference.v', frozen / 'tb.v', frozen / 'constraints.sdc',
                   out / 'context.json')
    ids = {}
    for name, row in report['rows'].items():
        # JSON object order is not a parent scheduling policy; create below in fixed order.
        require(row['status'] == 'PASS', 'unqualified candidate')
    for name in fixture.CONFIGS:
        row = report['rows'][name]
        parent = ids.get(row['parent_id'])
        rec = workspace.add(ws, qualification / 'candidates' / name / 'rtl.v', parent,
                            {'op': 'selection_shift_fixture', 'name': name, 'config': row['config']})
        ids[name] = rec['id']
    plan = {'schema': knowledge.VERSION + '.route-plan', 'created_at': stamp(),
            'qualification_root': str(qualification), 'qualification_sha256': man['qualification_sha256'],
            'smoke_report_sha256': report['report_sha256'], 'candidates': ids,
            'max_tool_runs': 4, 'max_workers': 2, 'repeats': 1, 'model_calls': 0,
            'objective': {'primary': 'maximum measured final-route setup worst slack among accepted candidates',
                          'area_cap': '1.25 times measured base final-route area',
                          'area_cap_ratio': 1.25,
                          'scope': 'declared engineering allowance for operator qualification; no tuning sweep'},
            'final_confirmation': 'NOT_SCHEDULED; development experiment, not confirmed optimization claim',
            'schedule': 'route every qualified configuration, regardless of synthesis ranking',
            'inputs': files_manifest([qualification / 'qualification.json', qualification / 'smoke.json',
                                     ws / 'freeze.json', out / 'context.json'] + tree_files(ws / 'frozen')),
            'implementation': files_manifest(tree_files(BASE / 's2g') + [Path(__file__)])}
    plan['plan_sha256'] = identity(plan); write(out / 'route-plan.json', plan)
    return plan


def run_route(root):
    from s2g import pipeline
    root = Path(root).resolve(); plan = read(root / 'route-plan.json')
    require(identity({k: v for k, v in plan.items() if k != 'plan_sha256'}) == plan['plan_sha256'],
            'route plan identity mismatch')
    verify_manifest(plan['inputs']); verify_manifest(plan['implementation'])
    ws = root / 'workspace'
    require(not any((ws / 'candidates').glob('*/run-*')), 'route batch already started; no automatic resubmission')
    write(root / 'route-started.json', {'started_at': stamp(), 'plan_sha256': plan['plan_sha256']})
    outcomes = {}
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = {pool.submit(pipeline.evaluate, ws, cid): name for name, cid in plan['candidates'].items()}
        for future in as_completed(futures):
            name = futures[future]
            try:
                outcomes[name] = future.result()
            except Exception as error:
                outcomes[name] = {'status': 'FAILED', 'error': str(error)}
            write(root / 'route-progress.json', outcomes)
            print('routed', name, outcomes[name]['status'], flush=True)
    source = read(Path(plan['qualification_root']) / 'smoke.json'); rows = {}
    for name, cid in plan['candidates'].items():
        row = dict(source['rows'][name]); run = ws / 'candidates' / cid / 'run-000'
        row['measurements'] = dict(row['measurements'])
        row['context'] = dict(row['context'], physical_context_sha256=identity(read(root / 'context.json')),
                              route_plan_sha256=plan['plan_sha256'])
        row.update(physical_status='NOT_MEASURED', acceptance=None,
                   contract_id=identity([plan['plan_sha256'], digest(ws / 'freeze.json')]),
                   tool_outcome=outcomes[name], physical_candidate_id=cid)
        ledger = read(run / 'ledger.json') if (run / 'ledger.json').is_file() else {}
        if (run / 'risk.json').is_file():
            risk = read(run / 'risk.json')
            if risk.get('parasitics', {}).get('provenance') == 'detailed_route_extraction':
                row['physical_status'] = 'MEASURED_EXTRACTED'
                row['measurements'].update(routed_area_um2=risk['area_um2'], routed_setup_ws_ns=risk['setup_ws'])
        if (run / 'acceptance.json').is_file():
            row['acceptance'] = read(run / 'acceptance.json')['status']
        row['functional'] = ledger.get('functional', {}).get('status', 'NOT_RUN')
        row['mapped_proof'] = ledger.get('synthesis', {}).get('mapped_proof', 'NOT_RUN')
        row['postroute_proof'] = ledger.get('postroute_equivalence', {}).get('status', 'NOT_RUN')
        row['elapsed_s'] = ledger.get('elapsed_s')
        row['physical_evidence'] = files_manifest([run / n for n in
            ('ledger.json', 'risk.json', 'acceptance.json', 'evidence.json')])
        row['evidence'] = dict(row['evidence'], **row['physical_evidence'])
        rows[name] = row
    area = rows['base']['measurements']['routed_area_um2']
    cap = area * plan['objective']['area_cap_ratio'] if knowledge.finite(area) else None
    eligible = []
    for name, row in rows.items():
        area = row['measurements']['routed_area_um2']; slack = row['measurements']['routed_setup_ws_ns']
        row['objective_feasible'] = (row['acceptance'] == 'ACCEPTED' and cap is not None and
                                     knowledge.finite(area) and area <= cap and knowledge.finite(slack))
        if row['objective_feasible']:
            eligible.append(name)
    winner = max(eligible, key=lambda name: (rows[name]['measurements']['routed_setup_ws_ns'], name)) if eligible else None
    pairs = []
    for name in ('A', 'B', 'AB'):
        child = rows[name]; parent = rows[child['parent_id']]
        pairs.append(knowledge.comparison(parent, child, edits=[
            {'dimension': key, 'before': parent['config'][key], 'after': value}
            for key, value in child['config'].items() if parent['config'][key] != value]))
    report = {'schema': knowledge.VERSION + '.routed-experiment', 'created_at': stamp(),
              'plan_sha256': plan['plan_sha256'], 'rows': rows, 'paired_experiments': pairs,
              'status': 'PASS' if all(r['physical_status'] == 'MEASURED_EXTRACTED' and
                                    r['postroute_proof'] == 'PASS' for r in rows.values()) else 'INCOMPLETE',
              'area_cap_um2': cap, 'winner': winner,
              'interaction': knowledge.interaction(rows, 'routed_setup_ws_ns'),
              'new_placement_routing_runs': len(list((ws / 'candidates').glob('*/run-*'))), 'model_calls': 0,
              'scope': 'four fully measured structures in one synthetic development fixture; no model/search/transfer claim',
              'evidence': files_manifest([root / 'route-plan.json', root / 'route-progress.json'] +
                         [Path(p) for row in rows.values() for p in row['physical_evidence']])}
    report['report_sha256'] = identity(report); write(root / 'routed-experiment.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    p = commands.add_parser('prepare'); p.add_argument('--root', required=True)
    p.add_argument('--width', type=int, default=8)
    p.add_argument('--context', type=Path, default=BASE / 'configs/local-nangate45.json')
    p = commands.add_parser('smoke'); p.add_argument('--root', required=True)
    p = commands.add_parser('trace'); p.add_argument('--run', required=True); p.add_argument('--out', required=True)
    p.add_argument('--regions', type=Path)
    p = commands.add_parser('prepare-route'); p.add_argument('--qualification', required=True); p.add_argument('--out', required=True)
    p = commands.add_parser('run-route'); p.add_argument('--root', required=True)
    args = parser.parse_args()
    try:
        if args.command == 'prepare':
            result = prepare(args.root, args.width, args.context)
        elif args.command == 'smoke':
            result = smoke(args.root)
        elif args.command == 'prepare-route':
            result = prepare_route(args.qualification, args.out)
        elif args.command == 'run-route':
            result = run_route(args.root)
        else:
            result = trace(args.run, args.out, args.regions)
        print(json.dumps({k: result[k] for k in ('schema', 'status', 'distinct_fingerprints', 'coverage', 'report_sha256') if k in result}, indent=2))
        return 1 if result.get('status') in ('FAIL', 'INCOMPLETE') else 0
    except (GateError, OSError, KeyError, ValueError) as error:
        print(str(error), file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
