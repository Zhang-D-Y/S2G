"""Read-only measured-run reuse. Cache receipts are observations, never fresh runs.

Only exact, already-submitted typed RTL (or the raw golden) is eligible. The
controller owns this eligibility decision. No proposer API accepts table keys.
"""
import copy
import time
from pathlib import Path
from . import pipeline, workspace
from .common import digest, identity, read, require, tree_files, verify_manifest, write

SCHEMA = 's2g.measured-cache.v1'
BUDGETS = {'candidate_budget', 'tool_run_budget'}
# These files govern measurement. Search, transport and feedback versions may change.
EVALUATOR_FILES = ('common.py', 'workspace.py', 'pipeline.py', 'verify.py',
                   'backend.py', 'synthesis.py', 'netlist.py', 'graphs.py')


def assets(root, freeze):
    root = Path(root).resolve()
    return {('workspace/' + str(Path(p).relative_to(root))) if Path(p).is_relative_to(root) else p: h
            for p, h in freeze['files'].items() if p != str(root / 'frozen/context.json')}


def bind(root, index, design):
    root, index = Path(root).resolve(), Path(index).resolve()
    require(index.is_relative_to(Path(__file__).resolve().parents[2]), 'cache index must be under S2G')
    report = read(index.parent / 'report.json')
    require(identity({k: v for k, v in report.items() if k != 'report_sha256'}) == report['report_sha256'],
            'cache analysis identity mismatch')
    require(report['outputs'].get(str(index)) == digest(index), 'cache index not bound by analysis receipt')
    data = read(index)[design]
    require(identity(data['contract']) == data['contract_key'], 'cache contract identity mismatch')
    _, ctx, freeze = workspace.verify(root)
    require({k: v for k, v in ctx.items() if k not in BUDGETS} == data['contract']['context_without_budgets'],
            'cache context mismatch (only budgets may differ)')
    require(assets(root, freeze) == data['contract']['frozen_assets'], 'cache frozen assets mismatch')
    code = data['contract']['runtime_code']
    base = Path(__file__).parent.resolve()
    critical = [base / n for n in EVALUATOR_FILES] + tree_files(base / 'assets')
    for p in critical:
        require(code.get(str(p)) == digest(p), 'cached evaluator differs: ' + p.name)
    return {'schema': SCHEMA, 'index': str(index), 'index_sha256': digest(index), 'design': design,
            'contract_key': data['contract_key'], 'analysis_sha256': report['report_sha256'],
            'measurement_code': {str(p): digest(p) for p in critical},
            'scope': 'empirically repeatable C0 measurements; fresh final confirmation required'}


def check(binding):
    require(binding.get('schema') == SCHEMA, 'unknown cache binding')
    require(digest(binding['index']) == binding['index_sha256'], 'cache index changed')
    verify_manifest(binding['measurement_code'])
    data = read(binding['index'])[binding['design']]
    require(identity(data['contract']) == data['contract_key'] == binding['contract_key'], 'cache contract changed')
    return data


def source(binding, rtl_hash):
    data = check(binding)
    e = data['entries'].get(rtl_hash)
    if e is None:
        return None
    row = e['row']
    ws = Path(row['workspace']).resolve()
    require(ws.is_relative_to(Path(binding['index']).resolve().parents[1]), 'source outside measured landscape')
    run = ws / 'candidates' / row['candidate'] / row['run']
    require(digest(run / 'evidence.json') == row['evidence_sha256'], 'source evidence receipt changed')
    folder, rec, led = pipeline.run_evidence(ws, row['candidate'], row['run'])
    require(rec['rtl_hash'] == rtl_hash == row['rtl_sha256'], 'cached RTL identity mismatch')
    require(led['status'] == 'COMPLETE' and led.get('functional', {}).get('status') == 'PASS'
            and led.get('synthesis', {}).get('mapped_proof') == 'PASS', 'cache source is not a verified terminal run')
    return folder, row, led


def evaluate(root, cid, until, binding):
    start = time.monotonic()
    require(until in ('synthesis', 'finish'), 'unsupported cache stage')
    root = Path(root).resolve()
    _, ctx, _ = workspace.verify(root)
    p = root / 'candidates' / cid
    rec = read(p / 'record.json')
    rtl_hash = digest(p / 'rtl.v')
    require(rtl_hash == rec['rtl_hash'] and rec['freeze_hash'] == digest(root / 'freeze.json'), 'local candidate changed')
    hit = source(binding, rtl_hash)
    if hit is None:
        return None
    src, row, led = hit
    with workspace.locked(root):
        rec = read(p / 'record.json')
        require(rec['status'] in ('SUBMITTED', 'EVALUATED', 'FAILED'), 'candidate is not ready for cache reuse')
        total = sum(len(list(d.glob('run-*'))) for d in (root / 'candidates').iterdir())
        require(total < ctx['tool_run_budget'], 'tool run budget exhausted; cache hits consume evaluation slots')
        run = p / ('run-%03d' % len(list(p.glob('run-*')))); run.mkdir()
        rec['status'] = 'RUNNING'; write(p / 'record.json', rec)
        receipt = {'schema': SCHEMA, 'candidate': cid, 'run': run.name, 'rtl_sha256': rtl_hash,
                   'freeze_sha256': digest(root / 'freeze.json'), 'until': until,
                   'index_sha256': binding['index_sha256'], 'design': binding['design'],
                   'source_workspace': row['workspace'], 'source_candidate': row['candidate'],
                   'source_run': row['run'], 'source_evidence_sha256': row['evidence_sha256'],
                   'source_kind': 'measured_cache', 'fresh_tool_run': False,
                   'source_synthesis': {'mapped_area': row['area_um2'], 'setup_ws': row['setup_ws_ns'],
                                        'fingerprint': row['fingerprint']},
                   'elapsed_s': round(time.monotonic() - start, 6)}
        # Query details are copied only for this candidate, after full evidence verification.
        if (src / 'sta/paths.json').is_file():
            write(run / 'sta/paths.json', read(src / 'sta/paths.json'))
        write(run / 'cache-receipt.json', receipt)
        write(run / 'evidence.json', {'schema': SCHEMA, 'files': {
            str(f.resolve()): digest(f) for f in tree_files(run) if f.name != 'evidence.json'}})
        rec.update(status='EVALUATED', last_run=run.name); write(p / 'record.json', rec)
    acc = read(src / 'acceptance.json')['status'] if until == 'finish' else 'REJECTED'
    return {'run': str(run), 'status': 'COMPLETE', 'acceptance': {'status': acc}, 'error': None,
            'source_kind': 'measured_cache'}


def snapshot(root, cid, run_name, binding):
    from . import feedback
    root = Path(root).resolve(); workspace.verify(root)
    rec = read(root / 'candidates' / cid / 'record.json')
    run = root / 'candidates' / cid / run_name
    verify_manifest(read(run / 'evidence.json')['files'])
    r = read(run / 'cache-receipt.json')
    require(r['candidate'] == cid and r['run'] == run_name and r['rtl_sha256'] == rec['rtl_hash']
            == digest(run.parent / 'rtl.v') and r['freeze_sha256'] == rec['freeze_hash']
            == digest(root / 'freeze.json'), 'cache receipt is not bound to this candidate/run')
    require(r['index_sha256'] == binding['index_sha256'] and r['design'] == binding['design'], 'foreign cache receipt')
    hit = source(binding, r['rtl_sha256']); require(hit is not None, 'cache entry disappeared')
    src, row, _ = hit
    require((r['source_workspace'], r['source_candidate'], r['source_run'], r['source_evidence_sha256'])
            == (row['workspace'], row['candidate'], row['run'], row['evidence_sha256']), 'cache origin changed')
    s = feedback.snapshot(row['workspace'], row['candidate'], row['run'])
    s = copy.deepcopy(s)
    s.update(candidate=cid, run=run_name, run_dir=str(run), provenance={
        k: r[k] for k in ('source_kind', 'fresh_tool_run', 'source_workspace', 'source_candidate', 'source_run')})
    if s['synthesis']:
        s['synthesis'].update(candidate=cid, run=run_name)
    if r['until'] != 'finish':
        s['physical'] = None; s['physical_failure'] = None
    return s
