"""Read-only routed-path provenance and measured structural experiments.

Name survival establishes an association, never causal attribution. Endpoint
cones are kept separate from individual path-cell source associations. Numeric
net IDs are never joined across independently elaborated netlists.
"""
import math
import re
from pathlib import Path
from .common import digest, identity, read, require, verify_manifest, worst_slack
from .netlist import Coarse, module

VERSION = 's2g.physical-rewrite.v1'


def named(items):
    out = {}
    for name, value in items.items():
        key = name.lstrip('\\')
        require(key not in out, 'normalized identifier collision: ' + key)
        out[key] = value
    return out


def finite(value):
    return type(value) in (float, int) and math.isfinite(value) and abs(value) < 1e20


def regions_for(refs, regions):
    found = set()
    for ref in refs:
        # A source may identify a range. Match against the actual candidate file,
        # not merely a same-line location from some unrelated helper module.
        m = re.search(r'([^:|]+):(\d+)\.\d+(?:-(\d+)\.\d+)?$', ref)
        if not m:
            continue
        start, end = int(m[2]), int(m[3] or m[2])
        for region in regions:
            if (Path(m[1].split('@')[-1]).name == region.get('file', 'rtl.v') and
                    start <= region['last_line'] and end >= region['first_line']):
                found.add(region['id'])
    return sorted(found)


def bound_regions(document, rtl_sha256):
    require(document.get('rtl_sha256') == rtl_sha256, 'region annotation belongs to another RTL')
    regions = document.get('regions', [])
    require(len({r['id'] for r in regions}) == len(regions), 'duplicate region identities')
    require(all(type(r['first_line']) is int and type(r['last_line']) is int and
                1 <= r['first_line'] <= r['last_line'] for r in regions), 'invalid region line range')
    return regions


def trace_paths(paths, mapped_json, final_json, coarse_json, candidate_json, top, regions=()):
    """Associate physical pins with surviving cells and original named signal bits.

    Same-named cells may be resized or rewired: they do NOT inherit an RTL line.
    Signal provenance requires the name and bit position to survive in original,
    coarse and final netlists. A final net may have several source-name aliases.
    """
    mapped = named(module(mapped_json, top).get('cells', {}))
    final = module(final_json, top)
    cells = named(final.get('cells', {}))
    original = named(module(candidate_json, top).get('netnames', {}))
    coarse = named(module(coarse_json, top).get('netnames', {}))
    by_bit = {}
    for name, net in named(final.get('netnames', {})).items():
        origin, early = original.get(name), coarse.get(name)
        if not origin or not early or origin.get('hide_name') or early.get('hide_name'):
            continue
        if name.startswith('$') or re.fullmatch(r'_\d+_', name):
            continue
        src = origin.get('attributes', {}).get('src', '')
        if not src or not early.get('attributes', {}).get('src'):
            continue
        # Net IDs are local; matching positions/offsets is valid only for equal
        # declarations. A partial/truncated signal remains unresolved.
        if len(net['bits']) != len(origin['bits']) or len(net['bits']) != len(early['bits']):
            continue
        if any(net.get(k, 0) != origin.get(k, 0) or net.get(k, 0) != early.get(k, 0)
               for k in ('offset', 'upto')):
            continue
        for index, bit in enumerate(net['bits']):
            if type(bit) is not int:
                continue
            refs = sorted(set(src.split('|')))
            by_bit.setdefault(bit, []).append({
                'signal': name, 'bit_position': index, 'rtl_refs': refs,
                'region_ids': regions_for(refs, regions),
                'basis': 'same declared signal name and bit position in candidate, coarse and final netlists',
                'confidence': 'name_association_only',
            })
    ports = named(final.get('ports', {}))
    out = []
    for index, path in enumerate(paths):
        pins = []
        for point in path.get('source_path', []):
            pin = point['pin'].lstrip('\\')
            inst, slash, port = pin.rpartition('/')
            cell = cells.get(inst) if slash else None
            if cell:
                bits = cell.get('connections', {}).get(port, [])
                old = mapped.get(inst)
                association = ('surviving_instance_same_master' if old and old['type'] == cell['type'] else
                               'surviving_instance_master_changed' if old else 'physical_only_instance')
            else:
                m = re.fullmatch(r'(.+)\[(\d+)\]', pin)
                name = m[1] if m else pin
                p = ports.get(name)
                pos = int(m[2]) - p.get('offset', 0) if m and p else 0
                bits = [p['bits'][pos]] if p and 0 <= pos < len(p['bits']) else []
                association = 'top_port' if bits else 'unresolved_pin'
            sources = [s for bit in bits for s in by_bit.get(bit, [])]
            arrival = point.get('arrival')
            pins.append({'pin': pin, 'instance': inst if cell else None,
                         'physical_master': cell['type'] if cell else None,
                         'mapped_master': mapped.get(inst, {}).get('type') if cell else None,
                         'instance_association': association, 'signal_associations': sources,
                         'arrival_ns': arrival * 1e9 if finite(arrival) else None,
                         'rtl_attribution': 'signal_association' if sources else 'unresolved'})
        endpoint = path.get('endpoint', '')
        signal = re.sub(r'\[\d+\]$', '', endpoint) if '/' not in endpoint else None
        cone = Coarse(coarse_json, top).cone_sources(signal) if signal else {
            'src': [], 'mapping_status': 'unresolved', 'confidence': 'none',
            'basis': 'no supported original endpoint signal'}
        cone['region_ids'] = regions_for(cone['src'], regions)
        slack = path.get('slack')
        out.append({'path_id': f'physical-path-{index+1:03d}', 'startpoint': path.get('startpoint'),
                    'endpoint': endpoint, 'setup_slack_ns': slack * 1e9 if finite(slack) else None,
                    'pins': pins, 'endpoint_cone': cone,
                    'scope': 'endpoint cone is contextual, not attribution of every path cell'})
    allpins = [p for path in out for p in path['pins']]
    return {'schema': VERSION + '.trace', 'paths': out,
            'coverage': {'path_count': len(out), 'path_pin_count': len(allpins),
                         'surviving_instance_pins': sum(p['instance_association'].startswith('surviving_') for p in allpins),
                         'physical_only_pins': sum(p['instance_association'] == 'physical_only_instance' for p in allpins),
                         'signal_associated_pins': sum(bool(p['signal_associations']) for p in allpins),
                         'unresolved_rtl_pins': sum(not p['signal_associations'] for p in allpins)},
            'causal_interpretation': False}


def checked_run(run):
    """Verify a terminal run's relevant original evidence, without re-entering its controller.

    The sidecar reader does not require the historical implementation to equal
    today's implementation. It binds every consumed file to the saved evidence.
    """
    run = Path(run).resolve()
    root = run.parents[2]
    rec = read(run.parent / 'record.json')
    ledger = read(run / 'ledger.json')
    require(ledger['status'] in ('COMPLETE', 'FAILED'), 'run is not terminal')
    require(ledger['candidate'] == rec['id'] == run.parent.name and ledger['run'] == run.name,
            'run/candidate identity mismatch')
    require(ledger['rtl_hash'] == rec['rtl_hash'] == digest(run.parent / 'rtl.v'), 'RTL identity mismatch')
    require(ledger['freeze_hash'] == rec['freeze_hash'] == digest(root / 'freeze.json'), 'freeze identity mismatch')
    evidence = read(run / 'evidence.json')['files']
    inputs = [run / n for n in ('ledger.json', 'mapped.json', 'coarse.json', 'candidate.json',
                                'risk.json', 'acceptance.json', 'stages/finish/design.odb',
                                'stages/finish/logical.v')]
    spec = read(root / 'frozen/spec.json'); ctx = read(root / 'frozen/context.json')
    results = run / 'backend/work/results' / ctx['platform'] / spec['top'] / 'base'
    inputs += [results / n for n in ('6_final.sdc', '6_final.spef')]
    bound = {}
    for path in inputs:
        key = str(path)
        require(key in evidence, 'consumed file absent from original evidence: ' + key)
        bound[key] = evidence[key]
    verify_manifest(bound)
    frozen = read(root / 'freeze.json')['files']
    assets = [root / 'frozen/spec.json', root / 'frozen/context.json',
              Path(ctx['platform_dir']) / ctx['liberty'],
              Path(ctx['tools']['openroad']), Path(ctx['tools']['yosys'])]
    for path in assets:
        require(str(path) in frozen, 'consumed input not frozen: ' + str(path))
        bound[str(path)] = frozen[str(path)]
    verify_manifest(bound)
    risk = read(run / 'risk.json')
    require(risk.get('parasitics', {}).get('provenance') == 'detailed_route_extraction',
            'routed extraction provenance is unavailable')
    return root, rec, spec, ctx, results, bound


def comparison(parent, child, *, edits):
    """Candidate-bound experiment record; missing data remains null, never success.

    Inputs use the same adapter's evidence receipt and cannot mix constraints.
    Ex-post labels are separate from the generation-visible context/actions.
    """
    require(parent['contract_id'] == child['contract_id'], 'cross-contract comparison')
    require(child.get('parent_id') == parent['candidate_id'], 'child has a different parent')
    require(child['candidate_id'] != parent['candidate_id'], 'self comparison')
    require(parent['rtl_sha256'] != child['rtl_sha256'], 'identical RTL is not a structural intervention')
    require(edits and all(isinstance(e, dict) and e.get('dimension') for e in edits), 'missing typed edits')
    delta = {}
    for name in ('synth_area_um2', 'synth_setup_ws_ns', 'routed_area_um2', 'routed_setup_ws_ns'):
        a, b = parent.get('measurements', {}).get(name), child.get('measurements', {}).get(name)
        delta[name] = b-a if finite(a) and finite(b) else None
    proven = all(r.get('functional') == 'PASS' and r.get('mapped_proof') == 'PASS' for r in (parent, child))
    fingerprints = [r.get('fingerprint') for r in (parent, child)]
    structure = ('UNKNOWN' if not all(fingerprints) else
                 'FINGERPRINT_MATCH' if fingerprints[0] == fingerprints[1] else 'DISTINCT_FINGERPRINT')
    physical = all(r.get('physical_status') == 'MEASURED_EXTRACTED' and
                   all(finite(r.get('measurements', {}).get(k)) for k in ('routed_area_um2', 'routed_setup_ws_ns'))
                   for r in (parent, child))
    return {'schema': VERSION + '.experiment',
            'generation_context': {'parent_id': parent['candidate_id'], 'parent_rtl_sha256': parent['rtl_sha256'],
                                   'contract_id': parent['contract_id'], 'edits': edits,
                                   'parent_configuration': parent.get('config'),
                                   'context': parent.get('context', {})},
            'outcome_labels': {'child_id': child['candidate_id'], 'child_rtl_sha256': child['rtl_sha256'],
                               'verified': proven, 'structure_status': structure, 'delta': delta,
                               'physical_status': 'MEASURED_PAIR' if proven and physical else 'NOT_QUALIFIED',
                               'parent_acceptance': parent.get('acceptance'),
                               'child_acceptance': child.get('acceptance')},
            'evidence': {'parent': parent.get('evidence', {}), 'child': child.get('evidence', {})},
            'interpretation': 'context-bound measured comparison; no universal or causal rule inferred'}


def interaction(rows, metric):
    """2x2 interaction; full-design measurements required for all four records."""
    require(set(rows) == {'base', 'A', 'B', 'AB'}, 'incomplete four-way experiment')
    require(len({r['contract_id'] for r in rows.values()}) == 1, 'interaction mixes contracts')
    if not all(r.get('functional') == r.get('mapped_proof') == 'PASS' and
               r.get('physical_status') == 'MEASURED_EXTRACTED' and
               finite(r.get('measurements', {}).get(metric)) for r in rows.values()):
        return {'value': None, 'status': 'NOT_MEASURED', 'reason': 'four verified extracted physical measurements required'}
    v = {name: r['measurements'][metric] for name, r in rows.items()}
    return {'value': v['AB'] - v['A'] - v['B'] + v['base'], 'status': 'MEASURED',
            'definition': 'AB - A - B + base; association at fixed contract, not a universal causal claim'}
