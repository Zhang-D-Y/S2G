#!/usr/bin/env python3
"""Persist context-bound positive/negative real-source experiments after evaluation.

This is a post-measurement knowledge record. It is never presented as information
available to the frozen original generation plan.
"""
import argparse
from pathlib import Path
import sys

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
from s2g import physical_rewrite_v1 as experiment
from s2g.common import digest, files_manifest, identity, read, require, stamp, write
from transfer_physical_rewrites_v1 import checked, new_root, sealed


def record(root, output):
    root = Path(root).resolve(); out = new_root(output)
    result = checked(root / 'report.json'); plan = checked(root / 'route-plan.json')
    source = Path(plan['qualification_root']); loads = checked(source / 'actual-loads.json')
    q = checked(source / 'qualification.json'); preparation = checked(source / 'prepare.json')
    require(result['status'] == 'PASS', 'four qualified physical observations required')
    context = {'operator': 'unsigned logical right shift of selected reconstructed fraction',
               'data_width': 27, 'operand_width': 32, 'exponent_width': 8,
               'selector': 'opa exponent > opb exponent',
               'shift_amount': 'exponent difference with zero-exponent correction, saturated at 27',
               'control_coupling': 'selector and shift amount share exponent inputs; source-derived observation',
               'load_unit': 'fF', 'output_loads_ff': [x['load_ff'] for x in loads['bits']],
               'load_scope': loads['partition'], 'external_wire_parasitics_in_load': False,
               'period_ns': q['period_ns'], 'io_timing_scope': preparation['io_timing'],
               'load_report_sha256': loads['report_sha256'],
               'source_sha256': preparation['archived_source_sha256'],
               'sdc_sha256': digest(root / 'workspace/frozen/constraints.sdc'),
               'physical_context_sha256': identity(read(root / 'workspace/frozen/context.json')),
               'region_id': 'fpu_fraction_alignment',
               'boundary': preparation['boundary']}
    snapshots = {}; inputs = [root / 'report.json', root / 'route-plan.json', source / 'actual-loads.json']
    for name, row in result['rows'].items():
        run = Path(row['physical_run'])
        snapshots[name] = {'candidate_id': name, 'parent_id': None if name == 'base' else ('A' if name == 'AB' else 'base'),
                          'rtl_sha256': row['rtl_sha256'], 'contract_id': plan['report_sha256'],
                          'config': row['config'], 'context': context,
                          'functional': row['functional'], 'mapped_proof': row['mapped_proof'],
                          'fingerprint': row['fingerprint'], 'physical_status': row['physical_status'],
                          'acceptance': row['acceptance'],
                          'measurements': {k: row[k] for k in ('synth_area_um2', 'synth_setup_ws_ns', 'routed_area_um2', 'routed_setup_ws_ns')},
                          'evidence': files_manifest([run / n for n in ('evidence.json', 'risk.json', 'ledger.json', 'acceptance.json')])}
        inputs += [Path(p) for p in snapshots[name]['evidence']]
    pairs = []
    for name in ('A', 'B', 'AB'):
        child = snapshots[name]; parent = snapshots[child['parent_id']]
        edits = [{'dimension': key, 'before': parent['config'][key], 'after': value}
                 for key, value in child['config'].items() if parent['config'][key] != value]
        pairs.append(experiment.comparison(parent, child, edits=edits))
    out.mkdir(parents=True)
    return sealed(out / 'knowledge.json', {
        'schema': 's2g.physical-rewrite-experiences.v3', 'created_at': stamp(),
        'context': context, 'rows': snapshots, 'paired_experiments': pairs,
        'interaction': experiment.interaction(snapshots, 'routed_setup_ws_ns'),
        'source_report_sha256': result['report_sha256'], 'prior_knowledge_sha256': result['knowledge_source_sha256'],
        'availability': 'post-measurement only; not visible to original generation schedule',
        'transferred_priority': result['generation_priority'], 'measured_winner': result['winner'],
        'universal_rule_inferred': False, 'model_calls': 0,
        'implementation': files_manifest([Path(__file__), BASE / 's2g/physical_rewrite_v1.py']),
        'evidence': files_manifest(inputs)})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--root', required=True); p.add_argument('--out', required=True)
    a = p.parse_args(); r = record(a.root, a.out); print(r['schema'], r['report_sha256'])
