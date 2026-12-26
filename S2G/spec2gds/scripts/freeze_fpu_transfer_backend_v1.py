#!/usr/bin/env python3
"""Freeze a golden-sized backend for the real FPU cone without editing qualification.

Floorplan size uses golden synthesis area only, at 25% initial utilization,
rounded to 1.4um rows and no smaller than the existing context. Chosen before
physical evaluation as an engineering setting, not a tuned efficacy result.
"""
import argparse
import math
from pathlib import Path
import sys

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
from s2g import contracts, workspace
from s2g import fpu_alignment_transfer_v1 as task
from s2g.common import digest, files_manifest, identity, read, stamp, tree_files, write
from transfer_physical_rewrites_v1 import checked, new_root, sealed


def freeze(root, output):
    root = Path(root).resolve(); out = new_root(output)
    checked(root / 'prepare.json'); q = checked(root / 'qualification.json')
    ctx = read(root / 'context.json'); out.mkdir(parents=True)
    old = ctx['core_area']; area = q['rows']['base']['synth_area_um2']
    side = max(old[2]-old[0], old[3]-old[1], math.ceil(math.sqrt(area/.25)/1.4)*1.4)
    side = round(side, 6)
    ctx['core_area'] = [10, 10, round(10+side, 6), round(10+side, 6)]
    ctx['die_area'] = [0, 0, round(20+side, 6), round(20+side, 6)]
    write(out / 'context.json', ctx)
    specpath = out / 'spec.json'; write(specpath, read(root / 'frozen/spec.json'))
    contracts.review(specpath, 'programmatic real-source combinational-cone development adapter', identity(read(specpath)), demo=True)
    ws = out / 'workspace'; frozen = root / 'frozen'
    workspace.init(ws, specpath, frozen / 'reference.v', frozen / 'tb.v', frozen / 'constraints.sdc', out / 'context.json')
    ids = {}
    for name in ('base', 'A', 'B', 'AB'):
        parent = ids.get('A' if name == 'AB' else 'base')
        ids[name] = workspace.add(ws, root / 'candidates' / name / 'rtl.v', parent,
            {'op': 'real_fpu_alignment_rewrite', 'config': task.CONFIGS[name], 'name': name})['id']
    plan = {'schema': task.SCHEMA + '.route-plan', 'qualification_root': str(root),
        'qualification_sha256': q['report_sha256'], 'created_at': stamp(), 'candidates': ids,
        'max_runs': 4, 'workers': 2, 'threads_per_run': 1, 'repeats': 1, 'model_calls': 0,
        'objective': 'maximum accepted routed setup worst slack at final area <=1.25 * golden final area',
        'area_cap_ratio': 1.25, 'final_confirmation': 'NOT_SCHEDULED; development transfer probe only',
        'floorplan_rule': {'input': 'golden synthesis area only', 'area_um2': area, 'initial_utilization': .25,
                           'row_grid_um': 1.4, 'core_side_um': side, 'physical_outcomes_used': False,
                           'scope': 'engineering sizing before backend, not independent preregistration'},
        'inputs': files_manifest([root / 'qualification.json', root / 'generation-plan.json', ws / 'freeze.json',
                                 out / 'context.json'] + tree_files(ws / 'frozen')),
        'sources': files_manifest(tree_files(BASE / 's2g') + [Path(__file__), BASE / 'scripts/transfer_physical_rewrites_v1.py'])}
    return sealed(out / 'route-plan.json', plan)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True); parser.add_argument('--out', required=True)
    a = parser.parse_args(); result = freeze(a.root, a.out)
    print('Frozen', result['floorplan_rule'], result['report_sha256'])
