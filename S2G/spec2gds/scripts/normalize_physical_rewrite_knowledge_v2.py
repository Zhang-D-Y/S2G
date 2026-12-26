#!/usr/bin/env python3
"""Verify active STA units and derive canonical knowledge from a completed v1 run."""
import argparse
from pathlib import Path
import re
import sys

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
from s2g import physical_rewrite_knowledge_v2 as knowledge
from s2g.common import checked_job, digest, files_manifest, identity, read, require, tcl, verify_manifest, write


def build(root, output):
    root = Path(root).resolve(); out = Path(output).resolve()
    require(out.is_relative_to(BASE.parent) and not out.exists(), 'new output directory under S2G required')
    report_path = root / 'routed-experiment.json'; report = read(report_path)
    require(identity({k: v for k, v in report.items() if k != 'report_sha256'}) == report['report_sha256'],
            'source report identity mismatch')
    verify_manifest(report['evidence'])
    frozen = root / 'workspace/frozen'; context_path = frozen / 'context.json'
    frozen_manifest = read(root / 'workspace/freeze.json')['files']; verify_manifest({
        str(context_path): frozen_manifest[str(context_path)],
        str(frozen / 'constraints.sdc'): frozen_manifest[str(frozen / 'constraints.sdc')]})
    ctx = read(context_path); sdc = (frozen / 'constraints.sdc').read_text()
    require('set_units' not in sdc, 'explicit SDC unit override requires a dedicated adapter')
    loads = re.findall(r'^set_load\s+([0-9.eE+-]+)\s+\[all_outputs\]\s*$', sdc, re.M)
    require(len(loads) == 1 and len(re.findall(r'^set_load\b', sdc, re.M)) == 1,
            'expected one static all-output load in this fixture')
    lib = Path(ctx['platform_dir']) / ctx['liberty']; exe = Path(ctx['tools']['openroad'])
    verify_manifest({str(lib): frozen_manifest[str(lib)], str(exe): frozen_manifest[str(exe)]})
    out.mkdir(parents=True); script = out / 'units.tcl'
    script.write_text(f'read_liberty {tcl(lib)}\nreport_units\nputs S2G_UNITS_COMPLETE\n')
    checked_job([exe, '-exit', '-no_splash', script], out, out / 'units.log', 60, 'S2G_UNITS_COMPLETE')
    matches = re.findall(r'^\s*capacitance\s+1([a-zA-Z]+)\s*$', (out / 'units.log').read_text(), re.M)
    require(len(matches) == 1, 'active STA capacitance unit is ambiguous')
    result = knowledge.normalize(report, set_load_value=float(loads[0]), capacitance_unit=matches[0])
    result['unit_evidence'] = files_manifest([report_path, context_path, frozen / 'constraints.sdc',
                                            lib, exe, script, out / 'units.log', out / 'units.log.job.json'])
    result['normalizer_implementation'] = files_manifest([Path(__file__), BASE / 's2g/physical_rewrite_knowledge_v2.py'])
    require(digest(report_path) == result['unit_evidence'][str(report_path)], 'original report changed')
    result['report_sha256'] = identity(result); write(out / 'knowledge.json', result)
    print('Canonical knowledge', out / 'knowledge.json', matches[0], result['report_sha256'])
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True); parser.add_argument('--out', required=True)
    args = parser.parse_args(); build(args.root, args.out)
