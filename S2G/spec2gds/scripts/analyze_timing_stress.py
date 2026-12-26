#!/usr/bin/env python3
"""Post-run analysis of the timing-stress pilot with one disclosed precision fix.

The frozen report (timing_stress_alu.report, run unchanged) compares synthesis slack with a strict
`<= 1e-6` float test. Slacks are stored rounded to 1e-6 ns, so two independently rounded values can
differ by exactly one quantum, which that test rejects (1.0000000003e-06 > 1e-6). This script keeps
the frozen report as is, re-evaluates only the invariance condition at the reporting quantum, and
re-applies the unchanged selection rule. Every result is re-read through hash-verified evidence.
"""
import argparse
import json
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / 'scripts'))
import route_alu_landscape as R  # noqa: E402
import stress_alu_landscape as S  # noqa: E402
import timing_stress_alu as T  # noqa: E402
from s2g.common import digest, read, require, stamp, write  # noqa: E402

QUANTUM = 1e-6 + 1e-12  # one reporting quantum plus float representation error


def analyze(root):
    root = Path(root).resolve()
    frozen = T.report(root)  # verifies manifest, sources, prepared inputs and runtime code
    rows, cur = read(root / 'results.json'), S.current_tables()
    for jid, row in rows.items():  # evidence hashes and decision metrics must still match the saved rows
        again = R.collect(row['workspace'], row['candidate'], row['run'])
        require(again['decision_signature'] == row['decision_signature'], 'saved result differs from evidence: ' + jid)
    cfg, sample = read(root / 'manifest.json')['contracts'], read(root / 'sample.json')
    corrected = json.loads(json.dumps(frozen))
    for design, per in sample.items():
        for period in cfg['periods_ns']:
            p, shift = str(period), round(cfg['reference_period_ns'] - period, 9)
            v = corrected['designs'][design]['periods'][p]
            bad = []
            for k in per[p]['keys']:
                r, c = rows.get(f'{T.tag(period)}:{design}:main:{k}'), cur[design][k]
                if r and r['area_um2'] is not None and not (
                        r['area_um2'] == c['area_um2'] and r['fingerprint'] == c['fingerprint']
                        and abs(r['setup_ws_ns'] - (c['setup_ws_ns'] - shift)) <= QUANTUM):
                    bad.append(k)
            v['synthesis_invariance_violations'] = bad
            v['conditions']['synthesis_invariance'] = not bad
            v['qualifies'] = all(v['conditions'].values())
        chosen = next((q for q in cfg['selection_rule']['order']
                       if corrected['designs'][design]['periods'][str(q)]['qualifies']), None)
        corrected['designs'][design]['chosen_period_ns'] = chosen
        corrected['designs'][design]['note'] = None if chosen else 'no period satisfies the predeclared rule'
    out = {'schema': 's2g.alu-timing-stress-analysis.v1', 'generated_at': stamp(), 'model_calls': 0,
           'analysis_script_sha256': digest(__file__), 'frozen_report_sha256': digest(root / 'report.json'),
           'fix': 'invariance slack comparison at the 1e-6 ns reporting quantum (+1e-12); decision conditions unchanged',
           'evidence_rechecked': len(rows), 'frozen': frozen, 'corrected': corrected}
    write(root / 'analysis.json', out)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', required=True)
    out = analyze(ap.parse_args().root)
    print(json.dumps({d: {'chosen_period_ns': v['chosen_period_ns'],
                          'failed_conditions': {p: [c for c, ok in x['conditions'].items() if not ok]
                                                for p, x in v['periods'].items()}}
                      for d, v in out['corrected']['designs'].items()}, indent=2))


if __name__ == '__main__':
    main()
