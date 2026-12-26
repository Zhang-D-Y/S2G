"""Canonical knowledge contexts derived from immutable v1 measurement records.

v1's output_load_pf field mislabeled the raw set_load number. Correct it from
the active STA capacitance unit, without changing any measured result or source.
Raw v1 contexts must not be used as model features before this normalization.
"""
import copy
from .common import require

SCHEMA = 's2g.physical-rewrite-knowledge.v2'
PF_SCALE = {'F': 1e12, 'mF': 1e9, 'uF': 1e6, 'nF': 1e3, 'pF': 1.0, 'fF': 1e-3}


def normalize_context(context, *, set_load_value, capacitance_unit):
    require(capacitance_unit in PF_SCALE, 'unsupported STA capacitance unit')
    out = copy.deepcopy(context)
    require(out.get('output_load_pf') == set_load_value, 'v1 context no longer matches the original set_load value')
    out['output_load_pf'] = set_load_value * PF_SCALE[capacitance_unit]
    out['set_load_command_value'] = set_load_value
    out['set_load_command_unit'] = capacitance_unit
    out['context_normalization'] = SCHEMA
    return out


def normalize(report, *, set_load_value, capacitance_unit):
    require(report.get('schema') == 's2g.physical-rewrite.v1.routed-experiment',
            'expected the v1 routed development experiment')
    out = copy.deepcopy(report)
    for row in out['rows'].values():
        row['context'] = normalize_context(row['context'], set_load_value=set_load_value,
                                           capacitance_unit=capacitance_unit)
    for pair in out['paired_experiments']:
        pair['generation_context']['context'] = normalize_context(pair['generation_context']['context'],
            set_load_value=set_load_value, capacitance_unit=capacitance_unit)
    out.pop('report_sha256', None)
    out['schema'] = SCHEMA
    out['source_report_sha256'] = report['report_sha256']
    out['normalization_scope'] = 'context units only; RTL, SDC, constraints, measurements and decisions unchanged'
    return out
