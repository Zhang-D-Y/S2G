"""Opt-in v3 packets: mandatory scalar evidence for every evaluated candidate."""
import json
from . import feedback as legacy
from .common import require

EXPOSURE = legacy.EXPOSURE


def build_packet(*, evaluated, **kwargs):
    packet = legacy.build_packet(**kwargs)
    exposure = EXPOSURE[kwargs['arm']]
    history, catalog = [], {}
    for s in evaluated:
        history.append({'candidate_id': s['candidate'], 'rtl_sha256': s['rtl_sha256'],
                        'run': s['run'], 'functional': s['functional'], 'mapped_proof': s['mapped_proof'],
                        'metrics': legacy.metrics_view(s, exposure),
                        'blocking_issues': [i for i in legacy.inventory(s, exposure) if i['severity'] == 'blocking'],
                        'provenance': s.get('provenance', {'source_kind': 'fresh_tools', 'fresh_tool_run': True})})
        for q in legacy.catalog_for(s, exposure):
            catalog[(q['candidate'], q['query_type'], q['evidence_id'])] = q
    packet.update(schema='s2g.feedback.v3', evaluated_candidates=history, query_catalog=list(catalog.values()))
    return packet


def render(packet, cap):
    history = 'All evaluated candidates (mandatory; only this loop):\n' + json.dumps(
        packet['evaluated_candidates'], sort_keys=True)
    require(len(history) < cap, 'mandatory evaluated-candidate history exceeds packet cap')
    text, dropped = legacy.render(packet, cap - len(history) - 2)
    out = history + '\n\n' + text
    require(len(out) <= cap, 'mandatory feedback exceeds packet cap')
    return out, dropped
