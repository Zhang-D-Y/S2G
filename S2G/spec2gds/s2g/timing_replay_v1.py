"""Offline timing selection with explicit public features and a private evaluator.

This is an information boundary for cooperative policies, not a Python security
sandbox. It neither changes controller_v4 nor schedules EDA work.
"""
from copy import deepcopy
from dataclasses import asdict, dataclass
import math
import random

from .common import identity, require

VERSION = 's2g.timing-replay.v1'


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


@dataclass(frozen=True)
class Candidate:
    candidate_id: str
    design_family: str
    rtl_sha256: str
    parent_id: str | None
    config_json: str
    contract_sha256: str
    sdc_sha256: str
    synthesis_source_sha256: str
    mapped_netlist_sha256: str
    synth_area_um2: float | None
    synth_setup_ws_ns: float | None
    logic_depth: int | None
    cell_count: int | None

    def __post_init__(self):
        import json
        require(isinstance(self.candidate_id, str) and self.candidate_id, 'candidate id required')
        require(isinstance(self.design_family, str) and self.design_family, 'design family required')
        for name in ('rtl_sha256', 'contract_sha256', 'sdc_sha256', 'synthesis_source_sha256',
                     'mapped_netlist_sha256'):
            value = getattr(self, name)
            require(isinstance(value, str) and len(value) == 64 and
                    all(c in '0123456789abcdef' for c in value), 'invalid digest: ' + name)
        config = json.loads(self.config_json)
        require(config is None or isinstance(config, dict), 'config must be an object or null')
        if config is not None:
            require(set(config) == {'addsub_share', 'shifter', 'shift_style', 'select'},
                    'configuration may contain structural dimensions only')
            require(isinstance(config['addsub_share'], list) and
                    all(isinstance(x, str) for x in config['addsub_share']) and
                    all(isinstance(config[k], str) for k in ('shifter', 'shift_style', 'select')),
                    'invalid structural configuration')
        for name in ('synth_area_um2', 'synth_setup_ws_ns'):
            value = getattr(self, name)
            require(value is None or finite(value), 'invalid synthesis metric: ' + name)
        require(self.synth_area_um2 is None or self.synth_area_um2 > 0, 'area must be positive')
        for name in ('logic_depth', 'cell_count'):
            value = getattr(self, name)
            require(value is None or type(value) is int and value >= 0, 'invalid structural metric')

    def public(self):
        import json
        result = asdict(self)
        result['config'] = json.loads(result.pop('config_json'))
        result['feature_stage'] = 'mapped_synthesis'
        return result


@dataclass(frozen=True)
class Outcome:
    known: bool
    acceptance: str
    area_um2: float | None
    setup_ws_ns: float | None
    parasitics: str

    def __post_init__(self):
        require(type(self.known) is bool, 'known must be boolean')
        for value in (self.area_um2, self.setup_ws_ns):
            require(value is None or finite(value), 'invalid measured metric')
        require(self.area_um2 is None or self.area_um2 > 0, 'measured area must be positive')

    def qualified(self, area_cap):
        return self.known and self.acceptance == 'ACCEPTED' and \
            self.parasitics == 'detailed_route_extraction' and \
            self.area_um2 is not None and self.area_um2 <= area_cap and \
            self.setup_ws_ns is not None and self.setup_ws_ns >= 0


def synthesis_slack(available, history, context):
    """Never reads actual acceptance or final area to select a candidate."""
    valid = [c for c in available if finite(c['synth_setup_ws_ns']) and
             finite(c['synth_area_um2']) and c['synth_area_um2'] <= context['synth_area_cap_um2']]
    if not valid:
        return None
    return min(valid, key=lambda c: (-c['synth_setup_ws_ns'], c['candidate_id']))['candidate_id']


def independent_sampling(available, history, context):
    valid = [c for c in available if finite(c['synth_setup_ws_ns']) and
             finite(c['synth_area_um2']) and c['synth_area_um2'] <= context['synth_area_cap_um2']]
    if not valid:
        return None
    return random.Random(identity([context['seed'], context['decision']])).choice(
        sorted(valid, key=lambda c: c['candidate_id']))['candidate_id']


def deduplicate(candidates):
    """Exact mapped bytes only; equal area/slack is insufficient for deduplication."""
    representatives = {}
    for c in sorted(candidates, key=lambda x: x.candidate_id):
        representatives.setdefault((c.contract_sha256, c.mapped_netlist_sha256), c)
    return tuple(representatives.values())


def replay(candidates, outcomes, *, golden_id, policy=synthesis_slack, budget=1,
           area_cap_um2, synth_area_cap_um2, seed=0, observer=None, dedup=False):
    require(type(budget) is int and budget >= 0, 'invalid route budget')
    require(finite(area_cap_um2) and area_cap_um2 > 0 and finite(synth_area_cap_um2)
            and synth_area_cap_um2 > 0, 'positive finite area caps required')
    require(type(seed) is int, 'integer seed required')
    by_id = {c.candidate_id: c for c in candidates}
    require(len(by_id) == len(candidates) and set(by_id) == set(outcomes) and golden_id in by_id,
            'candidate/outcome identities must match exactly')
    require(len({c.contract_sha256 for c in candidates}) == 1, 'mixed contracts')
    source_pool = tuple(c for c in candidates if c.candidate_id != golden_id)
    pool = deduplicate(source_pool) if dedup else source_pool
    # All mapped candidates were generated and synthesized before this replay.
    # The known golden is a separately disclosed warm-start measurement.
    visited = [golden_id]
    history = [dict(candidate_id=golden_id, decision=0, **asdict(outcomes[golden_id]))]
    trace = []
    available = {c.candidate_id: c for c in pool}
    for decision in range(1, budget + 1):
        context = {'seed': seed, 'decision': decision, 'area_cap_um2': area_cap_um2,
                   'synth_area_cap_um2': synth_area_cap_um2}
        public = tuple(c.public() for c in sorted(available.values(), key=lambda c: c.candidate_id))
        before = identity(public)
        # A fresh deep copy means a policy cannot mutate evaluator state/history.
        selected = policy(deepcopy(public), deepcopy(history), deepcopy(context))
        if selected is None:
            break
        require(selected in available, 'policy selected an unavailable or duplicate candidate')
        if observer:
            observer(available[selected], decision, deepcopy(history))
        observed = asdict(outcomes[selected])
        history.append(dict(candidate_id=selected, decision=decision, **observed))
        trace.append({'decision': decision, 'public_view_sha256': before,
                      'history_before_sha256': identity(history[:-1]), 'selected': selected,
                      'revealed': observed})
        visited.append(selected)
        del available[selected]

    def best(ids):
        legal = [cid for cid in ids if outcomes[cid].qualified(area_cap_um2)]
        return max(legal, key=lambda cid: outcomes[cid].setup_ws_ns) if legal else None

    # Only the evaluator scans hidden outcomes, after policy decisions are finished.
    winner, oracle = best(visited), best(by_id)
    screen_ids = [c.candidate_id for c in candidates if c.candidate_id == golden_id or
                  finite(c.synth_area_um2) and c.synth_area_um2 <= synth_area_cap_um2 and
                  finite(c.synth_setup_ws_ns)]
    screen_oracle = best(screen_ids)
    unresolved_visited = [cid for cid in visited if not outcomes[cid].known or
                          outcomes[cid].acceptance == 'ACCEPTED' and
                          (outcomes[cid].area_um2 is None or outcomes[cid].setup_ws_ns is None)]
    unresolved_all = [cid for cid in by_id if not outcomes[cid].known or
                     outcomes[cid].acceptance == 'ACCEPTED' and
                     (outcomes[cid].area_um2 is None or outcomes[cid].setup_ws_ns is None)]
    regret = outcomes[oracle].setup_ws_ns - outcomes[winner].setup_ws_ns \
        if winner and oracle and not unresolved_all else None
    screen_complete = not set(screen_ids).intersection(unresolved_all)
    ranking_regret = outcomes[screen_oracle].setup_ws_ns - outcomes[winner].setup_ws_ns \
        if screen_oracle and winner and screen_complete else None
    screening_gap = outcomes[oracle].setup_ws_ns - outcomes[screen_oracle].setup_ws_ns \
        if oracle and screen_oracle and not unresolved_all else None
    return {'schema': VERSION, 'policy': policy.__name__, 'seed': seed,
            'requested_search_lookups': budget, 'search_lookups': len(trace),
            'warm_start_lookups': 1, 'logical_backend_lookups': len(trace) + 1,
            'generation_and_synthesis_already_paid_candidates': len(candidates),
            'effective_search_candidates': len(pool), 'deduplicate_exact_mapped_bytes': dedup,
            'area_cap_um2': area_cap_um2, 'synth_area_cap_um2': synth_area_cap_um2,
            'status': 'PARTIAL' if unresolved_visited else 'FEASIBLE' if winner else 'NO_FEASIBLE_VISITED',
            'selected': winner, 'known_best_slack_ns': outcomes[winner].setup_ws_ns if winner else None,
            'selected_area_um2': outcomes[winner].area_um2 if winner else None,
            'oracle_selected': oracle, 'oracle_best_slack_ns': outcomes[oracle].setup_ws_ns if oracle else None,
            'oracle_complete': not unresolved_all, 'regret_ns': max(0., regret) if regret is not None else None,
            'synthesis_screen_oracle_selected': screen_oracle,
            'synthesis_screen_oracle_slack_ns': outcomes[screen_oracle].setup_ws_ns if screen_oracle else None,
            'synthesis_screen_oracle_complete': screen_complete,
            'ranking_regret_within_synthesis_screen_ns': ranking_regret,
            'synthesis_area_screening_gap_ns': screening_gap,
            'unknown_visited': unresolved_visited, 'unknown_in_oracle': unresolved_all,
            'trace': trace, 'actual_new_eda_runs': 0,
            'scope': 'development table replay; all synthesis features known upfront; '
                     'logical lookups are not new backend executions or fresh confirmations'}
