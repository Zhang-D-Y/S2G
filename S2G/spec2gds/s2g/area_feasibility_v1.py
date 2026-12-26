"""Final-area screens with training-source separation and evaluator-only costs.

Reuse timing_replay_v1 for label revelation and final acceptance. Every screen
retains the same synthesis-slack order. No controller or measured-cache changes.
"""
from dataclasses import asdict
import statistics

from .common import identity, require
from . import timing_replay_v1 as timing

VERSION = 's2g.area-feasibility.v1'
STRATEGIES = ('synthesis_hard', 'synthesis_relaxed', 'no_area_prefilter',
              'predicted_ratio', 'predicted_linear')
RELAXATION_GRID = (1., 1.025, 1.05, 1.10, 1.15, 1.20, 1.30, 1.50)


def fit(training, outcomes, *, golden_id, evaluation_family, ratios=(1., .9),
        relaxation_grid=RELAXATION_GRID, recall_target=.95, source_audit_sha256):
    """Fit only whole-source training groups; no evaluation outcomes are arguments."""
    require(training and golden_id in {c.candidate_id for c in training}, 'training golden missing')
    require(len({c.candidate_id for c in training}) == len(training), 'duplicate training identifier')
    require({c.candidate_id for c in training} == set(outcomes), 'training labels/identities differ')
    groups = sorted({c.design_family for c in training})
    require(evaluation_family not in groups, 'evaluation source occurs in training groups')
    require(timing.finite(recall_target) and 0 < recall_target <= 1, 'invalid training recall target')
    require(relaxation_grid and tuple(sorted(set(relaxation_grid))) == tuple(relaxation_grid)
            and all(timing.finite(x) and x >= 1 for x in relaxation_grid), 'invalid relaxation grid')
    require(ratios and all(timing.finite(r) and 0 < r <= 1 for r in ratios), 'invalid area ratios')
    require(isinstance(source_audit_sha256, str) and len(source_audit_sha256) == 64,
            'training label source digest required')
    golden = next(c for c in training if c.candidate_id == golden_id)
    golden_out = outcomes[golden_id]
    require(timing.finite(golden.synth_area_um2) and golden.synth_area_um2 > 0 and
            golden_out.known and timing.finite(golden_out.area_um2) and golden_out.area_um2 > 0,
            'training golden area is unknown')
    unique = timing.deduplicate(tuple(c for c in training if c.candidate_id != golden_id))
    samples = []
    for c in unique:
        out = outcomes[c.candidate_id]
        if out.known and timing.finite(c.synth_area_um2) and c.synth_area_um2 > 0 and \
                timing.finite(out.area_um2) and out.area_um2 > 0:
            samples.append({'candidate_id': c.candidate_id, 'design_family': c.design_family,
                'rtl_sha256': c.rtl_sha256, 'mapped_netlist_sha256': c.mapped_netlist_sha256,
                'synthesis_source_sha256': c.synthesis_source_sha256,
                'synth_area_um2': c.synth_area_um2, 'final_area_um2': out.area_um2})
    require(samples, 'no finite training area labels')
    ratios_xy = [s['final_area_um2']/s['synth_area_um2'] for s in samples]
    scale = statistics.median(ratios_xy)
    mx = statistics.mean(s['synth_area_um2'] for s in samples)
    my = statistics.mean(s['final_area_um2'] for s in samples)
    variance = sum((s['synth_area_um2']-mx)**2 for s in samples)
    slope = sum((s['synth_area_um2']-mx)*(s['final_area_um2']-my) for s in samples)/variance \
        if variance else scale
    intercept, fallback = my-slope*mx if variance else 0., None
    if slope <= 0:
        slope, intercept, fallback = scale, 0., 'nonpositive slope; ratio fallback'
    require(all(timing.finite(v) for v in (scale, slope, intercept)) and scale > 0,
            'nonfinite fitted model')
    relaxed = {}
    for ratio in ratios:
        feasible = [s for s in samples if s['final_area_um2'] <= ratio*golden_out.area_um2]
        curve = [{'factor': factor, 'retained': sum(s['synth_area_um2'] <=
            factor*ratio*golden.synth_area_um2 for s in feasible)} for factor in relaxation_grid]
        chosen = next((x for x in curve if feasible and x['retained']/len(feasible) >= recall_target), curve[-1])
        relaxed[str(ratio)] = {'factor': chosen['factor'], 'area_feasible_training_count': len(feasible),
            'training_recall': chosen['retained']/len(feasible) if feasible else None,
            'target_met': bool(feasible) and chosen['retained']/len(feasible) >= recall_target,
            'curve': curve}
    manifest = {'schema': VERSION + '.training', 'training_groups': groups,
        'evaluation_family_excluded': evaluation_family, 'source_audit_sha256': source_audit_sha256,
        'samples': samples, 'raw_training_variants_excluding_golden': len(training)-1,
        'sample_rule': 'non-golden exact-mapped-byte representatives with known finite areas; '
                       'circuit rejection is not an area-label exclusion',
        'golden_reference': {'candidate': golden.public(), 'outcome': asdict(golden_out)}}
    model = {'schema': VERSION + '.calibration', 'training_groups': groups,
        'evaluation_family': evaluation_family, 'training_samples': len(samples),
        'median_final_over_synthesis_ratio': scale, 'linear_slope': slope,
        'linear_intercept_um2': intercept, 'linear_fallback': fallback,
        'relaxed_synthesis': relaxed, 'recall_target': recall_target,
        'relaxation_grid': list(relaxation_grid), 'training_identity': identity(manifest),
        'scope': 'two-source development transfer; no random variant split or unseen-design claim'}
    return model, manifest


def prediction(features, model, strategy):
    require(strategy in ('predicted_ratio', 'predicted_linear'), 'not a prediction screen')
    require(features['design_family'] == model['evaluation_family'] and
            features['design_family'] not in model['training_groups'], 'prediction source split mismatch')
    x = features['synth_area_um2']
    if not timing.finite(x) or x <= 0:
        return None
    y = x*model['median_final_over_synthesis_ratio'] if strategy == 'predicted_ratio' else \
        x*model['linear_slope']+model['linear_intercept_um2']
    return y if timing.finite(y) and y > 0 else None


def screen(features, strategy, model, *, ratio, actual_area_cap_um2, synth_area_cap_um2):
    """No outcome/acceptance/actual candidate area is available to this function."""
    require(strategy in STRATEGIES, 'unknown area screen')
    require(features['design_family'] == model['evaluation_family'] and
            features['design_family'] not in model['training_groups'], 'screen source split mismatch')
    if not timing.finite(features['synth_setup_ws_ns']) or not timing.finite(features['synth_area_um2']):
        return None
    if strategy == 'no_area_prefilter':
        return True
    if strategy == 'synthesis_hard':
        return features['synth_area_um2'] <= synth_area_cap_um2
    if strategy == 'synthesis_relaxed':
        return features['synth_area_um2'] <= synth_area_cap_um2*model['relaxed_synthesis'][str(ratio)]['factor']
    value = prediction(features, model, strategy)
    return value <= actual_area_cap_um2 if value is not None else None


def selector(strategy, model, ratio):
    def pick(available, history, context):
        eligible = [c for c in available if screen(c, strategy, model, ratio=ratio,
                    actual_area_cap_um2=context['area_cap_um2'],
                    synth_area_cap_um2=context['synth_area_cap_um2']) is True]
        return min(eligible, key=lambda c: (-c['synth_setup_ws_ns'], c['candidate_id']))['candidate_id'] \
            if eligible else None
    pick.__name__ = strategy
    return pick


def evaluate(candidates, outcomes, *, golden_id, strategy, model, ratio, budget, dedup=False):
    """Run the existing reveal loop, then count area errors and charged waste."""
    golden = next(c for c in candidates if c.candidate_id == golden_id)
    require(outcomes[golden_id].known and timing.finite(outcomes[golden_id].area_um2)
            and timing.finite(golden.synth_area_um2), 'known evaluation golden required')
    cap, synth_cap = ratio*outcomes[golden_id].area_um2, ratio*golden.synth_area_um2
    result = timing.replay(candidates, outcomes, golden_id=golden_id, budget=budget,
        policy=selector(strategy, model, ratio), area_cap_um2=cap,
        synth_area_cap_um2=synth_cap, dedup=dedup)
    pool = tuple(c for c in candidates if c.candidate_id != golden_id)
    pool = timing.deduplicate(pool) if dedup else pool
    confusion = dict(area_true_admit=0, area_false_admit=0, area_false_reject=0,
                     area_true_reject=0, unknown_truth=0, unknown_screen=0,
                     fully_qualified_false_reject=0)
    for c in pool:
        allowed = screen(c.public(), strategy, model, ratio=ratio,
                         actual_area_cap_um2=cap, synth_area_cap_um2=synth_cap)
        actual = outcomes[c.candidate_id]
        if allowed is None:
            confusion['unknown_screen'] += 1
        if not actual.known or actual.area_um2 is None:
            confusion['unknown_truth'] += 1
            continue
        if allowed is None:
            continue
        valid_area = actual.area_um2 <= cap
        key = 'area_' + ('true_' if allowed == valid_area else 'false_') + ('admit' if allowed else 'reject')
        confusion[key] += 1
        if not allowed and actual.qualified(cap):
            confusion['fully_qualified_false_reject'] += 1
    charged = dict(queried_feasible=0, queried_area_over_cap=0, queried_other_gate_failure=0, queried_unknown=0)
    first_feasible = None
    for step in result['trace']:
        actual = outcomes[step['selected']]
        if not actual.known or actual.area_um2 is None:
            category = 'queried_unknown'
        elif actual.area_um2 > cap:
            category = 'queried_area_over_cap'
        elif actual.acceptance == 'ACCEPTED' and actual.setup_ws_ns is None:
            category = 'queried_unknown'
        elif actual.qualified(cap):
            category = 'queried_feasible'
            if first_feasible is None:
                first_feasible = step['decision']
        else:
            category = 'queried_other_gate_failure'
        charged[category] += 1
    require(sum(charged.values()) == result['search_lookups'], 'unaccounted backend query')
    result.update(area_screen=strategy, area_ratio=ratio, training_groups=model['training_groups'],
        evaluation_family=model['evaluation_family'], fitted_model_sha256=identity(model),
        area_confusion=confusion, query_costs=charged, first_feasible_search_query=first_feasible,
        golden_is_feasible=outcomes[golden_id].qualified(cap),
        unused_search_budget=budget-result['search_lookups'],
        scope='development source-to-source transfer; deterministic lookup allocation; '
              'all synthesis already obtained; no new design trial or online generation')
    # The inherited screen-specific oracle is defined for the OLD hard screen.
    # Keep it explicitly named as a reference, not as the new policy's oracle.
    result['hard_synthesis_screen_reference'] = {k: result.pop(k) for k in (
        'synthesis_screen_oracle_selected', 'synthesis_screen_oracle_slack_ns',
        'synthesis_screen_oracle_complete', 'ranking_regret_within_synthesis_screen_ns',
        'synthesis_area_screening_gap_ns')}
    return result
