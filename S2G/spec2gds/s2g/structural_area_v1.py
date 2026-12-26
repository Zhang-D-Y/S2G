"""Fixed ridge ablation on synthesis-only features, with source-level isolation."""
import math

from . import netlist, timing_replay_v1 as timing
from .common import identity, require

VERSION = 's2g.structural-area.v1'
GROUPS = ('area_only', 'area_shifter', 'area_shifter_mux_fanout')
SHIFTERS = ('separate', 'right_merged', 'reverse_right', 'reverse_left')
FEATURE_KEYS = {'synth_area_um2', 'shifter', 'mux_fraction', 'internal_fanout_p95'}
NUMERIC = {'synth_area_um2', 'mux_fraction', 'internal_fanout_p95'}


def validate_features(row):
    require(isinstance(row, dict) and set(row) == FEATURE_KEYS, 'exactly four synthesis features required')
    require(all(timing.finite(row[k]) for k in NUMERIC), 'nonfinite synthesis feature')
    require(row['synth_area_um2'] > 0 and 0 <= row['mux_fraction'] <= 1 and
            row['internal_fanout_p95'] >= 0, 'invalid synthesis feature range')
    require(row['shifter'] in SHIFTERS, 'unknown shifter organization')


def extract(mapped, top, synthesis, config):
    """No risk, placement, routing or acceptance objects are accepted as inputs."""
    graph = netlist.Mapped(mapped, top, {})
    require(not graph.unknown and graph.cells, 'mapped pin directions/cells required')
    area = synthesis['metrics']['mapped_area']
    require(area.get('status') == 'VALID' and area.get('unit') == 'um^2', 'valid area unit required')
    histogram = {}
    for cell in graph.cells.values():
        histogram[cell['type']] = histogram.get(cell['type'], 0) + 1
    require(histogram == synthesis['cell_histogram'], 'mapped cell histogram changed')
    require(len(graph.cells) == synthesis['metrics']['cell_count']['value'], 'cell count mismatch')
    loads = sorted(len(graph.sinks.get(bit, ())) for bit, driver in graph.driver.items()
                   if type(bit) is int and not driver[0].startswith('port:input:'))
    require(loads, 'no cell-output nets for internal fanout p95')
    muxes = sum(n for name, n in histogram.items() if name.startswith('MUX'))
    features = {'synth_area_um2': area['value'], 'shifter': config['shifter'],
                'mux_fraction': muxes/len(graph.cells),
                'internal_fanout_p95': loads[math.ceil(.95*len(loads))-1]}
    validate_features(features)
    return features


def columns(group):
    require(group in GROUPS, 'unknown feature ablation')
    out = ['synth_area_um2']
    if group != 'area_only':
        out += ['shifter='+s for s in SHIFTERS[1:]]
    if group == 'area_shifter_mux_fanout':
        out += ['mux_fraction', 'internal_fanout_p95']
    return out


def encode(row, names):
    validate_features(row)
    return [float(row['shifter'] == name.split('=', 1)[1]) if name.startswith('shifter=')
            else float(row[name]) for name in names]


def solve_positive_definite(matrix, vector):
    """Cholesky solve for at most six fixed columns; no external ML dependency."""
    n = len(vector);lower = [[0.]*n for _ in range(n)]
    for i in range(n):
        for j in range(i+1):
            residual = matrix[i][j]-sum(lower[i][k]*lower[j][k] for k in range(j))
            if i == j:
                require(timing.finite(residual) and residual > 0, 'ridge system is not positive definite')
                lower[i][j] = math.sqrt(residual)
            else:
                lower[i][j] = residual/lower[j][j]
    forward = [0.]*n
    for i in range(n):
        forward[i] = (vector[i]-sum(lower[i][k]*forward[k] for k in range(i)))/lower[i][i]
    beta = [0.]*n
    for i in range(n-1, -1, -1):
        beta[i] = (forward[i]-sum(lower[k][i]*beta[k] for k in range(i+1, n)))/lower[i][i]
    return beta


def fit(training, features, outcomes, *, golden_id, evaluation_family, group,
        source_audit_sha256, ridge_alpha=1.):
    require(timing.finite(ridge_alpha) and ridge_alpha > 0, 'positive finite ridge alpha required')
    ids = {c.candidate_id for c in training}
    require(len(ids) == len(training) and set(features) == ids-{golden_id} and ids == set(outcomes) and golden_id in ids,
            'training candidates/features/labels must match exactly')
    families = sorted({c.design_family for c in training})
    require(evaluation_family not in families, 'evaluation family occurs in training')
    unique = timing.deduplicate(tuple(c for c in training if c.candidate_id != golden_id))
    require(len(unique) == len(training)-1, 'fit expects the complete pre-deduplicated source pool')
    names = columns(group);samples = []
    for candidate in sorted(unique, key=lambda c: c.candidate_id):
        raw, actual = features[candidate.candidate_id], outcomes[candidate.candidate_id]
        validate_features(raw)
        if actual.known and timing.finite(actual.area_um2) and actual.area_um2 > 0:
            samples.append({'candidate_id': candidate.candidate_id, 'design_family': candidate.design_family,
                'features': dict(raw), 'final_area_um2': actual.area_um2, 'rtl_sha256': candidate.rtl_sha256,
                'synthesis_source_sha256': candidate.synthesis_source_sha256,
                'mapped_netlist_sha256': candidate.mapped_netlist_sha256})
    require(len(samples) >= 2, 'at least two finite training labels required')
    raw_x = [encode(s['features'], names) for s in samples];n = len(samples);p = len(names)
    means, scales = [], []
    for j, name in enumerate(names):
        constant = all(row[j] == raw_x[0][j] for row in raw_x)
        mean = (raw_x[0][j] if constant else math.fsum(row[j] for row in raw_x)/n) if name in NUMERIC else 0.
        variance = sum((row[j]-mean)**2 for row in raw_x)/n if name in NUMERIC else 1.
        means.append(mean);scales.append(math.sqrt(variance) if variance > 0 else 1.)
    x = [[(row[j]-means[j])/scales[j] for j in range(p)] for row in raw_x]
    xm = [sum(row[j] for row in x)/n for j in range(p)]
    ym = sum(s['final_area_um2'] for s in samples)/n
    centered = [[row[j]-xm[j] for j in range(p)] for row in x]
    xtx = [[sum(row[i]*row[j] for row in centered)+(ridge_alpha if i == j else 0.)
            for j in range(p)] for i in range(p)]
    xty = [sum(row[j]*(s['final_area_um2']-ym) for row, s in zip(centered, samples)) for j in range(p)]
    beta = solve_positive_definite(xtx, xty);intercept = ym-sum(a*b for a,b in zip(xm,beta))
    require(all(timing.finite(v) for v in beta+[intercept]+means+scales), 'nonfinite fitted parameter')
    manifest = {'schema': VERSION+'.training', 'training_groups': families,
        'evaluation_family_excluded': evaluation_family, 'source_audit_sha256': source_audit_sha256,
        'target': 'final_area_um2', 'golden_excluded_from_fit': golden_id, 'samples': samples,
        'sample_rule': 'all unique non-golden variants with known area, including circuit-rejected variants'}
    model = {'schema': VERSION+'.model', 'model_class': 'ridge', 'group': group, 'ridge_alpha': ridge_alpha,
        'objective': 'sum squared errors + alpha * sum(beta^2); unpenalized intercept',
        'target': 'final_area_um2', 'columns': names, 'training_mean': means, 'training_scale': scales,
        'coefficients': beta, 'intercept_um2': intercept, 'training_groups': families,
        'evaluation_family': evaluation_family, 'training_samples': n,
        'normalization': 'training-source non-golden numeric columns only; population std; zero std -> 1',
        'category_encoding': 'fixed vocabulary one-hot, separate reference; dummy columns not scaled',
        'training_identity': identity(manifest), 'uncertainty': None,
        'scope': 'two inspected development sources; not an unseen test or online generator'}
    return model, manifest


def predict(features, model, *, design_family):
    require(design_family == model['evaluation_family'] and design_family not in model['training_groups'],
            'prediction source split mismatch')
    raw = encode(features, model['columns'])
    x = [(v-m)/s for v,m,s in zip(raw,model['training_mean'],model['training_scale'])]
    value = model['intercept_um2']+sum(a*b for a,b in zip(x,model['coefficients']))
    return value if timing.finite(value) and value > 0 else None


def selector(model, features):
    def pick(available, history, context):
        eligible = []
        for candidate in available:
            value = predict(features[candidate['candidate_id']], model, design_family=candidate['design_family'])
            if value is not None and value <= context['area_cap_um2'] and timing.finite(candidate['synth_setup_ws_ns']):
                eligible.append(candidate)
        return min(eligible,key=lambda c:(-c['synth_setup_ws_ns'],c['candidate_id']))['candidate_id'] if eligible else None
    pick.__name__ = model['group']
    return pick


def decision_change(new, reference, *, quality_tolerance_ns=1e-6, minimum_gain_ns=.01):
    """Feasibility, quality and costs decide continuation; MAE is not an input."""
    nf, rf = new['found_feasible'], reference['found_feasible']
    if rf and not nf:
        return {'nonworse': False, 'strict_gain': False, 'reason': 'lost_feasibility'}
    if nf and not rf:
        return {'nonworse': True, 'strict_gain': True, 'reason': 'recovered_feasibility'}
    if not nf:
        return {'nonworse': new['over_area_queries'] <= reference['over_area_queries'],
                'strict_gain': False, 'reason': 'neither_found_feasible'}
    delta = new['best_slack_ns']-reference['best_slack_ns']
    nonworse = delta >= -quality_tolerance_ns and new['over_area_queries'] <= reference['over_area_queries'] \
        and new['first_feasible_query'] <= reference['first_feasible_query']
    strict = delta >= minimum_gain_ns or new['over_area_queries'] < reference['over_area_queries'] \
        or new['first_feasible_query'] < reference['first_feasible_query']
    return {'nonworse': nonworse, 'strict_gain': strict, 'slack_delta_ns': delta,
            'over_area_query_delta': new['over_area_queries']-reference['over_area_queries'],
            'first_feasible_query_delta': new['first_feasible_query']-reference['first_feasible_query']}


def evaluate(candidates, outcomes, *, golden_id, policy, budget, ratio):
    """Evaluate the exact deduplicated pool; reveal every charged query to evaluator only."""
    gold = next(c for c in candidates if c.candidate_id == golden_id)
    require(len(timing.deduplicate(candidates)) == len(candidates), 'duplicate mapped structure in replay')
    cap = ratio*outcomes[golden_id].area_um2
    result = timing.replay(candidates, outcomes, golden_id=golden_id, policy=policy,
        budget=budget, area_cap_um2=cap, synth_area_cap_um2=ratio*gold.synth_area_um2)
    counts = dict(over_area_queries=0, feasible_queries=0, other_gate_failures=0, unknown_queries=0)
    first = None
    for index, step in enumerate(result['trace'], 1):
        actual = outcomes[step['selected']]
        if not actual.known or not timing.finite(actual.area_um2):
            key = 'unknown_queries'
        elif actual.area_um2 > cap:
            key = 'over_area_queries'
        elif actual.qualified(cap):
            key = 'feasible_queries'
            if first is None: first = index
        elif not timing.finite(actual.setup_ws_ns):
            key = 'unknown_queries'
        else:
            key = 'other_gate_failures'
        counts[key] += 1
    require(sum(counts.values()) == result['search_lookups'], 'query accounting mismatch')
    return result, dict(counts, found_feasible=result['status']=='FEASIBLE',
        first_feasible_query=0 if outcomes[golden_id].qualified(cap) else first,
        best_slack_ns=result['known_best_slack_ns'], regret_ns=result['regret_ns'],
        oracle_slack_ns=result['oracle_best_slack_ns'], search_queries=result['search_lookups'],
        unused_search_budget=budget-result['search_lookups'], selected=result['selected'],
        selected_area_um2=result['selected_area_um2'], status=result['status'],
        golden_is_feasible=outcomes[golden_id].qualified(cap))


def continuation(rows):
    primary = [r for r in rows if r['area_ratio'] == .9]
    indexed = {(r['design'],r['strategy'],r['budget']):r for r in primary};answer = {}
    designs={r['design'] for r in primary}
    require(len(designs)==2 and len(indexed)==len(primary) and set(indexed)=={
        (d,s,b) for d in designs for s in ('synthesis_hard',)+GROUPS for b in (1,2,4,8)},
        'complete paired primary grid required for continuation')
    for group in GROUPS[1:]:
        comparisons = []
        for row in (r for r in primary if r['strategy'] == group):
            for baseline in ('synthesis_hard','area_only'):
                result = decision_change(row,indexed[(row['design'],baseline,row['budget'])])
                comparisons.append(dict(design=row['design'],budget=row['budget'],baseline=baseline,**result))
        gains_both = all(any(c['strict_gain'] for c in comparisons if c['baseline'] == baseline)
                         for baseline in ('synthesis_hard','area_only'))
        no_regression = all(c['nonworse'] for c in comparisons)
        label = 'ADVANCE_TO_NEW_DESIGN_CONFIRMATION' if gains_both and no_regression else \
            'TRADEOFF_ONLY' if gains_both else 'NO_JOINT_DECISION_BENEFIT'
        answer[group] = {'label':label,'nonworse_in_all_primary_comparisons':no_regression,
                         'strict_gain_against_both_references':gains_both,'comparisons':comparisons}
    return {'schema':VERSION+'.continuation','primary_area_ratio':.9,
            'quality_tolerance_ns':1e-6,'minimum_quality_gain_ns':.01,
            'cost_gain':'one fewer over-area query or earlier feasible query; only when feasible',
            'scope':'conservative development continuation gate, not significance or online authorization',
            'models':answer}
