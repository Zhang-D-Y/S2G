"""Write-once advisory predictions, separate from all measured evidence/cache data."""
from copy import deepcopy
from pathlib import Path
import json

from .common import identity, read, require
from .timing_replay_v1 import finite

VERSION = 's2g.prediction-shadow.v1'


def model_spec(*, model_id, version, artifact_sha256, training_manifest_sha256,
               training_groups=(), kind='untrained_baseline', evaluation_role='development'):
    require(kind in ('untrained_baseline', 'learned'), 'unknown predictor kind')
    require(evaluation_role in ('development', 'held_out'), 'unknown evaluation role')
    require(isinstance(model_id, str) and model_id and isinstance(version, str) and version,
            'model id/version required')
    require(isinstance(artifact_sha256, str) and len(artifact_sha256) == 64 and
            all(c in '0123456789abcdef' for c in artifact_sha256), 'model artifact digest required')
    require(all(isinstance(g, str) and g for g in training_groups) and
            len(set(training_groups)) == len(training_groups), 'invalid training groups')
    if kind == 'learned':
        require(training_groups and isinstance(training_manifest_sha256, str) and
                len(training_manifest_sha256) == 64 and
                all(c in '0123456789abcdef' for c in training_manifest_sha256),
                'learned predictor requires declared training provenance')
    else:
        require(not training_groups and training_manifest_sha256 is None,
                'untrained baseline cannot claim training provenance')
    return {'model_id': model_id, 'version': version, 'artifact_sha256': artifact_sha256,
            'training_manifest_sha256': training_manifest_sha256,
            'training_groups': sorted(training_groups), 'kind': kind,
            'evaluation_role': evaluation_role, 'provenance_status': 'declared_not_independently_audited'}


def request(candidate, model, *, observation_id):
    require(isinstance(observation_id, str) and observation_id, 'observation id required')
    # Revalidate externally supplied metadata; no arbitrary model extras survive.
    canonical = model_spec(**{k: model[k] for k in ('model_id', 'version', 'artifact_sha256',
        'training_manifest_sha256', 'training_groups', 'kind', 'evaluation_role')})
    overlap = candidate.design_family in canonical['training_groups']
    require(not (canonical['evaluation_role'] == 'held_out' and overlap),
            'held-out design family occurs in training groups')
    payload = {'schema': VERSION + '.request', 'candidate': candidate.public(), 'model': canonical,
               'observation_id': observation_id, 'features_as_of': 'mapped_synthesis_before_reveal',
               'training_group_overlap': overlap, 'parentage':
               'unknown' if candidate.parent_id is None else 'caller_bound',
               'advisory_only': True,
               'time_scope': 'replay ordering only; not a historical pre-route prediction'}
    payload['request_sha256'] = identity(payload)
    return payload


def record(folder, candidate, model, predictor, *, observation_id):
    req = request(candidate, model, observation_id=observation_id)
    result = predictor(deepcopy(req['candidate']))
    require(isinstance(result, dict) and set(result) == {'area_um2', 'setup_ws_ns'},
            'predictor must return only area_um2 and setup_ws_ns')
    predictions = {}
    for name, unit in (('area_um2', 'um^2'), ('setup_ws_ns', 'ns')):
        value = result[name]
        require(isinstance(value, dict) and set(value) == {'value', 'reason'}, 'metric value/reason required')
        number, reason = value['value'], value['reason']
        require(number is None or finite(number), 'nonfinite prediction')
        require(name != 'area_um2' or number is None or number > 0, 'predicted area must be positive')
        require(reason is None or isinstance(reason, str), 'invalid prediction reason')
        require(number is not None or isinstance(reason, str) and reason, 'missing prediction needs a reason')
        predictions[name] = {'value': number, 'reason': reason, 'unit': unit,
                             'status': 'VALID' if number is not None else 'UNKNOWN',
                             'evidence_kind': 'PREDICTED', 'calibrated_uncertainty': None}
    out = {'schema': VERSION, 'request': req, 'predictions': predictions,
           'advisory_only': True, 'selection_effect': 'NONE', 'actual_measurements': None}
    out['record_sha256'] = identity(out)
    path = Path(folder) / (req['request_sha256'] + '.json')
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open('x') as stream:
            stream.write(json.dumps(out, sort_keys=True, indent=2, allow_nan=False) + '\n')
    except FileExistsError:
        require(read(path) == out, 'existing immutable prediction differs')
    return out


def synthesis_identity(features):
    """Untrained plumbing control; these are intentionally not physical estimates."""
    return {name: {'value': features[source], 'reason':
                  'untrained synthesis-identity control; no physical calibration'}
            for name, source in (('area_um2', 'synth_area_um2'), ('setup_ws_ns', 'synth_setup_ws_ns'))}
