"""One response-schema source for each v4 mode. No optimization recipes."""
import json
from .common import GateError, require

VERSION = 's2g.proposal-protocol.v4'
SYSTEM = 'Propose function-preserving implementation candidates. Return exactly one JSON object conforming to the supplied response schema.'
HEADER = '# Candidate generation\n'


def response_schema(mode):
    require(mode in ('typed', 'hybrid', 'freeform'), 'unsupported proposal mode')
    shared = {'action': {'type': 'string'}, 'hypothesis': {'type': 'string', 'maxLength': 1000}}
    typed = {'type': 'object', 'additionalProperties': False,
             'required': ['action', 'parent', 'edits', 'hypothesis'], 'properties': {
                 **shared, 'action': {'const': 'alu'}, 'parent': {'type': 'string', 'minLength': 1},
                 'edits': {'type': 'array', 'minItems': 1, 'maxItems': 4, 'items': {
                     'type': 'object', 'additionalProperties': False, 'required': ['op', 'dimension', 'value'],
                     'properties': {'op': {'const': 'set'},
                         'dimension': {'enum': ['addsub_share', 'shifter', 'shift_style', 'select']}, 'value': {}}}}}}
    free = {'type': 'object', 'additionalProperties': False, 'required': ['action', 'rtl', 'hypothesis'],
            'properties': {**shared, 'action': {'const': 'submit'}, 'rtl': {'type': 'string', 'minLength': 1}}}
    return typed if mode == 'typed' else free if mode == 'freeform' else {'oneOf': [typed, free]}


def validate(value, schema, path='reply'):
    """Validate the deliberately small JSON-schema subset emitted above."""
    if 'oneOf' in schema:
        matches = 0
        for branch in schema['oneOf']:
            try: validate(value, branch, path); matches += 1
            except GateError: pass
        require(matches == 1, path + ' does not match exactly one allowed reply format')
        return
    if 'const' in schema: require(value == schema['const'], path + ' has a forbidden value')
    if 'enum' in schema: require(value in schema['enum'], path + ' is outside the allowed vocabulary')
    kind = schema.get('type')
    if kind == 'object':
        require(isinstance(value, dict), path + ' must be an object')
        require(set(schema.get('required', [])) <= set(value), path + ' is missing required fields')
        if schema.get('additionalProperties') is False:
            require(set(value) <= set(schema['properties']), path + ' has unknown fields')
        for key, val in value.items(): validate(val, schema.get('properties', {}).get(key, {}), path + '.' + key)
    elif kind == 'array':
        require(isinstance(value, list), path + ' must be an array')
        require(schema.get('minItems', 0) <= len(value) <= schema.get('maxItems', len(value)), path + ' has wrong length')
        for val in value: validate(val, schema.get('items', {}), path + '[]')
    elif kind == 'string':
        require(isinstance(value, str), path + ' must be a string')
        require(schema.get('minLength', 0) <= len(value) <= schema.get('maxLength', len(value)), path + ' has wrong length')


def parse(text, mode):
    def unique(items):
        out = {}
        for key, value in items:
            require(key not in out, 'duplicate JSON key: ' + key); out[key] = value
        return out
    def invalid_constant(value):
        raise ValueError('non-JSON constant: ' + value)
    try: obj = json.loads(text or '', object_pairs_hook=unique, parse_constant=invalid_constant)
    except (ValueError, TypeError) as e: raise GateError('reply must be one complete JSON object') from e
    validate(obj, response_schema(mode))
    return obj


def rules(mode, n, threshold):
    structural = ('Use only listed parents and vocabulary values. Use 1..max_edits_per_proposal edits on distinct dimensions. '
                  'The raw golden configuration is an annotation; rendering it consumes a decision. ') if mode != 'freeform' else ''
    return ('Minimize the final routed area while satisfying the frozen functional and implementation acceptance gates. '
            f'The controller allocates exactly {n} submission decisions. Return one proposal at every decision; '
            'achieving an improvement does not end the allocation. The controller decides when the allocation ends. '
            'A proposal is a candidate for measurement; its quality is determined by the mandatory checks. '
            'Malformed, rejected and duplicate submissions consume one decision; duplicate RTL is not run twice. '
            'Every valid new proposal undergoes the same mandatory checks. Functionally and mapped-proved typed '
            'candidates remain eligible parents, including those not promoted to the online incumbent. '
            'The online incumbent follows the frozen synthesis area/timing promotion rule. After the allocation, '
            'the common final selector chooses the smallest routed-accepted implementation in the evaluated pool '
            f'with at least {threshold:.2%} area gain over the original, or retains the original. '
            'The threshold is an acceptance requirement, not a stopping objective. '
            'Spec, reference, testbench, constraints, vocabulary, libraries, checker and budgets are fixed. '
            + structural + 'The only permitted response formats are defined by this schema:\n' + json.dumps(response_schema(mode), sort_keys=True))
