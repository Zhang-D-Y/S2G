"""Fixed-allocation v4 protocol. Legacy/v3 code and roots remain immutable."""
import json
from pathlib import Path
from . import controller as legacy, controller_v3 as v3, feedback_v3 as fb, generation, measured_cache, protocol_v4 as protocol, provider
from .common import GateError, digest, identity, read, require, write
from .verify import PROOF_NAMES, rtl_policy

VERSION = 's2g.controller.v4'


def compliance(state, n, minimum):
    attempts = state['attempts']
    evaluated = {a['candidate'] for a in attempts if a.get('candidate')
                 and a.get('outcome') != 'DUPLICATE'
                 and state['candidates'].get(a['candidate'], {}).get('synth_run')}
    requests = [r for a in attempts for r in a['requests']]
    format_errors = sum(a.get('schema_compliant') is False for a in attempts)
    transport_errors = sum(bool(r.get('error')) for r in requests)
    infrastructure_error = str(state.get('stop_reason', '')).startswith('infrastructure_failure')
    complete = len(attempts) == len(requests) == n and all(a.get('outcome') for a in attempts)
    passed = complete and transport_errors == 0 and format_errors == 0 and len(evaluated) >= minimum
    return {'status': 'INCONCLUSIVE' if infrastructure_error or not complete or transport_errors else 'PASS' if passed else 'FAIL',
            'required_decisions': n, 'charged_decisions': len(attempts), 'requests': len(requests),
            'schema_errors': format_errors, 'transport_errors': transport_errors,
            'infrastructure_error': infrastructure_error,
            'typed_rendered': sum(bool(a.get('generation')) for a in attempts),
            'distinct_evaluated': len(evaluated), 'required_distinct': minimum,
            'gain_is_not_a_gate': True}


class Loop(v3.Loop):
    def __init__(self, root, loop_id, transport=None, ws=None):
        man = read(Path(root) / 'loops' / loop_id / 'manifest.json')
        require(man.get('controller_version') == VERSION, 'v4 requires its own registration')
        legacy.Loop.__init__(self, root, loop_id, transport, ws or v3.Workspace(root, man.get('evaluation_cache')))

    def prompt(self, packet_text, extra=''):
        require(not extra, 'v4 has no follow-up query channel')
        spec, _, _ = self.ws.verify()
        mode = self.policy['generation']['mode'];n = self.policy['budget']['candidate_submissions']
        ctx = self.generation_context()
        context = protocol.HEADER + json.dumps(ctx, sort_keys=True)
        require(len(context) <= self.policy['feedback']['generation_chars'], 'generation context exceeds frozen cap')
        contract = {k: spec[k] for k in ('top', 'ports', 'behavior', 'arithmetic', 'legal_inputs', 'requirements')}
        pol, reserved = self.rtl_contract()
        rules = protocol.rules(mode, n, self.policy['final_selection']['min_rel_area_improvement'])
        contract_text = '# Contract\n' + json.dumps(contract, sort_keys=True) + '\n' + json.dumps({
            'rtl_policy': pol, 'reserved_modules': sorted(set(reserved) | PROOF_NAMES)}, sort_keys=True)
        require(len(contract_text) <= self.policy['feedback']['contract_chars'], 'contract exceeds frozen cap')
        rtl = self.ws.rtl(self.state['incumbent'])
        require(len(rtl) <= self.policy['feedback']['max_rtl_chars'], 'RTL exceeds frozen cap')
        return '\n\n'.join([context, '# Protocol\n' + rules, contract_text,
            '# Decision allocation\n' + json.dumps({'total': n, 'charged': len(self.state['attempts']),
                'remaining': n - len(self.state['attempts'])}, sort_keys=True),
            f'# Online incumbent {self.state["incumbent"]}\n```verilog\n{rtl}\n```',
            '# Evidence supplied automatically\n' + packet_text,
            '# Previous decisions\n' + self.recent_text()])

    def on_request_candidate(self):
        last = self.state['attempts'][-1] if self.state['attempts'] else None
        if last and last.get('outcome') is None:
            path = self.dir / 'proposals' / last['proposal'] / 'candidate.v'
            self.goto('FREEZE_CANDIDATE' if last['correctness'] is None and path.exists() else 'BUILD_FEEDBACK',
                      note='finish an already returned decision before any new request')
            return
        why = self.stop_reason()
        if why: self.stop(why); return
        pid = f'p{len(self.state["attempts"]) + 1:03d}';pdir = self.dir / 'proposals' / pid
        inc = self.state['incumbent'];rc = self.recent_candidate()
        packet = fb.build_packet(evaluated=self.evaluated_snapshots(), loop=self.man, arm=self.man['arm'],
            incumbent=self.evidence_snapshot(inc),
            baseline=self.snap(self.man['baseline'], self.state['candidates'][self.man['baseline']]['synth_run']),
            recent=[{k: a.get(k) for k in ('proposal', 'candidate', 'correctness', 'promoted')}
                    for a in self.state['attempts']], budget=self.remaining(), caps=self.policy['feedback'],
            recent_candidate=self.evidence_snapshot(rc) if rc else None)
        packet['schema'] = 's2g.feedback.v4';packet.pop('query_catalog', None)
        try: packet_text, dropped = fb.render(packet, self.policy['feedback']['packet_chars'])
        except GateError as e: self.stop('mandatory_feedback_exceeds_cap: ' + str(e)); return
        write(pdir / 'packet.json', packet);self.state['last_catalog'] = []
        self.state['feedback_stats'][pid] = {'packet_chars': len(packet_text), 'dropped_lines': dropped,
            'truncated': packet['detail_selection']['truncated'], 'categories': sorted(packet['issue_counts'])}
        a = {'proposal': pid, 'parent': inc, 'comparison_incumbent': inc, 'candidate': None,
             'requests': [], 'queries': [], 'correctness': None, 'promoted': False, 'schema_compliant': None}
        self.state['inflight'] = a
        user = self.prompt(packet_text);cfg = self.policy['provider'];ledger = self.ledger()
        aid = f'model_request:{pid}:1';rid = identity([self.man['manifest_sha256'], pid, 1]);rdir = pdir / 'request-01'
        nbytes = len((protocol.SYSTEM + user).encode())
        if ledger and aid not in self.logged()[0]:
            worst = ledger.worst_case(ledger.snapshot()['pricing'], nbytes, cfg['max_tokens'], 1)
            if worst > ledger.headroom():
                self.state['inflight'] = None
                self.stop('budget_exhausted:currency_ceiling');return

        def call():
            if ledger: ledger.reserve(rid, nbytes, cfg['max_tokens'], 1, self.man['manifest_sha256'])
            result = provider.call(self.transport, cfg, protocol.SYSTEM, user, rdir, rid)
            if ledger: ledger.settle(rid, result['usage'], result['transport_attempts'])
            return result

        def recover(begin):
            if (rdir / 'response.json').exists():
                result = read(rdir / 'response.json')
                if ledger and rid in ledger.snapshot()['entries']:
                    ledger.settle(rid, result['usage'], result['transport_attempts'])
                return result
            if ledger: ledger.keep_unknown(rid, 'interrupted; not resent')
            return {'error': 'interrupted; not resent', 'content': None, 'transport_attempts': 1, 'usage': []}

        response = self.action(aid, call, recover);usage = [u or {} for u in response.get('usage') or []]
        a['requests'].append({'request': 1, 'request_id': rid, 'error': response.get('error'),
            'transport_requests': response['transport_attempts'], 'prompt_chars': len(protocol.SYSTEM) + len(user),
            'prompt_tokens': sum(u.get('prompt_tokens') or 0 for u in usage),
            'completion_tokens': sum(u.get('completion_tokens') or 0 for u in usage),
            'response_models': response.get('response_models'), 'reasoning_content': response.get('reasoning_content')})
        if response.get('error'):
            a['correctness'] = 'PROPOSAL_FAILED: ' + response['error']
        else:
            try:
                obj = protocol.parse(response.get('content'), self.policy['generation']['mode'])
                a['schema_compliant'] = True
            except GateError as e:
                a['schema_compliant'] = False;a['correctness'] = 'PROPOSAL_FAILED: protocol: ' + str(e)
            if a['schema_compliant']:
                try:
                    if obj['action'] == 'alu':
                        text, meta = generation.decode(self.man['generation'], obj, self.typed_parents())
                        a.update(parent=meta['parent'], generation=meta)
                    else: text = obj['rtl']
                    (pdir / 'candidate.v').write_text(text);a['hypothesis'] = obj['hypothesis']
                except (GateError, KeyError, TypeError, ValueError) as e:
                    a['correctness'] = 'PROPOSAL_FAILED: ' + str(e)
        self.state['attempts'].append(a);self.state['inflight'] = None
        self.goto('BUILD_FEEDBACK' if a['correctness'] else 'FREEZE_CANDIDATE')

    def summarize(self):
        result = super().summarize()
        result.update(controller_version=VERSION, protocol_version=protocol.VERSION,
                      compliance=compliance(self.state, self.policy['budget']['candidate_submissions'],
                                            self.policy['compliance']['minimum_distinct']))
        write(self.dir / 'summary.json', result)
        return result


def init(root, loop_id, arm, policy_path, transport, ws=None, cost_ledger=None):
    p = read(policy_path);b = p['budget'];n = b['candidate_submissions']
    require(p.get('controller_version') == VERSION, 'new v4 policy required')
    require(b['model_requests'] == n and b['query_calls'] == b['query_chars'] == 0, 'v4 requires N requests and zero queries')
    require(p['stop']['max_consecutive_no_change'] > n, 'no-change cannot end the fixed allocation')
    require(p['provider']['transport_retries'] == 0, 'v4 forbids transport retries')
    require(p['generation']['parent_policy'] == 'validated_typed_pool', 'shared parent eligibility required')
    require(type(p['compliance']['minimum_distinct']) is int and 1 <= p['compliance']['minimum_distinct'] <= n,
            'invalid compliance threshold')
    require(p['physical']['search_schedule'] == 'first_eligible' and p['physical']['search_quota'] >= n,
            'every eligible submission requires a search route')
    require(p['final_selection']['kind'] == 'routed_pool' and p['physical'].get('baseline') and p['physical']['final'],
            'shared routed selection and fresh confirmation required')
    require(b['physical_evaluations'] >= n + 3, 'physical budget must include fresh confirmations')
    binding = measured_cache.bind(root, p['evaluation_cache']['index'], p['evaluation_cache']['design']) if p.get('evaluation_cache') else None
    result = legacy.init(root, loop_id, arm, policy_path, transport, ws, cost_ledger)
    folder = Path(root) / 'loops' / loop_id;man = read(folder / 'manifest.json')
    man.update(controller_version=VERSION, evaluation_cache=binding,
               protocol={'version': protocol.VERSION, 'response_schema': protocol.response_schema(p['generation']['mode'])})
    man.pop('manifest_sha256');man['manifest_sha256'] = identity(man);write(folder / 'manifest.json', man)
    (folder / 'events.jsonl').write_text(json.dumps({'event': 'created', 'manifest': man['manifest_sha256'], 'controller_version': VERSION}) + '\n')
    return dict(result, manifest_sha256=man['manifest_sha256'])
