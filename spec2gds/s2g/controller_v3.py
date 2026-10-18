"""Version 3 loop: opt-in measured cache, all-candidate history, fresh final runs.

Legacy controller.py and frozen v1/v2 artifacts are deliberately unchanged.
The request state machine below is a versioned copy of legacy on_request_candidate;
its sole change is the mandatory all-candidate packet. Recovery/budgets stay shared.
"""
import json
import re
import time
from pathlib import Path
from . import controller as legacy, feedback_v3 as fb, generation, measured_cache, provider as pv
from .common import GateError, digest, identity, read, require, write, worst_slack
from .controller import SYSTEM, Infra


class Workspace(legacy.Workspace):
    def __init__(self, root, binding=None):
        super().__init__(root)
        self.binding, self.cache_allowed = binding, False

    def evaluate(self, cid, until):
        if self.binding and self.cache_allowed:
            result = measured_cache.evaluate(self.root, cid, until, self.binding)
            if result is not None:
                return result
        return super().evaluate(cid, until)

    def snapshot(self, cid, run=None):
        run = run or self.record(cid)['last_run']
        if (self.root / 'candidates' / cid / run / 'cache-receipt.json').is_file():
            require(self.binding is not None, 'cache receipt without a frozen binding')
            return measured_cache.snapshot(self.root, cid, run, self.binding)
        return super().snapshot(cid, run)

    def costs(self, cid):
        out = super().costs(cid)
        out['cache_hits'] = len(list((self.root / 'candidates' / cid).glob('run-*/cache-receipt.json')))
        return out


def signature(s):
    p = s.get('physical') or {};r = p.get('risk') or {}
    return {'mapped_area': legacy.metric_value(s, 'mapped_area'),
            'synthesis_setup_ws': legacy.metric_value(s, 'setup_ws'),
            'fingerprint': (s.get('synthesis') or {}).get('structure', {}).get('fingerprint'),
            'acceptance': p.get('acceptance', {}).get('status'), 'gates': p.get('acceptance', {}).get('gates'),
            'area_um2': r.get('area_um2'), 'setup_ws_ns': worst_slack(r, 'setup'),
            'hold_ws_ns': worst_slack(r, 'hold'), 'repair_net_edits': r.get('repair', {}).get('net_edits'),
            'parasitics': r.get('parasitics', {}).get('provenance')}


class Loop(legacy.Loop):
    def __init__(self, root, loop_id, transport=None, ws=None):
        man = read(Path(root) / 'loops' / loop_id / 'manifest.json')
        require(man.get('controller_version') == 's2g.controller.v3', 'v3 requires its own registration')
        super().__init__(root, loop_id, transport, ws or Workspace(root, man.get('evaluation_cache')))

    def goto(self, state, **why):
        # The legacy finalizer sets its label before v3 has checked fresh/cache
        # agreement. Keep FINAL_CONFIRMATION durable until those checks commit.
        if state == 'COMPLETE' and self.state['state'] == 'FINAL_CONFIRMATION' \
                and not self.state.get('final', {}).get('fresh_checks_complete'):
            self.save()
            return
        super().goto(state, **why)

    def check_identity(self):
        super().check_identity()
        if self.man.get('evaluation_cache'):
            measured_cache.check(self.man['evaluation_cache'])

    def evaluate(self, cid, until):
        if isinstance(self.ws, Workspace):
            self.ws.cache_allowed = self.state['state'] != 'FINAL_CONFIRMATION' and (
                cid == self.man['baseline'] or self.state['candidates'].get(cid, {}).get('generation', {}).get('kind') == 'alu_rendered')
        return super().evaluate(cid, until)

    def evaluated_snapshots(self):
        return [self.evidence_snapshot(cid) for cid, info in self.state['candidates'].items() if info.get('synth_run')]

    def on_request_candidate(self):
        last = self.state['attempts'][-1] if self.state['attempts'] else None
        if last is not None and last.get('outcome') is None:
            # An attempt recorded by an older state commit but never routed onward: finish it first,
            # because its slot is already spent and a returned candidate must still be verified.
            if last['correctness'] == 'MODEL_STOPPED':
                last['outcome'] = 'MODEL_STOPPED'
                self.stop('model_reported_no_justified_rtl_action')
            elif last['correctness'] is None and (self.dir / 'proposals' / last['proposal'] / 'candidate.v').is_file():
                self.goto('FREEZE_CANDIDATE', note='resumed unfinished proposal ' + last['proposal'])
            else:
                self.goto('BUILD_FEEDBACK', note='resumed unfinished proposal ' + last['proposal'])
            return
        why = self.stop_reason()
        if why:
            self.stop(why); return
        n = len(self.state['attempts']) + 1
        pid = f'p{n:03d}'
        pdir = self.dir / 'proposals' / pid
        inc = self.state['incumbent']
        inc_snap = self.evidence_snapshot(inc)
        base_snap = self.snap(self.man['baseline'], self.state['candidates'][self.man['baseline']]['synth_run'])
        rc = self.recent_candidate()
        packet = fb.build_packet(evaluated=self.evaluated_snapshots(), loop=self.man, arm=self.man['arm'], incumbent=inc_snap, baseline=base_snap,
                                 recent=[{k: a.get(k) for k in ('proposal', 'candidate', 'correctness', 'promoted')}
                                         for a in self.state['attempts'][-self.policy['feedback']['recent_attempts']:]],
                                 budget=self.remaining(), caps=self.policy['feedback'],
                                 recent_candidate=self.evidence_snapshot(rc) if rc else None)
        try:
            packet_text, dropped = fb.render(packet, self.policy['feedback']['packet_chars'])
        except GateError as e:
            self.stop('mandatory_feedback_exceeds_cap: ' + str(e)); return
        write(pdir / 'packet.json', packet)
        self.state['last_catalog'] = packet['query_catalog']
        self.state['feedback_stats'][pid] = {'packet_chars': len(packet_text), 'dropped_lines': dropped,
                                             'truncated': packet['detail_selection']['truncated'],
                                             'categories': sorted(packet['issue_counts'])}
        attempt = {'proposal': pid, 'parent': inc, 'comparison_incumbent': inc,
                   'candidate': None, 'requests': [], 'queries': [],
                   'correctness': None, 'promoted': False}
        self.state['inflight'] = attempt  # replaced wholesale on replay; persisted with every action
        extra = ''
        while True:
            if self.remaining()['model_requests'] <= 0:
                attempt['correctness'] = 'PROPOSAL_FAILED: model request budget exhausted'
                break
            k = len(attempt['requests']) + 1
            user = self.prompt(packet_text, extra)
            rdir = pdir / f'request-{k:02d}'
            rid = identity([self.man['manifest_sha256'], pid, k])  # unique across loops sharing a cost ledger
            cfg = self.policy['provider']
            nbytes, tries = len((SYSTEM + user).encode()), 1 + cfg.get('transport_retries', 0)
            ledger = self.ledger()
            aid = f'model_request:{pid}:{k}'
            if ledger and aid not in self.logged()[0]:  # replayed requests were reserved when first begun
                worst = ledger.worst_case(ledger.snapshot()['pricing'], nbytes, cfg['max_tokens'], tries)
                if worst > ledger.headroom():
                    if not attempt['requests']:  # nothing sent for this proposal: stop without spending its slot
                        self.state['inflight'] = None
                        self.stop(f'budget_exhausted:currency_ceiling (worst case {worst} > headroom {ledger.headroom()})')
                        return
                    attempt['correctness'] = 'PROPOSAL_FAILED: currency ceiling reached during queries'
                    break

            def call():
                if ledger:
                    ledger.reserve(rid, nbytes, cfg['max_tokens'], tries, self.man['manifest_sha256'])
                r = pv.call(self.transport, cfg, SYSTEM, user, rdir, rid)
                if ledger:
                    ledger.settle(rid, r['usage'], r['transport_attempts'])
                return r

            def recover(begin):  # a request may have completed: reuse its response, never resend
                if (rdir / 'response.json').is_file():
                    r = read(rdir / 'response.json')
                    if ledger and rid in ledger.snapshot()['entries']:
                        ledger.settle(rid, r['usage'], r['transport_attempts'])
                    return r
                if ledger:
                    ledger.keep_unknown(rid, 'interrupted before a response was saved')
                return {'error': 'interrupted; outcome unknown and not resent', 'content': None, 'transport_attempts': 1,
                        'usage': [], 'request_id': rid}
            resp = self.action(aid, call, recover)
            usage = [u or {} for u in resp.get('usage') or []]
            attempt['requests'].append({'request': k, 'error': resp.get('error'), 'request_id': rid,
                                        'transport_requests': resp['transport_attempts'],
                                        'prompt_chars': len(SYSTEM) + len(user),
                                        'prompt_tokens': sum(u.get('prompt_tokens') or 0 for u in usage),
                                        'completion_tokens': sum(u.get('completion_tokens') or 0 for u in usage),
                                        'response_models': resp.get('response_models'),
                                        'reasoning_content': resp.get('reasoning_content')})
            obj = pv.extract_json(resp.get('content')) if not resp.get('error') else None
            modes = ('submit', 'query', 'stop', 'alu') if self.man.get('generation') else ('submit', 'query', 'stop')
            if resp.get('error') or not obj or obj.get('action') not in modes:
                attempt['correctness'] = 'PROPOSAL_FAILED: ' + (resp.get('error') or 'reply is not a valid action object')
                break
            if obj['action'] == 'stop':
                attempt['correctness'] = attempt['outcome'] = 'MODEL_STOPPED'
                attempt['hypothesis'] = str(obj.get('reason'))[:500]
                break
            if obj['action'] == 'query':
                extra = '# Query results\n' + self.answer_queries(obj.get('queries'), attempt)
                continue
            if obj['action'] == 'alu':
                try:
                    text, meta = generation.decode(self.man['generation'], obj, self.typed_parents())
                except (GateError, KeyError, TypeError, ValueError) as e:
                    attempt['correctness'] = 'PROPOSAL_FAILED: ' + str(e)
                    break
                attempt.update(parent=meta['parent'], generation=meta)
                (pdir / 'candidate.v').write_text(text)
                attempt['hypothesis'] = str(obj.get('hypothesis'))[:1000]
                break
            if self.man.get('generation', {}).get('settings', {}).get('mode') == 'typed':
                attempt['correctness'] = 'PROPOSAL_FAILED: free-form submit is disabled in typed mode'
                break
            if not isinstance(obj.get('rtl'), str):
                attempt['correctness'] = 'PROPOSAL_FAILED: submit without rtl text'
                break
            (pdir / 'candidate.v').write_text(obj['rtl'])
            attempt['hypothesis'] = str(obj.get('hypothesis'))[:1000]
            break
        # The attempt and the next state are committed by the single save inside goto()/stop(), so a
        # crash can never leave a spent slot whose returned candidate is skipped.
        self.state['attempts'].append(attempt)  # failed and stopped proposals spend the slot too
        self.state['inflight'] = None
        if attempt['correctness'] == 'MODEL_STOPPED':
            self.stop('model_reported_no_justified_rtl_action')
        elif attempt['correctness']:
            self.goto('BUILD_FEEDBACK')
        else:
            self.goto('FREEZE_CANDIDATE')

    def on_final_confirmation(self):
        base = self.man['baseline']
        conf = self.state.setdefault('final', {'repeats': {}, 'physical': {}})
        if 'selection' not in conf:
            pool = {cid: self.snap(cid, info.get('phys_run') or info['synth_run'])
                    for cid, info in self.state['candidates'].items() if info.get('synth_run')}
            for cid, s in pool.items():
                s['physical_scheduled_run_missing'] = not self.state['candidates'][cid].get('phys_run')
            conf['selection'] = legacy.routed_pool_selection(self.policy, base, pool)
            conf['selection']['online_incumbent'] = self.state['incumbent']
            self.state['incumbent'] = conf['selection']['winner']
            conf['search_signatures'] = {cid: signature(pool[cid]) for cid in
                                         dict.fromkeys([self.state['incumbent'], base])}
            self.save()
        # Commit removal before calling any fresh tool. On recovery a finished fresh
        # run remains referenced, and the common action log prevents duplicate runs.
        if not conf.get('fresh_confirmation_requested'):
            for cid in conf['search_signatures']:
                info = self.state['candidates'][cid]
                info['search_phys_run'] = info.pop('phys_run', None)
            conf['fresh_confirmation_requested'] = True
            self.save()
        super().on_final_confirmation()
        missing = list(conf.get('unmet_requirements', []))
        agreement = {}
        for cid, expected in conf['search_signatures'].items():
            info = self.state['candidates'][cid]
            run = conf['physical'].get(cid, {}).get('run')
            fresh = bool(run) and not (self.root / 'candidates' / cid / run / 'cache-receipt.json').exists()
            s = self.snap(cid, run) if fresh else None
            agreement[cid] = {'fresh': fresh, 'matches_search': s is not None and signature(s) == expected}
            if not fresh:
                missing.append('fresh routed confirmation missing: ' + cid)
            elif not agreement[cid]['matches_search']:
                missing.append('fresh decision metrics differ from search: ' + cid)
        winner = conf['physical'].get(self.state['incumbent'], {}).get('area_um2')
        golden = conf['physical'].get(base, {}).get('area_um2')
        gain = (golden - winner) / golden if golden and winner is not None else None
        if self.state['incumbent'] != base and (gain is None or gain < self.policy['final_selection']['min_rel_area_improvement']):
            missing.append('fresh routed gain below the frozen improvement threshold')
        conf.update(fresh_confirmation=agreement, confirmed_routed_gain_rel=gain,
                    unmet_requirements=sorted(set(missing)), fresh_checks_complete=True)
        if missing and conf['label'] != 'PHYSICALLY_REJECTED':
            conf['label'] = 'SYNTHESIS_PROVISIONAL'
        self.goto('COMPLETE', label=conf['label'])

    def summarize(self):
        out = super().summarize()
        base = self.man['baseline']
        base_s = self.snap(base, self.state['candidates'][base]['synth_run']) if self.state['candidates'].get(base, {}).get('synth_run') else None
        conf = self.state.get('final') or {}
        br = conf.get('physical', {}).get(base, {}).get('area_um2')
        if br is None and base_s and self.state['candidates'][base].get('search_phys_run'):
            b = self.snap(base, self.state['candidates'][base]['search_phys_run'])
            br = (b.get('physical') or {}).get('risk', {}).get('area_um2')
        mechanisms = []
        configs = []
        for a in self.state['attempts']:
            g = a.get('generation')
            if g:
                configs.append(identity(g['config']))
            cid = a.get('candidate')
            if not cid or a.get('outcome') == 'DUPLICATE':
                continue
            info = self.state['candidates'].get(cid, {})
            if not info.get('synth_run'):
                continue
            s = self.snap(cid, info.get('search_phys_run') or info.get('phys_run') or info['synth_run'])
            p = s.get('physical') or {};r = p.get('risk') or {}
            slack = legacy.metric_value(s, 'setup_ws')
            changed = bool(s.get('synthesis') and base_s and base_s.get('synthesis')) and (
                s['synthesis']['structure']['fingerprint'] != base_s['synthesis']['structure']['fingerprint'])
            gain = (br - r['area_um2']) / br if br and r.get('area_um2') is not None else None
            hit = slack is not None and slack < self.policy['objective']['setup_ws_min_ns'] and changed \
                and p.get('acceptance', {}).get('status') == 'ACCEPTED' and gain is not None \
                and gain >= self.policy['final_selection']['min_rel_area_improvement']
            mechanisms.append({'proposal': a['proposal'], 'candidate': cid, 'negative_synthesis_slack': slack is not None and slack < 0,
                               'synthesis_ws_ns': slack, 'routed_area_gain_rel': gain,
                               'synthesis_rejected_routed_accepted_better': bool(hit)})
        selected = self.state['incumbent']
        out.update(controller_version='s2g.controller.v3', mechanism={
            'evaluated_proposals': mechanisms,
            'recovered_proposals': sum(m['synthesis_rejected_routed_accepted_better'] for m in mechanisms),
            'selected_recovered_candidate': any(m['candidate'] == selected and m['synthesis_rejected_routed_accepted_better'] for m in mechanisms),
            'typed_proposals': len(configs), 'distinct_configurations': len(set(configs)),
            'repeated_configurations': len(configs) - len(set(configs))},
            evaluation_cache={'enabled': bool(self.man.get('evaluation_cache')),
                              'hits': sum(self.ws.costs(c).get('cache_hits', 0) for c in self.state['candidates'])})
        write(self.dir / 'summary.json', out)
        return out


def init(root, loop_id, arm, policy_path, transport, ws=None, cost_ledger=None):
    policy = read(policy_path)
    require(policy.get('controller_version') == 's2g.controller.v3', 'new v3 policy required')
    require(policy['generation']['parent_policy'] == 'validated_typed_pool', 'v3 uses a shared validated parent pool')
    require(policy['final_selection']['kind'] == 'routed_pool' and policy['physical'].get('baseline')
            and policy['physical']['final'], 'v3 requires routed-pool selection and confirmation')
    require(policy['budget']['physical_evaluations'] >= policy['budget']['candidate_submissions'] + 3,
            'v3 physical budget must cover search baseline/proposals plus two fresh confirmations')
    binding = None
    if policy.get('evaluation_cache'):
        c = policy['evaluation_cache']
        binding = measured_cache.bind(root, c['index'], c['design'])
    result = legacy.init(root, loop_id, arm, policy_path, transport, ws, cost_ledger)
    folder = Path(root) / 'loops' / loop_id
    man = read(folder / 'manifest.json')
    man.update(controller_version='s2g.controller.v3', evaluation_cache=binding)
    man.pop('manifest_sha256');man['manifest_sha256'] = identity(man)
    write(folder / 'manifest.json', man)
    (folder / 'events.jsonl').write_text(json.dumps({'event': 'created', 'manifest': man['manifest_sha256'],
                                                   'controller_version': 's2g.controller.v3'}) + '\n')
    return dict(result, manifest_sha256=man['manifest_sha256'])
