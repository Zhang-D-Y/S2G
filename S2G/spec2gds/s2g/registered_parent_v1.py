"""Restricted unchanged-state parent adapter, isolated from legacy controllers.

Positive-edge clk register identities are retained. Synthesis may remove a bit
only by tying its named output to a constant: its original D must then prove
equal to that constant for arbitrary original states. Every primary output must
be directly registered. All next states and next-edge outputs are proved at
once. The unreset parent is equivalent after its first clock edge; no retiming,
new state, reachability assumptions or general SEC are supported.
"""
import copy
from pathlib import Path
import re
import time

from . import backend, graphs, pipeline, synthesis, verify, workspace
from .common import (GateError, digest, files_manifest, read, require, stamp, tree_files,
                     write, ys)

VERSION = 's2g.registered-parent.v1'


def lower(ctx, folder, label, path, top, mapped=False):
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    script = ''
    if mapped:
        script += f'read_liberty -ignore_miss_func {ys(Path(ctx["platform_dir"])/ctx["liberty"])}\n'
    checkpoint=folder/(label+'_before_rom.json')
    script += (f'read_verilog -sv {ys(path)}\nhierarchy -check -top {top}\nproc\nflatten\nopt\n'
               f'check -assert\nwrite_json {ys(checkpoint)}\n')
    verify.yosys_script(ctx, folder, label+'_prepare', script)
    before=read(checkpoint)['modules'][top]
    for cell in before['cells'].values():
        require(not cell['type'].startswith('$memwr'),'writable memory unsupported')
        if cell['type'].startswith('$memrd'):
            require(int(cell['parameters']['CLK_ENABLE'],2)==0,'clocked memory read unsupported')
    verify.yosys_script(ctx,folder,label,f'read_json {ys(checkpoint)}\nmemory_map\nopt\ndffunmap\nopt_clean\n'
                        f'check -assert\nwrite_json {ys(folder/(label+".json"))}\n')
    return read(folder / (label+'.json'))['modules'][top]


def state_bits(module, expected=None, allow_constants=False):
    clock = module['ports'].get('clk')
    require(clock and clock['direction']=='input' and len(clock['bits'])==1, 'single clk input required')
    require(not any('init' in n.get('attributes', {}) for n in module['netnames'].values()), 'initialization unsupported')
    q_to_d = {}
    for cell in module['cells'].values():
        typ = cell['type']
        if typ in ('$dff','$_DFF_P_'):
            positive=typ=='$_DFF_P_' or int(cell['parameters']['CLK_POLARITY'],2)==1
            clock_pin='C' if typ=='$_DFF_P_' else 'CLK'
            require(positive and cell['connections'][clock_pin]==clock['bits'],
                    'register clock/edge changed')
            qs, ds = cell['connections']['Q'], cell['connections']['D']
            require(len(qs)==len(ds), 'register width mismatch')
            for q,d in zip(qs,ds):
                require(type(q) is int and q not in q_to_d, 'ambiguous register Q')
                q_to_d[q]=d
        else:
            require(not any(x in typ.lower() for x in ('dff','latch','mem','$ff')), 'unsupported state element: '+typ)
    require(q_to_d, 'registered parent has no state')
    if expected is None:
        aliases = {}
        for name, net in module['netnames'].items():
            if name.startswith('$') or '.' in name: continue
            for index,bit in enumerate(net['bits']):
                if bit in q_to_d: aliases.setdefault(bit,[]).append((name,index))
        require(all(q in aliases for q in q_to_d), 'register lacks stable top-level identity')
        keys = sorted(min(aliases[q],key=lambda p:(len(p[0]),p)) for q in q_to_d)
    else: keys = [tuple(x) for x in expected]
    require(len(set(keys))==len(keys), 'duplicate register identities')
    if not allow_constants:require(len(keys)==len(q_to_d), 'register count or identity changed')
    qbits=[];dbits=[]
    for name,index in keys:
        net=module['netnames'].get(name)
        require(net and index<len(net['bits']), 'register identity missing: '+name)
        q=net['bits'][index]
        if allow_constants and q in ('0','1'):
            qbits.append(q);dbits.append(q)
        else:
            require(q in q_to_d and q not in qbits, 'register correspondence changed: '+name)
            qbits.append(q);dbits.append(q_to_d[q])
    require({q for q in qbits if type(q) is int}==set(q_to_d),'extra or unmatched register state')
    return keys,qbits,dbits


def cut_model(ctx, folder, label, module, top, keys, allow_constants=False):
    _,qs,ds=state_bits(module,keys,allow_constants);m=copy.deepcopy(module)
    require('s2g_state' not in m['ports'] and 's2g_next_state' not in m['ports'], 'cut port collision')
    m['cells']={n:c for n,c in m['cells'].items() if c['type'] not in ('$dff','$_DFF_P_')}
    next_for={q:d for q,d in zip(qs,ds) if type(q) is int}
    for name,port in m['ports'].items():
        if port['direction']=='output':
            require(all(b in next_for or b in ('0','1') for b in port['bits']),
                    'only directly registered primary outputs supported')
            port['bits']=[next_for.get(b,b) for b in port['bits']]
            m['netnames'][name]['bits']=port['bits']
    allbits=[b for n in m['netnames'].values() for b in n['bits'] if type(b) is int]
    fresh=max(allbits+[1])+1;inputs=[]
    for q in qs:
        if type(q) is int:inputs.append(q)
        else:inputs.append(fresh);fresh+=1
    m['ports']['s2g_state']={'direction':'input','bits':inputs}
    m['ports']['s2g_next_state']={'direction':'output','bits':ds}
    m['netnames']['s2g_state']={'bits':inputs,'attributes':{}}
    m['netnames']['s2g_next_state']={'bits':ds,'attributes':{}}
    # D/Q ports intentionally share the original electrical bit identities.
    write(folder/(label+'_cut.json'),{'creator':VERSION,'modules':{top:m}})
    output=folder/(label+'_cut.v')
    verify.yosys_script(ctx,folder,label+'_emit',f'read_json {ys(folder/(label+"_cut.json"))}\n'
        f'hierarchy -top {top}\ncheck -assert\nwrite_verilog -noattr {ys(output)}\n')
    return output


def proof(ctx, run, name, reference, candidate, top, mapped=False):
    folder=Path(run)/name;folder.mkdir(parents=True,exist_ok=True)
    gold=lower(ctx,folder,'gold_lower',reference,top)
    gate=lower(ctx,folder,'gate_lower',candidate,top,mapped)
    require(gold['ports'].keys()==gate['ports'].keys(), 'parent port set changed')
    def interface(m):
        return {n:(p['direction'],len(p['bits']),p.get('signed',0)) for n,p in m['ports'].items()}
    require(interface(gold)==interface(gate),'parent interface changed')
    keys,_,_=state_bits(gold);_,gqs,_=state_bits(gate,keys,allow_constants=mapped)
    gp=cut_model(ctx,folder,'gold',gold,top,keys)
    cp=cut_model(ctx,folder,'gate',gate,top,keys,allow_constants=mapped)
    verify.proof(ctx,folder,'all_transition_and_outputs',gp,cp,top)
    result=dict(status='PASS',adapter=VERSION,register_bits=len(keys),state_identity=keys,
        scope='all binary inputs and all original states; every next-state bit and next-edge registered output',
        initial_state_relation='identity on retained named state; no reset/reachability assumptions',
        constant_state_bits_removed=[list(k) for k,q in zip(keys,gqs) if q in ('0','1')],
        valid_after_clock_edges=1,clock='clk positive edge')
    write(folder/'proof.json',result);return result


def functional(root,run,rtl,spec,ctx):
    require(spec['clocks']==['clk'] and not spec['resets'],'restricted clock/reset contract required')
    ref=Path(root)/'frozen/reference.v';top=spec['top']
    # Differential simulation samples after original #1 nonblocking updates.
    # No independent IEEE floating-point correctness claim is made.
    golden=Path(run)/'golden_tb.v'
    text=ref.read_text();text,n=re.subn(r'\bmodule\s+'+re.escape(top)+r'\b','module golden_'+top,text,count=1)
    require(n==1,'cannot rename reference for TB');golden.write_text(text)
    binary=Path(run)/'parent.vvp'
    verify.checked_job([ctx['tools']['iverilog'],'-g2012','-s','tb','-o',binary,rtl,golden,
                        Path(root)/'frozen/tb.v'],run,Path(run)/'parent_compile.log',ctx['timeout_s'])
    log=Path(run)/'parent_sim.log'
    verify.checked_job([ctx['tools']['vvp'],binary],run,log,ctx['timeout_s'])
    matches=re.findall(r'S2G_PASS checks=(\d+) failures=(\d+)',log.read_text())
    require(matches and all(int(n)>=spec['verification']['minimum_checks'] and int(f)==0 for n,f in matches),
            'parent TB lacks positive evidence')
    result=proof(ctx,run,'rtl_transition_proof',ref,rtl,top)
    write(Path(run)/'candidate.json',read(Path(run)/'rtl_transition_proof/gate_lower.json'))
    write(Path(run)/'reference.json',read(Path(run)/'rtl_transition_proof/gold_lower.json'))
    return dict(status='PASS',adapter=VERSION,rtl_proof=result,
                simulation='differential parent-cycle regression; not an independent FPU oracle')


def synth(root,run,rtl,spec,ctx):
    top=spec['top'];lib=Path(ctx['platform_dir'])/ctx['liberty'];mapped=Path(run)/'mapped.v'
    excludes=' '.join('-dont_use '+n for n in ctx['dont_use'])
    script=f'read_verilog -sv {ys(rtl)}\nsynth -top {top} -flatten -run begin:fine\nwrite_json {ys(Path(run)/"coarse.json")}\n'
    script+=f'synth -top {top} -flatten -run fine:\nread_liberty -lib {ys(lib)}\n'
    # Technology mapping can discover constant D inputs that the earlier
    # generic map missed. Remove those generic flops before dfflibmap; leaving
    # them creates constant-fed, unconstrained STA endpoints. No false paths.
    script+=f'abc -liberty {ys(lib)} {excludes}\nopt -full\ndfflibmap -liberty {ys(lib)}\n'
    script+=f'abc -liberty {ys(lib)} {excludes}\n'
    script+='hilomap -singleton -hicell '+' '.join(ctx['tiehi'])+' -locell '+' '.join(ctx['tielo'])+'\n'
    script+='insbuf -buf '+' '.join(ctx['buffer'])+'\n'
    script+=f'clean\nread_liberty -lib {ys(lib)}\ncheck -assert\ntee -q -o stat.json stat -json -liberty {ys(lib)}\n'
    script+=f'write_verilog -noattr -noexpr {ys(mapped)}\n'
    verify.yosys_script(ctx,run,'synthesis',script)
    verify.yosys_script(ctx,run,'canonical_netlist',f'read_liberty -lib {ys(lib)}\nread_verilog {ys(mapped)}\n'
        f'hierarchy -check -top {top}\nwrite_json {ys(Path(run)/"mapped.json")}\n')
    result=proof(ctx,run,'mapped_transition_proof',Path(root)/'frozen/reference.v',mapped,top,True)
    return dict(status='PASS',mapped_proof='PASS',adapter=VERSION,transition_proof=result,netlist_sha256=digest(mapped))


def collect(root,run,spec,ctx,rtl_hash):
    # Keep the legacy collector's raw record. Its combinational-state warning
    # is interpreted separately only in this explicitly registered adapter.
    raw=synthesis.collect(root,run,spec,ctx,rtl_hash);ev=copy.deepcopy(raw)
    ev['schema']=VERSION+'.synthesis-evidence';ev['contract']='unchanged-register transition/output proof'
    folder=Path(run)/'mapped_transition_proof'
    proof_record=read(folder/'proof.json');require(proof_record['status']=='PASS','no mapped transition proof')
    module=read(folder/'gate_lower.json')['modules'][spec['top']]
    static_outputs=constant_outputs(module)
    sta=Path(run)/'sta'
    parsed=parse_static_aware_sta((sta/'sta.log').read_text(),(sta/'paths.json').read_text(),
                                  read(sta/'sta.job.json'),static_outputs)
    ev['timing'].update(status=parsed['status'],reason=parsed['reason'],
        coverage=parsed.get('static_endpoint_coverage'),raw_check_setup=parsed['check_setup'])
    if parsed['status']=='VALID':
        for key in ('setup_ws','hold_ws','setup_tns'):
            ev['metrics'][key]=synthesis.metric(round(parsed[key]*1e9,6),'ns',
                basis='same raw OpenSTA measurements; only proved literal-constant outputs excluded from dynamic endpoint coverage')
        ev['metrics']['unconstrained_endpoints']=synthesis.metric(parsed['unconstrained_endpoints'],'count')
    ev['static_output_evidence']=dict(outputs=static_outputs,transition_proof_sha256=digest(folder/'proof.json'),
                                    expanded_netlist_sha256=digest(folder/'gate_lower.json'))
    ev['issues']=[i for i in synthesis.issues_from(ev) if 'state/memory cells inferred in a combinational contract' not in i['summary']]
    ev['blocking_categories']=sorted({i['category'] for i in ev['issues'] if i['severity']=='blocking'})
    write(Path(run)/'parent_synthesis_evidence.json',ev);return ev


def constant_outputs(module):
    return [name if len(p['bits'])==1 else f'{name}[{index}]'
            for name,p in module['ports'].items() if p['direction']=='output'
            for index,bit in enumerate(p['bits']) if bit in ('0','1')]


def parse_static_aware_sta(log,paths,job,static_outputs):
    """Keep raw warnings; distinguish no-path static outputs from untimed logic.

    Callers derive static_outputs only from the expanded netlist that passed
    the all-transition/output proof. This never excuses a clock or internal pin.
    """
    raw=synthesis.parse_sta(log,paths,job)
    lines=raw.get('check_setup',[])
    if raw['status']!='UNKNOWN' or not lines:return raw
    match=re.fullmatch(r'Warning: There (?:is|are) (\d+) unconstrained endpoints?\.',lines[0])
    names=lines[1:]
    if not (match and int(match[1])==len(names) and len(set(names))==len(names)
            and names and set(names)<=set(static_outputs)):return raw
    # Only this exact check_setup block is reclassified. Other warnings,
    # missing clocks, non-finite slack and tool errors retain their old gates.
    filtered=re.sub(r'(S2G_CHECK_SETUP_BEGIN\n).*?(S2G_CHECK_SETUP_END)',r'\1\2',log,count=1,flags=re.S)
    parsed=synthesis.parse_sta(filtered,paths,job)
    parsed['check_setup']=lines
    parsed['static_endpoint_coverage']=dict(raw_unconstrained_count=len(names),proved_static_outputs=names,
        unconstrained_dynamic_endpoints=parsed['unconstrained_endpoints'],
        scope='no timing paths launch into literal constant outputs; original warning retained; not false-path SDC exceptions')
    return parsed


def evaluate(root,cid):
    root=Path(root).resolve();spec,ctx,freeze=workspace.verify(root)
    require(ctx.get('sequential_adapter')==VERSION,'explicit versioned parent adapter required')
    with workspace.locked(root):
        p=root/'candidates'/cid;rec=read(p/'record.json')
        require(rec['status']=='SUBMITTED','no automatic parent retry')
        require(digest(p/'rtl.v')==rec['rtl_hash'] and rec['freeze_hash']==digest(root/'freeze.json'),'candidate binding changed')
        total=sum(len(list(d.glob('run-*'))) for d in (root/'candidates').iterdir())
        require(total<ctx['tool_run_budget'],'parent tool budget exhausted; failures count')
        run=p/'run-000';run.mkdir();rec['status']='RUNNING';write(p/'record.json',rec)
    start=time.monotonic();ledger=dict(schema=VERSION+'.run',candidate=cid,run=run.name,status='RUNNING',
        stages={},rtl_hash=rec['rtl_hash'],freeze_hash=rec['freeze_hash'],started_at=stamp(),
        implementation=files_manifest(tree_files(Path(__file__).parent)))
    write(run/'ledger.json',ledger);risk={};signoff={}
    try:
        ledger['functional']=functional(root,run,p/'rtl.v',spec,ctx);write(run/'ledger.json',ledger)
        ledger['synthesis']=synth(root,run,p/'rtl.v',spec,ctx)
        ev=collect(root,run,spec,ctx,rec['rtl_hash']);require(ev['timing']['status']=='VALID','parent STA invalid')
        ledger['synthesis_evidence']=synthesis.summary(ev);write(run/'ledger.json',ledger)
        bd,cfg=backend.configure(root,run,spec,ctx)
        results=bd/'work/results'/ctx['platform']/spec['top']/'base'
        for stage,filename in backend.STAGES:
            backend.invoke(root,bd,cfg,ctx,{'placement':'place'}.get(stage,stage))
            odb=results/filename;require(odb.is_file(),'parent stage ODB absent')
            ledger['stages'][stage]=backend.export_stage(run,spec,ctx,stage,odb,results);write(run/'ledger.json',ledger)
        ledger['postroute_equivalence']=proof(ctx,run,'postroute_transition_proof',root/'frozen/reference.v',
                                              run/'stages/finish/logical.v',spec['top'],True)
        write(run/'ledger.json',ledger)
        risk=backend.measure(run,results,ctx);signoff=backend.signoff(run,ctx,results);ledger['status']='COMPLETE'
    except (GateError,OSError,ValueError,KeyError) as error:ledger.update(status='FAILED',error=str(error))
    finally:
        if (run/'risk.json').exists():risk=read(run/'risk.json')
        if (run/'signoff.json').exists():signoff=read(run/'signoff.json')
        ledger.update(elapsed_s=round(time.monotonic()-start,3),completed_at=stamp());write(run/'ledger.json',ledger)
        accepted=pipeline.acceptance(ledger,risk,signoff,ctx)
        accepted.update(adapter=VERSION,candidate=cid,run=run.name,rtl_hash=rec['rtl_hash'],freeze_hash=rec['freeze_hash'])
        write(run/'acceptance.json',accepted)
        write(run/'evidence.json',dict(files=files_manifest([f for f in tree_files(run) if f.name!='evidence.json'])))
        with workspace.locked(root):
            rec=read(p/'record.json');rec.update(status='EVALUATED' if ledger['status']=='COMPLETE' else 'FAILED',last_run=run.name)
            write(p/'record.json',rec)
    return dict(status=ledger['status'],acceptance=accepted,error=ledger.get('error'),run=str(run))
