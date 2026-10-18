"""Opt-in combinational verification representation with ROMs expanded before SAT.

Legacy gates are unchanged. Expanding memories does not permit state: post-expansion
flops, latches or remaining memory cells are rejected by the functional gate.
"""
from pathlib import Path
import re
from . import verify as legacy
from .common import read,require,checked_job,ys

VERSION='s2g.constant-rom-verification.v1'


def proof(ctx,run,name,golden,candidate,top,mapped=False):
    lib=Path(ctx['platform_dir'])/ctx['liberty']
    def side(path,label,celllib=False):
        s='design -reset\n'
        if celllib:s+=f'read_liberty -ignore_miss_func {ys(lib)}\n'
        s+=f'read_verilog -sv {ys(path)}\nhierarchy -top {top}\nproc\nflatten\nmemory_map\nopt\n'
        s+=f'rename {top} {label}\ndesign -stash {label}\n'
        return s
    script=side(golden,'gold')+side(candidate,'gate',mapped)
    script+='design -reset\ndesign -copy-from gold -as gold gold\ndesign -copy-from gate -as gate gate\n'
    script+='miter -equiv -flatten gold gate miter\nhierarchy -top miter\nopt_clean\n'
    script+='sat -verify -prove trigger 0 -show-inputs -show-outputs miter\n'
    legacy.yosys_script(ctx,run,name,script,'SAT proof finished - no model found: SUCCESS!')
    return {'status':'PASS','method':'binary combinational SAT after memory_map',
            'adapter':VERSION,'two_state':True}


def functional(root,run,rtl,spec,ctx):
    require(not spec['clocks'] and not spec['resets'] and spec['latency_cycles']==0,'combinational contract required')
    run=Path(run);top=spec['top'];tools=ctx['tools'];gold=Path(root)/'frozen/reference.v'
    policy=legacy.rtl_policy(ctx);reserved=legacy.module_names((Path(root)/'frozen/tb.v').read_text())
    for label,path in [('candidate',rtl),('reference',gold)]:
        why=legacy.rtl_violation(Path(path).read_text(),top,policy,reserved)
        require(why is None,f'{label} RTL outside frozen contract: {why}')
        legacy.yosys_script(ctx,run,'lint_'+label,
            f'read_verilog -sv {ys(path)}\nhierarchy -check -top {top}\nproc\nflatten\nmemory_map\nopt\ncheck -assert\nwrite_json {ys(run/(label+".json"))}')
        mod=read(run/(label+'.json'))['modules'][top]
        actual={k:{'direction':p['direction'],'width':len(p['bits']),'signed':bool(p.get('signed',0))} for k,p in mod['ports'].items()}
        require(actual==spec['ports'],'interface differs from frozen spec')
        require(not any(any(x in cell['type'].lower() for x in ('dff','latch','mem','$ff')) for cell in mod['cells'].values()),
                'state remains after constant-ROM expansion')
        sim=run/(label+'.vvp')
        checked_job([tools['iverilog'],'-g2012','-s',spec['verification']['tb_top'],'-o',sim,path,Path(root)/'frozen/tb.v'],run,run/(label+'_compile.log'))
        checked_job([tools['vvp'],sim],run,run/(label+'_sim.log'),ctx['timeout_s'])
        text=(run/(label+'_sim.log')).read_text();v=spec['verification']
        matches=re.findall(re.escape(v['pass_marker'])+r' checks=(\d+) failures=(\d+)',text)
        require(matches and all(int(n)>=v['minimum_checks'] and int(f)==0 for n,f in matches)
                and not re.search(r'\b(?:FATAL|ERROR|S2G_FAIL)\b',text),'TB lacks positive passing evidence')
    proof(ctx,run,'rtl_equivalence',gold,rtl,top)
    return {'status':'PASS','adapter':VERSION,'domain':'all binary inputs, combinational','reference_also_tested':True}
