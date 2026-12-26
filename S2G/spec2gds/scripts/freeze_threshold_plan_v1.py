#!/usr/bin/env python3
"""Freeze the threshold input/calibration slice; never launch model or physical jobs."""
import argparse
import json
from pathlib import Path
import re
import shutil
import sys
BASE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(BASE))
from s2g.common import digest,files_manifest,identity,read,require,stamp,tree_files,verify_manifest,write
from s2g import threshold_clock_v1 as clock

CALIB=BASE/'runs/threshold-clock-calibration-v2'
PLAN=BASE.parent/'docs/Threshold_IR_and_Verification_Plan_v0.3_EN.md'


def profiles():
    gelu=json.loads(re.findall(r'```json\n(.*?)\n```',PLAN.read_text(),re.S)[0])
    require(len(gelu)==64,'literal table required');out=[]
    for w in (12,16):
        for ow in (4,8):
            q=w-7;shifts=[3,1,2,1] if ow==4 else [0,0,1,0]
            rows=[]
            for i,(a,b,s,table,m,c) in enumerate([(1,0,q,'relu64',1,0),(3,1,q+1,'gelu64',1,0),
                                                (-3,-1,q+1,'gelu64',3,1),(0,-8,0,'gelu64',1,0)]):
                rows.append({'row_id':i,'a':a,'b':b,'s':s,'table':table,'m':m,'c':c,'r':shifts[i]})
            semantic={'schema':'s2g.threshold-profile.v1','top':'act','input_bits':w,'output_bits':ow,'channel_bits':2,
                'input_signed':True,'output_signed':True,'intermediate_bits':w+4,'latency_cycles':0,
                'legal_inputs':'all binary input/channel values','rounding':'nearest_even',
                'intermediate_overflow':'forbidden; range proof required','activation_index_saturation':[-32,31],
                'table_value_bits':8,'table_value_signed':True,'output_saturation':[-(1<<(ow-1)),(1<<(ow-1))-1],
                'rows':rows,'tables':{'gelu64':gelu,'relu64':[max(0,2*(k-32)) for k in range(64)]}}
            out.append({'profile_id':f'qact-w{w}-o{ow}-v1','phase':'calibration_slice' if ow==4 else 'successor_semantics_only',
                        'semantic':semantic,'semantic_sha256':identity(semantic),
                        'clock_period_ns':6.9 if ow==4 else None,'model_stage_authorized':False})
    return out


def records():
    rows=[('G','Primary','unfused','native','none','default',None),
          ('L','Primary','F','dense_truth_table','none','default',None)]
    for form,lower,topology in [('I','interval','none'),('S','signed_sum','serial')]:
        for b in ('N','A','F'):rows.append((b+'-'+form,'Primary',b,lower,topology,'private',None))
    for b in ('N','A','F'):rows.append((b+'-B','Secondary',b,'signed_sum','balanced','private',b+'-S'))
    for rid,b,lower,topology,parent in [('A-I-C','A','interval','none','A-I'),('F-I-C','F','interval','none','F-I'),
                                       ('F-S-C','F','signed_sum','serial','F-S')]:
        rows.append((rid,'Secondary',b,lower,topology,'equal_input_threshold',parent))
    return [{'record_id':rid,'role':role,'global_baseline':'dense_truth_table' if lower=='dense_truth_table' else None,
             'row_choices':[] if lower=='dense_truth_table' else [
                 {'row_id':i,'fusion_boundary':b,'lowering':lower,'sum_topology':topology} for i in range(4)],
             'sharing_policy':sharing,'controlled_reference':parent} for rid,role,b,lower,topology,sharing,parent in rows]


def freeze(root):
    root=Path(root).resolve();require(root.is_relative_to(BASE.parent) and not root.exists(),'new registration root under S2G required')
    result=read(CALIB/'clock-result.json');m=read(CALIB/'calibration.json')
    require(identity({k:v for k,v in result.items() if k!='result_sha256'})==result['result_sha256'],'clock result changed')
    require(result['calibration_sha256']==m['calibration_sha256'] and result['status']=='PASS','unqualified calibration')
    verify_manifest(m['sources']);verify_manifest(m['inputs']);verify_manifest(result['evidence'])
    require(result['selected_period_ns']==6.9 and clock.confirm(6.9,[r['setup_ws_ns'] for r in result['confirmation']]),'clock margin invalid')
    portable=read(CALIB/'portable-comparison.json');require(portable['status']=='PASS','portable evidence not checked')
    root.mkdir(parents=True);shutil.copy2(PLAN,root/'plan.md');shutil.copy2(CALIB/'selected.sdc',root/'constraints.sdc')
    shutil.copy2(CALIB/'context.json',root/'context.json');write(root/'clock-rule.json',clock.RULE)
    write(root/'clock-result.json',result);write(root/'portable-policy.json',{'schema':'s2g.portable-evidence.v1',
         'raw_hashes_required':True,'path_root':'<RUN>','vvp_symbols':'alpha-renamed outside quoted strings',
         'binary_and_unknown_formats':'raw hashes only','cache_authorization':False})
    write(root/'records.json',records());profs=profiles();write(root/'family.json',{'family_id':'threshold-F1',
         'profiles':[{k:v for k,v in p.items() if k!='semantic'} for p in profs],
         'split':'development; probes already inspected','model_registration':None})
    for p in profs:
        folder=root/'profiles'/p['profile_id'];write(folder/'profile.json',p)
        if p['phase']=='calibration_slice':
            w=p['semantic']['input_bits']
            for filename in ('reference.v','tb.v','expected.mem'):
                shutil.copy2(CALIB/f'w{w}/frozen'/filename,folder/filename)
            shutil.copy2(root/'constraints.sdc',folder/'constraints.sdc')
    sources={**m['sources'],**m['inputs'],**result['evidence'],**files_manifest([PLAN,Path(__file__),
       CALIB/'clock-result.json',CALIB/'portable-comparison.json',
       BASE/'tests/test_constant_rom_verify.py',BASE/'tests/test_threshold_freeze_support.py'])}
    for path in [Path(x) for x in sources if Path(x).is_relative_to(BASE/'s2g') or Path(x).is_relative_to(BASE/'scripts')
                 or Path(x).is_relative_to(BASE/'tests')]:
        dest=root/'code_snapshot'/path.relative_to(BASE);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,dest)
    man={'schema':'s2g.threshold-plan-registration.v0.3','created_at':stamp(),'status':'INPUT_PLAN_FROZEN',
         'scope':'two 4-bit-output profiles, fourteen requested records each, exhaustive synthesis calibration slice',
         'model_calls':0,'model_stage_authorized':False,'physical_schedule':None,
         'implementation_qualification':'NOT_RUN: production per-row IR compiler/renderer still to be implemented',
         'profiles':[{k:v for k,v in p.items() if k!='semantic'} for p in profs],
         'records_per_calibration_profile':14,'requested_records':28,'max_evaluated_before_dedup':27,
         'resource_policy':{'dense_case_max_entries':65536,'generation_elaboration_timeout_s':60,'synthesis_timeout_s':120},
         'clock_period_ns':6.9,'clock_sdc_sha256':digest(root/'constraints.sdc'),
         'clock_result_sha256':result['result_sha256'],'portable_payload_sha256':portable['portable_payload_sha256'],
         'notes':['Successor 8-bit-output profiles bind semantics only; no clock or evaluation/model authorization.',
                  'Enumerate the complete fourteen-record slice; do not use it as an LLM search experiment.',
                  'Current calibration uses versioned constant-ROM verification; generic legacy gates remain unchanged.'],
         'sources':sources,'outputs':files_manifest(tree_files(root))}
    man['registration_sha256']=identity(man);write(root/'registration.json',man);return man


def verify(root):
    m=read(Path(root)/'registration.json')
    require(identity({k:v for k,v in m.items() if k!='registration_sha256'})==m['registration_sha256'],'registration changed')
    verify_manifest(m['sources']);verify_manifest(m['outputs']);return m


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=('freeze','verify'))
    p.add_argument('--root',required=True);a=p.parse_args();m=freeze(a.root) if a.command=='freeze' else verify(a.root)
    print(json.dumps({k:v for k,v in m.items() if k not in ('sources','outputs','profiles')},indent=2))


if __name__=='__main__':main()
