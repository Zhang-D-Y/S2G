#!/usr/bin/env python3
"""Clock calibration with an opt-in constant-ROM proof representation."""
import argparse
import json
from pathlib import Path
import threshold_clock_freeze_v1 as base
from s2g import constant_rom_verify_v1 as rom
from s2g.common import files_manifest,identity,read,write


def prepare(root):
    m=base.prepare(root);root=Path(root).resolve();write(root/'preparation-only.json',m)
    m['parent_preparation_sha256']=m.pop('calibration_sha256')
    m['verification_adapter']=rom.VERSION
    m['sources'].update(files_manifest([Path(__file__),Path(rom.__file__)]))
    m['inputs']=files_manifest(p for p in root.rglob('*') if p.is_file() and p.name!='calibration.json')
    m['calibration_sha256']=identity(m);write(root/'calibration.json',m);return m


def evaluate(root):
    # Explicit process-local opt-in; no legacy file or frozen workspace is modified.
    old_functional,old_proof=base.verify.functional,base.verify.proof
    base.verify.functional,base.verify.proof=rom.functional,rom.proof
    try:return base.evaluate(root)
    finally:base.verify.functional,base.verify.proof=old_functional,old_proof


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=('prepare','evaluate'))
    p.add_argument('--root',required=True);a=p.parse_args()
    r=prepare(a.root) if a.command=='prepare' else evaluate(a.root)
    print(json.dumps({k:v for k,v in r.items() if k not in ('sources','inputs','evidence','measurements')},indent=2))


if __name__=='__main__':main()
