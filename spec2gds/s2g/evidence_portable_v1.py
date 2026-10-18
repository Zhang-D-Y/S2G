"""Non-destructive, versioned portable evidence digests; not a cache authorization."""
import hashlib
import json
from pathlib import Path
import re
from .common import digest,identity,require,verify_manifest

VERSION='s2g.portable-evidence.v1'
TEXT={'.v','.sv','.vvp','.log','.mem','.json','.tcl','.sdc','.ys','.txt','.csv','.tsv','.py'}
# Only compiler-generated address-style identifiers, never arbitrary hexadecimal data.
SYMBOL=re.compile(r'\b(?:[A-Za-z]+_0x|v0x)[0-9a-fA-F]+(?=_|[^A-Za-z0-9_]|$)')
QUOTED=re.compile(r'("(?:\\.|[^"\\])*")')


def normalize(data,suffix,root):
    if suffix not in TEXT or b'\0' in data:return data,'raw_binary_or_unregistered_format'
    try:text=data.decode('utf-8')
    except UnicodeDecodeError:return data,'raw_non_utf8'
    root=str(Path(root).resolve())
    # A run directory cannot also match a similarly named sibling directory.
    text=re.sub(re.escape(root)+r'(?=/|[\s"\x27,;)]|$)','<RUN>',text)
    if suffix=='.vvp':
        symbols={};counts={}
        def rename(m):
            token=m[0]
            if token not in symbols:
                prefix=token.split('0x',1)[0]
                index=counts.get(prefix,0);counts[prefix]=index+1
                symbols[token]=prefix+'id'+str(index)
            return symbols[token]
        parts=QUOTED.split(text)
        for i in range(0,len(parts),2):parts[i]=SYMBOL.sub(rename,parts[i])
        text=''.join(parts)
        method='run_path_and_vvp_symbol_alpha_renaming'
    else:method='run_path_only'
    return text.encode('utf-8'),method


def receipt(root,manifest):
    root=Path(root).resolve();verify_manifest(manifest);artifacts={}
    for filename,raw in manifest.items():
        path=Path(filename).resolve();require(path.is_relative_to(root),'evidence outside declared run root')
        data,method=normalize(path.read_bytes(),path.suffix,root)
        artifacts[path.relative_to(root).as_posix()]={'raw_sha256':raw,
            'portable_sha256':hashlib.sha256(data).hexdigest(),'normalization':method}
    payload={'schema':VERSION,'artifacts':{k:{'sha256':v['portable_sha256'],'normalization':v['normalization']}
                                         for k,v in sorted(artifacts.items())}}
    return {'schema':VERSION,'run_root':str(root),'artifacts':artifacts,
            'portable_payload_sha256':identity(payload),
            'limits':'Portable equality is evidence comparison only. Semantic, tool, source and SDC identities remain separate requirements.'}
