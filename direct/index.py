"""Only read the protected corpus train file, sampling at most once per source group."""
import hashlib, json, re, random, orjson, os
from pathlib import Path
from collections import Counter
SOURCE=Path('../CGQP/data/corpus-v4/prepared/train.jsonl')
SHA='cec2d00e8d728ac3f0b3e90b74653f3825d91f341441019891a39644fff2be8f'
LANGS='en es hi ta ar ja ko kn te zh'.split()
ROOT=Path('direct')
if __name__=='__main__':
    groups=set()
    scan=hashlib.sha256()
    offsets={l:[] for l in LANGS}
    match=re.compile(br'"language": "(' + b'|'.join(l.encode() for l in LANGS) + b')"')
    pos=0
    with SOURCE.open('rb',buffering=2**22) as fin:
        for line in fin:
            scan.update(line)
            if match.search(line,0,2400):
                obj=orjson.loads(line)
                lang=obj['language']
                g=hashlib.sha256(obj['group_id'].encode()).digest()[:16]
                if g not in groups and lang in offsets:
                    groups.add(g)
                    offsets[lang].append(pos)
            pos+=len(line)
    assert scan.hexdigest()==SHA
    print({l:len(r) for l,r in offsets.items()})
    for l in LANGS:random.Random('v1_'+l).shuffle(offsets[l])
    f=ROOT/'offsets.json'
    f.with_suffix('.tmp').write_bytes(orjson.dumps(offsets))
    f.with_suffix('.tmp').replace(f)
