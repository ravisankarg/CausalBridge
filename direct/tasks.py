"""Fixed supervised probes. Prepare text-only metadata once. No gradients to backbone."""
import tarfile,re
from corpus import *
PROBES=ROOT/'probe_inputs.json'
LOCALES='en-US es-ES hi-IN ta-IN ar-SA ja-JP ko-KR kn-IN te-IN zh-CN'.split()
LENGTH=32
def compact(x):return ''.join(x.split())
def label(r,st):
    x=' '.join(r['utt'].split())
    a=st.encode(x,add_special_tokens=False)
    if not 1<=len(a.ids)<=LENGTH or min(a.ids)<4 or st.decode(a.ids,skip_special_tokens=False)!=x:return
    raw=r['annot_utt']
    text=''
    prev=0
    spans=[]
    for m in re.finditer(r'\[\s*([^:\]]+?)\s*:\s*([^\]]*?)\s*\]',raw):
        text+=compact(raw[prev:m.start()])
        u=compact(m[2])
        spans.append((len(text),len(text)+len(u),m[1].strip()))
        text+=u
        prev=m.end()
    text+=compact(raw[prev:])
    ends=[len(compact(st.decode(a.ids[:i],skip_special_tokens=False))) for i in range(len(a.ids)+1)]
    labels=['O']*len(a.ids)
    if text!=compact(x):labels=None
    else:
        for start,end,name in spans:
            if start not in ends or end not in ends or end<=start:
                labels=None
                break
            i,j=ends.index(start),ends.index(end)
            labels[i:j]=['B'+name]+['I'+name]*(j-i-1)
    return [r['id'],a.ids,labels,r['intent']]
def prepare_probes():
    st,_=tok()
    path=Path.home()/'.cache/cgqp-benchmarks/amazon-massive-dataset-1.1.tar.gz'
    assert hashlib.sha256(path.read_bytes()).hexdigest()=='4cba5faa11c71437928e17cb1b9b3d8b8e727e7ea363a3a9a8045e19c0491577'
    fingerprint=lambda s:hashlib.sha256(s.encode()).hexdigest()
    excluded=set((ROOT/'previous.sha256').read_text().splitlines())
    seen=set()
    groups={}
    datasets={'train':{},'dev':{},'test':{}}
    with tarfile.open(path) as f:
        for locale in LOCALES:
            rows=[orjson.loads(r) for r in f.extractfile('1.1/data/'+locale+'.jsonl')]
            random.Random('probe-v1'+locale).shuffle(rows)
            for part,n in [('train',1024),('dev',64),('test',256)]:
                samples=[]
                for r in rows:
                    if r['partition']!=part or fingerprint('id:'+r['id']) in excluded:continue
                    item=label(r,st)
                    if item is None:continue
                    key=tuple(item[1])
                    if key in seen or fingerprint('seq:'+str(key)) in excluded:continue
                    assert groups.setdefault(r['id'],part)==part
                    seen.add(key)
                    samples.append(item)
                    if len(samples)==n:break
                assert len(samples)==n
                datasets[part][locale]=samples
                print(part,locale,len(samples),sum(x[2] is not None for x in samples))
    payload=orjson.dumps(datasets)
    if PROBES.exists():
        assert PROBES.read_bytes()==payload, 'probe split drift'
    else:PROBES.write_bytes(payload)
if __name__=='__main__':prepare_probes()
