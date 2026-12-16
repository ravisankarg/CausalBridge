"""Produce lightweight immutable indexes into the original train-only data."""
from index import *
import unicodedata, gzip, time, struct, itertools, sys
from tokenizers import Tokenizer
HUB=Path.home()/'.cache/huggingface/hub'
ST=next(HUB.glob('models--nreimers--mMiniLMv2*/snapshots/d828*'))
SW=next(ST.parent.glob('7bb*/model.safetensors'))
TE=next(HUB.glob('models--google--gemma-3-270m/snapshots/9b0c*'))
WINDOW=128
# Total student tokens, rounded up to full, language-balanced cycles.
GOALS=[100000,500000,1000000,2500000,5000000,10000000,25000000,50000000]
SIZES=[(t+1279)//1280 for t in GOALS]
def tok():
    s,t=(Tokenizer.from_file(str(d/'tokenizer.json')) for d in (ST,TE))
    s.no_truncation();s.no_padding();t.no_truncation();t.no_padding()
    return s,t

def endpoints(x,encoding,tokenizer,student):
    # Count bytes actually emitted by the decoder. XLM-R strips the first
    # metaspace. A standalone metaspace must never borrow the next character.
    original=x.encode()
    emitted=bytearray()
    lengths=[0]
    for i,piece in enumerate(encoding.tokens):
        if not student and re.fullmatch(r'<0x[0-9a-fA-F]{2}>',piece):
            value=bytes([int(piece[3:5],16)])
        else:
            text=piece.replace('▁',' ')
            if student and i==0:text=text.lstrip(' ')
            value=text.encode()
        emitted.extend(value)
        off=len(emitted)
        complete=off==len(original) or (off<len(original) and original[off]&192!=128)
        lengths.append(off if complete else None)
    if emitted!=original:
        # Handle special decoder rules without trusting tokenizer offsets.
        lengths=[0]
        seq=encoding.ids
        for i in range(1,len(seq)+1):
            prefix=tokenizer.decode(seq[:i],skip_special_tokens=False)
            lengths.append(len(prefix.encode()) if x.startswith(prefix) else None)
    assert lengths[-1]==len(original)
    return lengths

def aligned(x,a,b,s,t):
    se=endpoints(x,a,s,True)
    te=endpoints(x,b,t,False)
    ends={v:i for i,v in enumerate(te) if v is not None}
    raw=x.encode()
    pairs=[]
    last=0
    for i,v in enumerate(se[:-1]):
        if v is None or not v or raw[v-1]==32:continue
        if v in ends:last=ends[v]
        assert te[last]<=v
        pairs.append((i,last,int(te[last]==v)))
    return pairs

def make(line,s,t):
    obj=orjson.loads(line)
    text=' '.join(unicodedata.normalize('NFKC',obj['text'][:1500]).split())[:1100]
    a=s.encode(text,add_special_tokens=False)
    if len(a.ids)<WINDOW:return
    end=a.offsets[WINDOW-1][1]
    x=text[:end]
    if not x or x[-1].isspace():return
    a=s.encode(x,add_special_tokens=False)
    A=a.ids
    if len(A)!=WINDOW or min(A)<4 or max(A)>=250001 or s.decode(A,skip_special_tokens=False)!=x:return
    b=t.encode(x,add_special_tokens=False)
    B=b.ids
    if not 16<=len(B)<=384 or min(B)<4 or t.decode(B,skip_special_tokens=False)!=x:return
    se=[0]+[z for _,z in a.offsets]
    te=[0]+[z for _,z in b.offsets]
    if se[-1]!=len(x) or te[-1]!=len(x):return
    ends={v:i for i,v in enumerate(te)}
    pairs=[]
    last=0
    for i,v in enumerate(se[:-1]):
        if not i or se[i+1]<=v or not v or x[v-1].isspace():continue
        if v in ends:last=ends[v]
        assert te[last]<=v
        pairs.append((i,last,int(te[last]==v)))
    if sum(p[2] for p in pairs)<32:return
    # Preserve the frozen document inclusion filter above. Offsets are
    # never used for supervision. Rebuild every pair from decoded text.
    pairs=aligned(x,a,b,s,t)
    assert any(m for _,_,m in pairs)
    return [0]+A,[2]+B,pairs,x,obj['language'],obj['source']

def read(f,record,s,t):
    offset,digest=record
    f.seek(offset)
    row=make(f.readline(),s,t)
    if not row or key(row)!=digest:raise ValueError(('corpus drift',offset))
    return row

def key(row):return hashlib.sha256(row[3].encode()).hexdigest()[:32]

def prepare():
    s,t=tok()
    offsets=orjson.loads((ROOT/'offsets.json').read_bytes())
    sets={l:iter(offsets[l]) for l in LANGS}
    seen=set()
    samples=Counter()
    sources=Counter()
    start=time.monotonic()
    with SOURCE.open('rb') as f:
        # Entirely separate held-out documents. No loss computed here.
        for name,n in [('dev',48),('test',1024)]+[(str(n),n-p) for n,p in zip(SIZES,[0]+SIZES)]:
            path=ROOT/(name+'.json')
            data={l:[] for l in LANGS}
            for lang in LANGS:
                for pos in sets[lang]:
                    samples[lang]+=1
                    f.seek(pos)
                    row=make(f.readline(),s,t)
                    if row is None:continue
                    assert lang==row[4]
                    h=key(row)
                    if h in seen:continue
                    seen.add(h)
                    sources[lang,row[5]]+=1
                    data[lang].append([pos,h])
                    if len(data[lang])==n:break
                if len(data[lang])!=n:raise ValueError(('shortfall',name,lang,len(data[lang]),n))
            payload=orjson.dumps(data)
            if path.exists():assert path.read_bytes()==payload
            else:
                tmp=path.with_suffix('.part')
                tmp.write_bytes(payload)
                tmp.replace(path)
            print(name,hashlib.sha256(payload).hexdigest(),len(seen),dict(samples),round(time.monotonic()-start,1),flush=True)
    print('sources',sources)
if __name__=='__main__':prepare()
