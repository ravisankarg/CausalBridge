"""GPU frozen-feature probes at the predeclared test gates."""
from model import *
from tasks import LOCALES,PROBES,LENGTH

def linear(x,y,test,n):
    t.manual_seed(121)
    mu=x.float().mean(0)
    scale=x.float().std(0).clamp_min(1e-5)
    head=t.nn.Linear(384,n,device=D)
    optim=t.optim.AdamW(head.parameters(),lr=.003,fused=True)
    for _ in range(8):
        for i in t.randperm(len(x),device=D).split(512):
            optim.zero_grad(set_to_none=True)
            loss=F.cross_entropy(head((x[i].float()-mu)/scale),y[i])
            loss.backward()
            optim.step()
    with t.no_grad():
        return t.cat([head((z.float()-mu)/scale).argmax(-1) for z in test.split(256)])
@t.no_grad()
def features(s,rows):
    s.eval()
    values=[]
    pooled=[]
    lengths=[]
    with amp():
        for j in range(0,len(rows),64):
            batch=rows[j:j+64]
            a=ids([[0]+r[1]+[1]*(LENGTH-len(r[1])) for r in batch])
            mask=a[:,1:].ne(1)
            h=s.roberta(a,attention_mask=a.ne(1)).last_hidden_state[:,1:]
            values.append(h.bfloat16())
            pooled.append((h.float()*mask[...,None]).sum(1)/mask.sum(1,keepdim=True))
            lengths.append(mask.sum(1))
    return t.cat(values),t.cat(pooled),t.cat(lengths)
def spans(y):
    # At each end position store (slot type, start position), with -1 for non-ends.
    kind=(y+1)//2
    active=y>0
    starts=active&((y%2==1)|(F.pad(kind[:,:-1],(1,0))!=kind))
    ends=active&(F.pad(starts[:,1:],(0,1))|~F.pad(active[:,1:],(0,1)))
    begin=(starts*t.arange(y.size(1),device=D)).cummax(1).values
    return (kind*LENGTH+begin).masked_fill(~ends,-1)
def measure(s,part):
    raw=PROBES.read_bytes()
    data=orjson.loads(raw)
    fit=sum(data['train'].values(),[])
    rows=fit+sum(data[part].values(),[])
    k=len(fit)
    n=(len(rows)-k)//len(LOCALES)
    names=sorted({r[-1] for r in fit})
    slots=sorted({v[1:] for r in fit for v in (r[2] or []) if v!='O'})
    labels=['O']+[c+slot for slot in slots for c in 'BI']
    def gold(r):
        if r[2] is None:return [-1]*LENGTH
        return [labels.index(v) if v in labels else len(labels)+(v[0]=='I') for v in r[2]]+[-1]*(LENGTH-len(r[2]))
    bio=ids([gold(r) for r in rows])
    intents=ids([names.index(r[-1]) if r[-1] in names else -1 for r in rows])
    h,m,lens=features(s,rows)
    intent=linear(m[:k],intents[:k],m[k:],len(names))
    valid=bio[:k]>=0
    pred=linear(h[:k][valid],bio[:k][valid],h[k:],len(labels))
    actual=bio[k:]
    gold_ends=spans(actual)
    guess=spans(pred.masked_fill(actual<0,-1))
    vals=t.stack([(gold_ends.ge(0)&(gold_ends==guess)).sum(1),guess.ge(0).sum(1),gold_ends.ge(0).sum(1),actual[:,0]>=0,intent==intents[k:]],1)
    results={}
    for lang,(tp,p,g,count,hits) in zip(LOCALES,vals.view(-1,n,5).sum(1).tolist()):
        results[lang]=dict(tp=tp,pred=p,gold=g,eligible=count,slot_f1=200*tp/(p+g),intent_acc=100*hits/n,examples=n)
    return dict(langs=results,part=part,macro={k:sum(r[k] for r in results.values())/len(results) for k in ('intent_acc','slot_f1')},sha256=hashlib.sha256(raw).hexdigest())
