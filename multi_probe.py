"""Exploratory supervised frozen decoder probes on retained seed-17 models."""
import re,csv
from pathlib import Path
exec(Path('multilingual.py').read_text().split('def bridge(')[0])
bank={}
with tarfile.open(Path.home()/'.cache/cgqp-benchmarks/amazon-massive-dataset-1.1.tar.gz') as f:
    for l in langs:
        for r in map(json.loads,f.extractfile('1.1/data/'+l+'.jsonl')):
            bank[l,r['id']]=(r['annot_utt'],r['intent'])
def compact(x):return ''.join(x.split())
def label(row):
    a,_,_,x,l,key=row
    ann,intent=bank[l,key]
    text=''
    spans=[]
    prev=0
    for m in re.finditer(r'\[\s*([^:\]]+?)\s*:\s*([^\]]*?)\s*\]',ann):
        text+=compact(ann[prev:m.start()])
        spans.append((len(text),len(text)+len(compact(m[2]))))
        text+=compact(m[2])
        prev=m.end()
    text+=compact(ann[prev:])
    if text!=compact(x):return None
    e=[len(compact(x[:v])) for v in encode(st,x)[1]]
    if len(set(e))!=len(e):return None
    labels=[0]*(len(a)-1)
    for start,end in spans:
        if start not in e or end not in e or end<=start:return None
        i,j=e.index(start),e.index(end)
        labels[i:j]=[1]+[2]*(j-i-1)
    return labels+[-1]*(16-len(labels)),intent
fit=sum(warm,[])+sum(map(list,batches(train,17,N)),[])
data=fit+test
labels=[label(row) for row in data]
tasks=sorted(set(bank[r[4],r[5]][1] for r in fit))
intents=tensor([tasks.index(bank[r[4],r[5]][1]) if bank[r[4],r[5]][1] in tasks else -1 for r in data])
bio=tensor([v[0] if v else [-1]*16 for v in labels])
split=len(fit)
print('fit, test, intents, alignable',split,len(test),len(tasks),int((bio[:split,0]>=0).sum()),int((bio[split:,0]>=0).sum()))
@t.no_grad()
def features():
    s.eval()
    vectors=[]
    with amp():
        for k in range(0,len(data),128):
            a=tensor([r[0]+[1]*(17-len(r[0])) for r in data[k:k+128]])
            h=s.roberta(a,attention_mask=a.ne(1)).last_hidden_state[:,1:]
            vectors.append(h.bfloat16())
    return t.cat(vectors)
def predict(train_x,train_y,test_x,classes):
    t.manual_seed(121)
    x=train_x.float()
    mu=x.mean(0)
    scale=x.std(0).clamp_min(1e-5)
    x=(x-mu)/scale
    head=t.nn.Linear(384,classes,device=dev)
    opt=optimizer(head.parameters(),.003)
    for epoch in range(8):
        for idx in t.randperm(len(x),device=dev).split(512):
            opt.zero_grad(set_to_none=True)
            loss=F.cross_entropy(head(x[idx]),train_y[idx])
            loss.backward()
            opt.step()
    with t.no_grad():return head((test_x.float()-mu)/scale).argmax(-1)
def spans(y):
    # An isolated I starts a new span. Encode each predicted span by start and end.
    prev=F.pad(y[:,:-1],(1,0))
    starts=((y==1)|((y==2)&(prev<=0)))
    ends=(y>0)&(F.pad(y[:,1:],(0,1))!=2)
    idx=t.arange(16,device=dev)
    last=t.cummax(starts*idx,1).values
    return ends.unsqueeze(2)&(last.unsqueeze(2)==idx)
def probe(arm):
    load(out/('baseline.pt' if arm=='baseline' else '17-'+arm+'.pt'))
    h=features()
    valid=bio[:split]>=0
    pred=predict(h[:split][valid],bio[:split][valid],h[split:],3)
    truth=bio[split:]
    guess=spans(pred.masked_fill(truth<0,-1))
    gold=spans(truth)
    lens=tensor([len(r[0])-2 for r in data])
    last=h[t.arange(len(data),device=dev),lens]
    intent=predict(last[:split],intents[:split],last[split:],len(tasks))
    vals=t.stack([(gold&guess).sum((1,2)),guess.sum((1,2)),gold.sum((1,2)),truth[:,0]>=0,intent==intents[split:]],1)
    return vals.view(6,256,5).sum(1).tolist()
with (out/'probes.csv').open('w') as f:
    writer=csv.writer(f)
    writer.writerow(['arm','locale','tp','pred','gold','eligible_utterances','intent_correct','untyped_span_f1','intent_accuracy'])
    for arm in ['baseline']+arms:
        result=probe(arm)
        for l,(tp,p,g,n,c) in zip(langs,result):
            writer.writerow([arm,l,tp,p,g,n,c,2*tp/(p+g),c/256])
        print(arm,round(sum(200*tp/(p+g) for tp,p,g,n,c in result)/6,3),round(sum(v[-1] for v in result)*100/1536,3))
        f.flush()
