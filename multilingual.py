import torch as t, torch.nn.functional as F, json, random, hashlib, time, sys
from pathlib import Path
import pyarrow.parquet as pq
from transformers import AutoTokenizer, AutoModelForCausalLM, XLMRobertaConfig, XLMRobertaForCausalLM
from safetensors.torch import load_file
from collections import Counter,defaultdict
assert t.cuda.is_available() and t.cuda.is_bf16_supported()
dev='cuda:0'
tensor=lambda x:t.tensor(x,device=dev)
t.manual_seed(41)
print(t.cuda.get_device_name(),t.ones(1,device=dev))
hub=Path.home()/'.cache/huggingface/hub'
src=next(hub.glob('models--nreimers--mMiniLMv2*/snapshots/d828*'))
base=next(hub.glob('models--google--gemma-3-270m/snapshots/9b0c*'))
st,tt=[AutoTokenizer.from_pretrained(p) for p in (src,base)]
cfg=XLMRobertaConfig.from_pretrained(src,is_decoder=True,use_cache=False)
s=XLMRobertaForCausalLM(cfg).to(dev)
weights=load_file(str(next(src.parent.glob('7bb*/model.safetensors'))),device=dev)
missing,extra=s.load_state_dict(weights,strict=False)
assert set(missing)<= {'lm_head.decoder.bias','lm_head.decoder.weight'} and not extra,(missing,extra)
del weights
s.tie_weights()
assert s.get_input_embeddings().weight is s.get_output_embeddings().weight
s.get_input_embeddings().requires_grad_(False)
teacher=AutoModelForCausalLM.from_pretrained(base,dtype=t.bfloat16).to(dev).eval().requires_grad_(False)
print(src,base,sum(p.numel() for p in s.parameters()),sum(p.numel() for p in teacher.parameters()))
def encode(tok,x):
    z=tok(x,add_special_tokens=False,return_offsets_mapping=True)
    return [tok.bos_token_id]+z.input_ids,[0]+[b for a,b in z.offset_mapping]
import tarfile,unicodedata,os
out=Path('multi')
langs=['en-US','es-ES','hi-IN','ta-IN','ar-SA','ja-JP']
B=6
def norm(x):return ' '.join(unicodedata.normalize('NFKC',x).split()).casefold()
def prepare():
    archive=Path.home()/'.cache/cgqp-benchmarks/amazon-massive-dataset-1.1.tar.gz'
    data={}
    with tarfile.open(archive) as f:
        for lang in langs:
            data[lang]=[(r['id'],r['partition'],r['utt']) for r in map(json.loads,f.extractfile('1.1/data/'+lang+'.jsonl'))]
    seen=set()
    groups={}
    records=[]
    for part,size in [('train',1536),('dev',64),('test',256)]:
        for lang in langs:
            pool=[r for r in data[lang] if r[1]==part]
            random.Random(597+langs.index(lang)).shuffle(pool)
            keep=[]
            for key,_,x in pool:
                x=' '.join(x.split())
                if norm(x) in seen:continue
                a,e=encode(st,x)
                b,f=encode(tt,x)
                if not 5<=len(a)<=17 or len(b)>32 or st.unk_token_id in a:continue
                if any(tok.decode(ids[1:],clean_up_tokenization_spaces=False)!=x for tok,ids in [(st,a),(tt,b)]):continue
                d={v:i for i,v in enumerate(f)}
                p=[]
                last=0
                for i in range(1,len(a)-1):
                    v=e[i]
                    if e[i+1]<=v:continue
                    if v in d:last=d[v]
                    assert f[last]<=v
                    p.append((i,last,int(f[last]==v)))
                if sum(m for i,j,m in p)<2:continue
                assert groups.setdefault(key,part)==part
                seen.add(norm(x))
                keep.append([a,b,p,x,lang,key])
                if len(keep)==size:break
            print(lang,part,len(keep))
            assert len(keep)==size
            records.append(keep)
    return records
cache=out/'data.json'
if not cache.exists():cache.write_text(json.dumps(prepare(),ensure_ascii=False))
rows=json.loads(cache.read_text())
print('sha',hashlib.sha256(cache.read_bytes()).hexdigest())
warm=[l[:1024] for l in rows[:6]]
train=[l[1024:] for l in rows[:6]]
devset=sum(rows[6:12],[])
test=sum(rows[12:],[])
amp=lambda:t.autocast('cuda',dtype=t.bfloat16)
def state():
    return {k:v.detach() for k,v in s.named_parameters() if v.requires_grad}
def load(path):
    obj=t.load(path,weights_only=True,map_location=dev)
    assert set(obj)==set(state())
    s.load_state_dict(obj,strict=False)
def save(obj,path):
    tmp=path.with_suffix('.tmp')
    t.save(obj,tmp)
    tmp.replace(path)
def pad(rows,k,token):
    n=max(len(x[k]) for x in rows)
    return tensor([x[k]+[token]*(n-len(x[k])) for x in rows])
def forward(batch):
    a=pad(batch,0,1)
    mask=a[:,1:]!=1
    h=s.roberta(a,attention_mask=a.ne(1),output_hidden_states=True).hidden_states
    z=s.lm_head(h[-1][:,:-1][mask])
    return h,z,a[:,1:][mask],mask
@t.no_grad()
def evaluate(dataset):
    s.eval()
    results=[]
    with amp():
        for j in range(0,len(dataset),6):
            group=dataset[j:j+6]
            _,z,y,mask=forward(group)
            loss=F.cross_entropy(z,y,reduction='none')
            hit=z.argmax(-1)==y
            r,i=mask.nonzero(as_tuple=True)
            v=t.stack([hit,loss,t.ones_like(loss),hit*(i>0),loss*(i>0),i>0],1).double()
            results.append(t.zeros(len(group),6,device=dev,dtype=t.float64).index_add_(0,r,v))
    s.train()
    return t.cat(results)
def brief(dataset):
    v=evaluate(dataset).sum(0)
    return [float(v[i]/v[2 if i<2 else 5]) for i in [0,1,3,4]]
def step(loss,opt,params):
    opt.zero_grad(set_to_none=True)
    loss.backward()
    t.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
    opt.step()
def optimizer(params,lr):return t.optim.AdamW(params,lr=lr,fused=True)
def batches(data,seed,n):
    rng=random.Random(seed)
    return list(zip(*(rng.sample(l,n) for l in data)))
def resume(path,opt,modules):
    if not path.exists():return 0
    ck=t.load(path,map_location=dev,weights_only=True)
    s.load_state_dict(ck['s'],strict=False)
    for m,d in zip(modules,ck['modules']):m.load_state_dict(d)
    opt.load_state_dict(ck['opt'])
    return ck['k']
def checkpoint(path,opt,modules,k):
    save(dict(s=state(),opt=opt.state_dict(),modules=[m.state_dict() for m in modules],k=k),path)
def warmup():
    load('conversion.pt')
    print('initial',brief(devset))
    params=list(p for p in s.parameters() if p.requires_grad)
    opt=optimizer(params,2e-4)
    path=out/'warm_resume.pt'
    start=resume(path,opt,[])
    for k,batch in enumerate(batches(warm,41,1024)):
        if k<start:continue
        t.cuda.manual_seed(41000+k)
        with amp():
            _,z,y,_=forward(batch)
            loss=F.cross_entropy(z,y)
        step(loss,opt,params)
        if (k+1)%128==0:
            print('warm',k+1,brief(devset),time.ctime())
            checkpoint(path,opt,[],k+1)
    save(state(),out/'baseline.pt')
    path.unlink(missing_ok=True)
if not (out/'baseline.pt').exists():warmup()
if 'warm' in sys.argv:sys.exit()
arms=['ce','reverse','carry_dual_mid','lexical','project','candidate','shared','dual','dual_mid','carry_dual','hybrid_mid','overlap','hidden']
seeds=[17,29,43]
N=256
def bridge(a,b):
    return t.nn.Sequential(t.nn.LayerNorm(a),t.nn.Linear(a,b),t.nn.LayerNorm(b)).to(dev)
def kl(q,z):
    return F.kl_div(z.float().log_softmax(-1),q.detach().float().softmax(-1),reduction='batchmean')
def positions(batch,k,carry):
    loc=[]
    for r,(_,_,p,*_) in enumerate(batch):
        eligible=[(i,j) for i,j,m in p if carry or m]
        loc.extend((r,i,j) for i,j in random.Random(181*k+r).sample(eligible,2))
    return tensor(loc).T
def teach(batch):
    b=pad(batch,1,tt.pad_token_id)
    return teacher.model(b,attention_mask=b.ne(tt.pad_token_id),output_hidden_states=True,use_cache=False).hidden_states
load(out/'baseline.pt')
t.manual_seed(91)
down=bridge(640,384)
def readout(g):
    return F.linear(down(g),s.get_output_embeddings().weight,s.lm_head.bias.detach())
def calibrate():
    opt=optimizer(down.parameters(),.002)
    for k,batch in enumerate(batches(warm,91,512)):
        with amp():
            r,i,j=positions(batch,k,False)
            z=readout(teach(batch)[-1][r,j])
            loss=F.cross_entropy(z,pad(batch,0,1)[r,i+1])
        step(loss,opt,list(down.parameters()))
        if (k+1)%128==0:print('readout',k+1,float(loss.detach()))
    save(down.state_dict(),out/'readout.pt')
if not (out/'readout.pt').exists():calibrate()
down.load_state_dict(t.load(out/'readout.pt',weights_only=True))
down.requires_grad_(False)
warm_rows=sum(warm,[])
counts=defaultdict(Counter)
for a,b,p,x,*_ in warm_rows:
    for i,j,m in p:
        if m:counts[b[j+1]][a[i+1]]+=1
vocab=st.get_vocab()
mapping=[-1]*teacher.config.vocab_size
special=set(tt.all_special_ids)
for token,k in tt.get_vocab().items():
    if k not in special:
        mapping[k]=vocab.get(token,counts[k].most_common(1)[0][0] if k in counts else -1)
mapping=tensor(mapping)
def lexical(q,z):
    prob,ids=q.float().softmax(-1).topk(32)
    idx=mapping[ids]
    prob=prob*(idx>=0)
    mass=prob.sum(-1)
    log=z.float().log_softmax(-1).gather(1,idx.clamp_min(0))
    return -(log*prob).sum()/mass.sum().clamp_min(1e-6),mass.mean()
def build_map():
    vocab=tt.get_vocab()
    ids=[]
    for token in st.convert_ids_to_tokens(list(range(len(st)))):
        row=[vocab[token]] if token in vocab else tt.encode(token.replace('▁',' '),add_special_tokens=False)[:4]
        ids.append((row+[-1]*4)[:4])
    idx=tensor(ids)
    w=(idx>=0)*tensor([1.,.1,.01,.001])
    assert (w.sum(1)>0).all()
    return idx.clamp_min(0),w/w.sum(1,keepdim=True)
def projection(q,z):
    # Fixed X-Token-style W with exact boundary supervision.
    probs=z.float().softmax(-1)
    out=t.zeros_like(q,dtype=t.float32)
    for col,weight in zip(idx.T,w.T):
        out.scatter_add_(1,col.expand_as(probs),weight*probs)
    values,top=q.float().topk(8192)
    pred=out.gather(1,top)
    keep=pred>0
    covered=(keep*values.softmax(-1)).sum(-1)
    logp=pred.clamp_min(1e-30).log().log_softmax(-1)
    return F.kl_div(logp,values.masked_fill(~keep,-t.inf).softmax(-1),reduction='batchmean'),covered.mean()
# Same-language alternatives from training text, scored with the native LM.
def units(x):
    a,e=encode(st,x)
    b,f=encode(tt,x)
    ends=sorted(set(e)&set(f))
    return [(x[:i],x[i:j]) for i,j in zip(ends[1:],ends[2:]) if x[i:j].strip()]
pools={lang:list(dict.fromkeys(c for row in warm[l][:256] for _,c in units(row[3]))) for l,lang in enumerate(langs)}
def candidate_rows(row):
    x,lang=row[3:5]
    rng=random.Random(x)
    pairs=units(x)
    rng.shuffle(pairs)
    for prefix,answer in pairs:
        starts=[encode(tok,prefix)[0] for tok in (st,tt)]
        group=[]
        for c in [answer]+rng.sample(pools[lang],min(60,len(pools[lang]))):
            if c!=answer and c.startswith(' ')!=answer.startswith(' '):continue
            if group and c==answer:continue
            ids=[encode(tok,prefix+c)[0] for tok in (st,tt)]
            if all(seq[:len(u)]==u and 0<len(seq)-len(u)<=6 and tok.unk_token_id not in seq and tok.decode(seq[1:],clean_up_tokenization_spaces=False)==prefix+c for seq,u,tok in zip(ids,starts,(st,tt))):
                group.append((ids[0],ids[1],len(starts[0]),len(starts[1])))
            elif c==answer:break
            if len(group)==4:return group
    return []
def candidate(batch):
    group=sum([candidate_rows(row) for row in batch],[])
    if not group:return 0.,tensor(0.)
    def logp(model,k,tok):
        a=pad(group,k,tok.pad_token_id)
        r,i,y=tensor([(r,i-1,v[k][i]) for r,v in enumerate(group) for i in range(v[2+k],len(v[k]))]).T
        if k==0:h=s.roberta(a,attention_mask=a.ne(tok.pad_token_id)).last_hidden_state
        else:h=teacher.model(a,attention_mask=a.ne(tok.pad_token_id),use_cache=False).last_hidden_state
        z=model.lm_head(h[r,i])
        l=-F.cross_entropy(z,y,reduction='none')
        return l.new_zeros(len(group)).scatter_reduce_(0,r,l,'mean',include_self=False).view(-1,4)
    s.eval()
    loss=kl(logp(teacher,1,tt),logp(s,0,st))
    s.train()
    return loss,tensor(len(group)/(4*len(batch)))
def shared_ids():
    teacher_vocab=tt.get_vocab()
    common=sorted(set(vocab)&set(teacher_vocab))
    lexical_items=sorted(set(common)-set(st.all_special_tokens)-set(tt.all_special_tokens))
    print('shared',len(common),len(lexical_items))
    return tensor([vocab[x] for x in lexical_items]),tensor([teacher_vocab[x] for x in lexical_items])
shared_s,shared_t=shared_ids()
def objective(arm,batch,k,up,mid):
    h,z,y,mask=forward(batch)
    loss=F.cross_entropy(z,y)
    if arm=='ce':return loss,None
    if arm=='candidate':
        aux,mass=candidate(batch)
        return loss+.2*aux,mass
    r,i,j=positions(batch,k,arm.startswith('carry'))
    g=teach(batch)
    zi=z[(mask.long().flatten().cumsum(0).view_as(mask)[r,i]-1)]
    if arm=='hidden':
        return loss+.2*(1-F.cosine_similarity(mid(h[6][r,i]).float(),g[9][r,j].float()).mean()),None
    if arm!='reverse':q=teacher.lm_head(g[-1][r,j])
    if arm=='overlap':
        common_q=q.index_select(1,shared_t)
        coverage=(common_q.float().logsumexp(1)-q.float().logsumexp(1)).exp().view(6,2).mean(1)
        return loss+.2*kl(common_q,zi.index_select(1,shared_s)),coverage
    if arm in ['project','lexical']:
        aux,mass=(projection if arm=='project' else lexical)(q,zi)
        return loss+.2*aux,mass
    if arm!='reverse':loss=loss+.2*kl(q,teacher.lm_head(up(h[-1][r,i])))
    if arm!='shared':loss=loss+.2*kl(readout(g[-1][r,j]),zi)
    if 'mid' in arm:
        if arm=='hybrid_mid':r,i,j=positions(batch,k,True)
        loss=loss+.2*(1-F.cosine_similarity(mid(h[6][r,i]).float(),g[9][r,j].float()).mean())
    return loss,None
def run(seed,arm):
    global idx,w
    tag=f'{seed}-{arm}'
    name=out/(tag+'.json')
    if name.exists():return
    if arm=='project' and 'idx' not in globals():idx,w=build_map()
    load(out/'baseline.pt')
    t.manual_seed(seed)
    up,mid=bridge(384,640),bridge(384,640)
    params=[v for v in s.parameters() if v.requires_grad]+list(up.parameters())+list(mid.parameters())
    opt=optimizer(params,5e-5)
    path=out/(tag+'.resume')
    start=resume(path,opt,[up,mid])
    s.train()
    masses=[]
    t.cuda.reset_peak_memory_stats()
    now=time.monotonic()
    for k,batch in enumerate(batches(train,seed,N)):
        if k<start:continue
        t.cuda.manual_seed(seed*1000+k)
        with amp():loss,mass=objective(arm,batch,k,up,mid)
        if mass is not None:masses.append(mass.detach())
        step(loss,opt,params)
        if k+1==128:
            checkpoint(path,opt,[up,mid],k+1)
            print(tag,k+1,float(loss.detach()),time.ctime())
    t.cuda.synchronize()
    stats=dict(start=start,seconds=time.monotonic()-now,peak_mb=t.cuda.max_memory_allocated()/1e6,
               coverage=t.stack(masses).mean().item() if masses else None,dev=brief(devset))
    if arm=='overlap':stats['mass_by_locale']=t.stack(masses).mean(0).tolist()
    print(tag,stats,time.ctime())
    if seed==17:save(state(),name.with_suffix('.pt'))
    stats['test']=evaluate(test).tolist()
    tmp=name.with_suffix('.part')
    tmp.write_text(json.dumps(stats))
    tmp.replace(name)
    path.unlink(missing_ok=True)
if not (out/'baseline.json').exists():
    (out/'baseline.json').write_text(json.dumps(dict(dev=brief(devset),test=evaluate(test).tolist())))
for seed in seeds:
    for arm in arms:run(seed,arm)
print('complete')
