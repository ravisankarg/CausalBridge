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
def sample(x):
    a,e=encode(st,x)
    b,f=encode(tt,x)
    if min(len(a),len(b))<15 or st.unk_token_id in a or max(len(a),len(b))>55:return
    if any(tok.decode(ids[1:],clean_up_tokenization_spaces=False)!=x for tok,ids in [(st,a),(tt,b)]):return
    d={v:i for i,v in enumerate(f)}
    pairs=[]; last=0
    for i,v in enumerate(e[:-1]):
        if e[i+1]==v:continue
        if v in d:last=d[v]
        if i:pairs.append((i,last,v==f[last]))
        assert f[last]<=v
    if sum(m for i,j,m in pairs)<4:return
    return a,b,pairs,x
rows=[]; seen=set()
for batch in pq.ParquetFile(sorted(Path('../diffusion/data/raw/data').glob('train*.parquet'))[0]).iter_batches(256):
    for item in batch.to_pylist():
        x=' '.join(item['conversations'][0]['value'].split()[:22])
        if x.casefold() in seen or not x.isascii():continue
        seen.add(x.casefold())
        z=sample(x)
        if z:rows.append(z)
        if len(rows)==640:break
    if len(rows)==640:break
assert len(rows)==640
random.Random(41).shuffle(rows)
val,warm,train=rows[:64],rows[64:320],rows[320:]
print('data',hashlib.sha256(json.dumps(rows).encode()).hexdigest(),sum(m for a,b,p,x in train for i,j,m in p),sum(len(p) for a,b,p,x in train))
def student(a):
    h=s.roberta(tensor([a]),output_hidden_states=True).hidden_states
    return h,s.lm_head(h[-1][0,:-1])
def teach(b):
    return teacher.model(tensor([b]),use_cache=False,output_hidden_states=True).hidden_states
amp=lambda:t.autocast('cuda',dtype=t.bfloat16)
s.eval()
with t.no_grad(),amp():
    a=val[0][0]
    assert t.allclose(student(a)[0][-1][:,:5],student(a[:5]+[22]*len(a[5:]))[0][-1][:,:5])
@t.no_grad()
def evaluate():
    s.eval()
    out=[]
    with amp():
        for a,b,p,x in val:
            logits=student(a)[1].float()
            y=tensor(a[1:])
            out.append(t.stack([F.cross_entropy(logits,y,reduction='sum'),(logits.argmax(-1)==y).sum(),y.numel()*logits.new_ones(())]))
    v=t.stack(out)
    s.train()
    return v.tolist()
def score():
    raw=evaluate()
    n=sum(r[2] for r in raw)
    return dict(nll=sum(r[0] for r in raw)/n,accuracy=sum(r[1] for r in raw)/n,raw=raw)
def state():
    return {k:v.detach().clone() for k,v in s.named_parameters() if v.requires_grad}
def optimize(params,lr):
    return t.optim.AdamW(params,lr=lr,fused=True)
def step(loss,opt,params):
    opt.zero_grad(set_to_none=True)
    loss.backward()
    t.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
    opt.step()
if not Path('conversion.pt').exists():
    print('cold',score()['nll'])
    params=[p for p in s.parameters() if p.requires_grad]
    opt=optimize(params,1e-4)
    for k,(a,b,p,x) in enumerate(warm):
        with amp():loss=F.cross_entropy(student(a)[1],tensor(a[1:]))
        step(loss,opt,params)
        if k%64==0:print('warm',k,loss.item())
    t.save(state(),'conversion.tmp')
    Path('conversion.tmp').rename('conversion.pt')
    del opt
init=t.load('conversion.pt',map_location=dev,weights_only=True)
assert set(init)==set(state())
s.load_state_dict(init,strict=False)
print('converted',score()['nll'])
if 'warm' in sys.argv:sys.exit()

exec(Path("arms.py").read_text())
