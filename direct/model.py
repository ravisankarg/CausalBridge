"""CUDA-only losses for the cold conversion study."""
from corpus import *
import torch as t
import torch.nn.functional as F
from transformers import XLMRobertaConfig, XLMRobertaForCausalLM, AutoModelForCausalLM
from safetensors.torch import load_file
D='cuda:0'
def ids(x):return t.tensor(x,device=D,dtype=t.long)
def amp():return t.autocast('cuda',dtype=t.bfloat16)
def kl(q,z):
    return F.kl_div(z.float().log_softmax(-1),q.detach().float().softmax(-1),reduction='batchmean')
def bridge(a,b):
    return t.nn.Sequential(t.nn.LayerNorm(a),t.nn.Linear(a,b),t.nn.LayerNorm(b)).to(D)
ARMS=['ce','overlap','project','candidate','hidden','shared','reverse','dual','hybrid','shuffled']
SEEDS=[17,29,43]
K=32
def model():
    assert t.cuda.is_available() and t.cuda.is_bf16_supported()
    print(t.cuda.get_device_name(0),t.ones(1,device=D),t.__version__)
    for file in [SW,TE/'model.safetensors']:
        with file.open('rb') as f:
            sha=hashlib.sha256(f.read()).hexdigest()
            assert sha==file.resolve().name,sha
    cfg=XLMRobertaConfig.from_pretrained(ST,is_decoder=True,use_cache=False)
    s=XLMRobertaForCausalLM(cfg).to(D)
    missing,extra=s.load_state_dict(load_file(str(SW),device=D),strict=False)
    assert set(missing)<= {'lm_head.decoder.bias','lm_head.decoder.weight'} and not extra
    s.tie_weights()
    assert s.get_input_embeddings().weight is s.get_output_embeddings().weight
    s.get_input_embeddings().requires_grad_(False)
    g=AutoModelForCausalLM.from_pretrained(TE,dtype=t.bfloat16).to(D).eval().requires_grad_(False)
    assert all(p.is_cuda for m in (s,g) for p in m.parameters())
    return s,g
def supervised_params(m):return [v for v in m.parameters() if v.requires_grad]
def partial(m):return {k:v.detach() for k,v in m.named_parameters() if v.requires_grad}
def load_student(s,obj):
    assert set(obj)==set(partial(s))
    s.load_state_dict(obj,strict=False)
def common(st,tt):
    a,b=st.get_vocab(),tt.get_vocab()
    pairs=[(a[v],b[v]) for v in sorted(a.keys()&b.keys()) if 4<=a[v]<250001 and b[v]>=4]
    assert len(pairs)==101311,len(pairs)
    return ids(pairs).T.contiguous()
def build_map(st,tt):
    vocab=tt.get_vocab()
    rows=[]
    for i in range(st.get_vocab_size()):
        token=st.id_to_token(i)
        row=[vocab[token]] if token in vocab else tt.encode(token.replace('▁',' '),add_special_tokens=False).ids[:4]
        rows.append((row+[-1]*4)[:4])
    idx=ids(rows).T.contiguous()
    w=(idx>=0)*t.tensor([1.,.1,.01,.001],device=D)[:,None]
    assert (w.sum(0)>0).all()
    return idx.clamp_min(0),w/w.sum(0,keepdim=True)
def project(q,z,proj):
    idx,w=proj
    prob=z.float().softmax(-1)
    out=t.zeros_like(q,dtype=t.float32)
    for col,weight in zip(idx,w):
        out.scatter_add_(1,col.expand_as(prob),weight*prob)
    values,top=q.float().topk(8192)
    pred=out.gather(1,top)
    keep=pred>0
    target=values.masked_fill(~keep,-t.inf)
    return kl(target,pred.clamp_min(1e-30).log()),(keep*values.softmax(-1)).sum(-1).mean()
def choices(st,tt,row,k):
    # Within-document distractors keep language and writing system fixed.
    x=row[3]
    enc=st.encode(x,add_special_tokens=False)
    lengths=endpoints(x,enc,st,True)
    ends=[lengths[i] for i,j,m in row[2] if m]+[len(x.encode())]
    raw=x.encode()
    units=[(raw[:a].decode(),raw[a:b].decode()) for a,b in zip(ends,ends[1:]) if raw[a:b].strip()]
    rng=random.Random(k)
    rng.shuffle(units)
    for prefix,answer in units[:8]:
        starts=[tok.encode(prefix,add_special_tokens=False).ids for tok in [st,tt]]
        group=[]
        for c in dict.fromkeys([answer]+[v for _,v in units]):
            if c.startswith(' ')!=answer.startswith(' '):continue
            seqs=[]
            for tok,u in zip((st,tt),starts):
                # Both tokenizers must preserve the complete prefix.
                a=tok.encode(prefix+c,add_special_tokens=False).ids
                if a[:len(u)]!=u or not 0<len(a)-len(u)<=6 or tok.decode(a,skip_special_tokens=False)!=prefix+c:break
                seqs.append(a)
            if len(seqs)==2:group.append(seqs)
            elif c==answer:break
            if len(group)==4:return group,starts
    return [],[]
def candidate(s,g,st,tt,row,k):
    group,starts=choices(st,tt,row,k)
    if not group:return None
    def scores(j):
        seqs=[[0 if not j else 2]+v[j] for v in group]
        n=max(map(len,seqs))
        a=ids([z+[(0 if j else 1)]*(n-len(z)) for z in seqs])
        r,i=ids([(r,i) for r,z in enumerate(seqs) for i in range(len(starts[j]),len(z)-1)]).T
        if j:h=g.model(a,attention_mask=a.ne(0),use_cache=False).last_hidden_state
        else:h=s.roberta(a,attention_mask=a.ne(1)).last_hidden_state
        logits=(g if j else s).lm_head(h[r,i])
        vals=-F.cross_entropy(logits,a[r,i+1],reduction='none')
        return vals.new_zeros(4).scatter_reduce_(0,r,vals,'mean',include_self=False)[None]
    s.eval()
    try:return kl(scores(1),scores(0))
    finally:s.train()
class Experiment:
    def __init__(self):
        self.s,self.g=model()
        self.st,self.tt=tok()
        self.shared=common(self.st,self.tt)
        self.proj=None
        self.cold={k:v.clone() for k,v in partial(self.s).items()}
        self.file=SOURCE.open('rb')
    def read(self,rec):return read(self.file,rec,self.st,self.tt)
    def reset(self,seed,arm):
        self.arm,self.seed=arm,seed
        if arm=='project' and self.proj is None:self.proj=build_map(self.st,self.tt)
        load_student(self.s,self.cold)
        self.s.train()
        t.manual_seed(seed)
        self.maps=t.nn.ModuleDict(dict(up=bridge(384,640),mid=bridge(384,640),down=bridge(640,384)))
        self.params=supervised_params(self.s)+supervised_params(self.maps)
        self.opt=t.optim.AdamW([{'params':supervised_params(self.s),'lr':.0002},
                               {'params':supervised_params(self.maps),'lr':.001}],fused=True)
    def positions(self,row,k,carry=False):
        eligible=[(i,j) for i,j,m in row[2] if m or carry]
        rng=random.Random(k)
        return ids(rng.sample(eligible,K) if len(eligible)>=K else rng.choices(eligible,k=K)).T
    def auxiliary(self,row,h,k,other):
        s,g=self.s,self.g
        arm=self.arm
        zero=h[-1].new_zeros((),dtype=t.float32)
        if arm=='candidate':
            loss=candidate(s,g,self.st,self.tt,row,k)
            return (zero,zero,zero) if loss is None else (loss,zero,zero+1.)
        carry=arm=='hybrid'
        i,j=self.positions(row,k,carry)
        src=row
        if arm=='shuffled':
            assert other[4]==row[4] and row[3]!=other[3]
            src=other
            _,j=self.positions(other,k+33)
        gh=g.model(ids([src[1]]),output_hidden_states=True,use_cache=False).hidden_states
        rep=gh[-1][0,j]
        losses=[]
        calibration=coverage=zero
        if arm in ('hidden','hybrid'):
            losses.append((1-F.cosine_similarity(self.maps.mid(h[6][0,i]).float(),gh[9][0,j].float())).mean())
        if arm not in ('hidden','reverse'):
            q=g.lm_head(rep)
            if arm in ('shared','dual','hybrid'):
                losses.append(kl(q,g.lm_head(self.maps.up(h[-1][0,i]))))
        if arm in ('reverse','dual','hybrid','overlap','shuffled','project'):
            z=s.lm_head(h[-1][0,i])
            if arm in ('overlap','shuffled'):
                a,b=self.shared
                common_q=q.index_select(1,b)
                coverage=(common_q.float().logsumexp(1)-q.float().logsumexp(1)).exp().mean()
                losses.append(kl(common_q,z.index_select(1,a)))
            if arm=='project':
                value,coverage=project(q,z,self.proj)
                losses.append(value)
            if arm in ('reverse','dual','hybrid'):
                # Readout learns online. Its current predictions are detached before the same-step update.
                target=F.linear(self.maps.down(rep),s.get_output_embeddings().weight,s.lm_head.bias.detach())
                calibration=F.cross_entropy(target,ids(row[0])[i+1])
                losses.append(kl(target,z))
        return t.stack(losses).mean(),calibration,coverage
    def update(self,row,step,other=None):
        k=self.seed*10000000+step
        t.cuda.manual_seed(k)
        self.opt.zero_grad(set_to_none=True)
        x=ids([row[0]])
        with amp():
            h=self.s.roberta(x[:,:-1],output_hidden_states=True).hidden_states
        # Chunk head gradients to keep full-vocabulary CE inside the 4 GiB budget.
        leaf=h[-1].detach().requires_grad_(True)
        total=x.new_zeros((),dtype=t.float32)
        for p in range(0,WINDOW,64):
            with amp():
                loss=F.cross_entropy(self.s.lm_head(leaf[0,p:p+64]),x[0,p+1:p+65],reduction='sum')/WINDOW
            loss.backward()
            total+=loss.detach()
        aux=fit=coverage=total.new_zeros(())
        if self.arm!='ce':
            with amp():aux,fit,coverage=self.auxiliary(row,h,k,other)
        # A single backward through the decoder, including layer-6 and final-state gradients.
        extra=.2*aux+fit
        if extra.requires_grad:
            t.autograd.backward([h[-1],extra],[leaf.grad,None])
        else:h[-1].backward(leaf.grad)
        # Keep calibration gradients from changing the student clipping coefficient.
        t.nn.utils.clip_grad_norm_(self.s.parameters(),1.,error_if_nonfinite=True)
        t.nn.utils.clip_grad_norm_(self.maps.parameters(),1.,error_if_nonfinite=True)
        self.opt.step()
        return t.stack([total,aux.detach(),fit.detach(),coverage.detach()])
