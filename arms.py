# Executed after pilot.py prepares the common baseline.
def bridge(a,b):
    return t.nn.Sequential(t.nn.LayerNorm(a),t.nn.Linear(a,b),t.nn.LayerNorm(b)).to(dev)
def kl(q,z):
    return F.kl_div(z.float().log_softmax(-1),q.detach().float().softmax(-1),reduction='batchmean')
def align(p,carry):
    i,j=zip(*[(i,j) for i,j,m in p if carry or m])
    return tensor(i),tensor(j)
# Learn a teacher-to-student readout on warm-up data only, then freeze it.
t.manual_seed(91)
down=bridge(640,384)
if not Path('readout.pt').exists():
    opt=optimize(down.parameters(),.002)
    for a,b,p,x in warm:
        i,j=align(p,False)
        with amp():
            h=teach(b)[-1][0,j]
            z=F.linear(down(h),s.get_output_embeddings().weight,s.lm_head.bias.detach())
            loss=F.cross_entropy(z,tensor(a)[i+1])
        step(loss,opt,list(down.parameters()))
    t.save(down.state_dict(),'readout.pt')
    del opt
down.load_state_dict(t.load('readout.pt',weights_only=True))
down.requires_grad_(False)
# Sparse one-best lexical mapping, train-only counts override missing exact strings.
counts=defaultdict(Counter)
for a,b,p,x in warm:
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
def candidates(x):
    # Score the same literal continuations under both native tokenizers.
    words=x.split()+["a","new","example","text"]
    prefix=' '.join(words[:3])
    choices=list(dict.fromkeys([words[3],'the','information','unusual','response']))[:4]
    def batch(tok):
        start=encode(tok,prefix)[0]
        seq=[encode(tok,prefix+' '+c)[0] for c in choices]
        assert all(a[:len(start)]==start for a in seq)
        indices=[(r,i-1,a[i]) for r,a in enumerate(seq) for i in range(len(start),len(a))]
        return tensor([a+[tok.pad_token_id]*(max(map(len,seq))-len(a)) for a in seq]),tensor(indices).T
    def logp(model,tok):
        a,(r,i,y)=batch(tok)
        if model is s:z=s.lm_head(s.roberta(a,attention_mask=a.ne(tok.pad_token_id)).last_hidden_state[r,i])
        else:z=teacher.lm_head(teacher.model(a,attention_mask=a.ne(tok.pad_token_id),use_cache=False).last_hidden_state[r,i])
        l=-F.cross_entropy(z,y,reduction='none')
        return t.stack([l[r==k].mean() for k in range(len(choices))])[None]
    return kl(logp(teacher,tt),logp(s,st))
arms=['ce','lexical','shared','candidate','dual','dual_mid','carry_dual','carry_dual_mid']
if "extra" in sys.argv:exec(Path("extra.py").read_text())
for seed in [17,29,43]:
    order=random.Random(seed).sample(train,64)
    for arm in arms:
        name=Path(f'{seed}-{arm}.json')
        if name.exists():continue
        s.load_state_dict(init,strict=False)
        t.manual_seed(seed)
        up,mid=bridge(384,640),bridge(384,640)
        params=[v for v in s.parameters() if v.requires_grad]+list(up.parameters())+list(mid.parameters())
        opt=optimize(params,5e-5)
        t.cuda.reset_peak_memory_stats()
        now=time.monotonic()
        masses=[]
        for k,(a,b,p,x) in enumerate(order):
            t.cuda.manual_seed(seed*1000+k)
            with amp():
                h,z=student(a)
                loss=F.cross_entropy(z,tensor(a[1:]))
                if arm=='candidate':
                    s.eval()
                    loss=loss+.2*candidates(x)
                    s.train()
                elif arm!='ce':
                    i,j=align(p,arm.startswith('carry'))
                    g=teach(b)
                    q=teacher.lm_head(g[-1][0,j])
                    if arm in ('lexical','project'):
                        aux,mass=(projection if arm=='project' else lexical)(q,z[i])
                        masses.append(mass.detach())
                        loss=loss+.2*aux
                    else:
                        if arm!='reverse':loss=loss+.2*kl(q,teacher.lm_head(up(h[-1][0,i])))
                        if 'dual' in arm or arm in ('reverse','hybrid_mid'):
                            target=F.linear(down(g[-1][0,j]),s.get_output_embeddings().weight,s.lm_head.bias.detach())
                            loss=loss+.2*kl(target,z[i])
                        if 'mid' in arm:
                            if arm=='hybrid_mid':i,j=align(p,True)
                            loss=loss+.2*(1-F.cosine_similarity(mid(h[6][0,i]).float(),g[9][0,j].float()).mean())
            step(loss,opt,params)
        t.cuda.synchronize()
        stats=dict(seconds=time.monotonic()-now,peak_mb=t.cuda.max_memory_allocated()/1e6,
                   mass=t.stack(masses).mean().item() if masses else None)
        stats.update(score())
        print(seed,arm,{k:v for k,v in stats.items() if k!='raw'})
        if seed==17:t.save(state(),name.with_suffix('.pt'))
        name.write_text(json.dumps(stats))
        del opt
