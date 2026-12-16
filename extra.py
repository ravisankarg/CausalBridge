@t.no_grad()
def audit():
    s.eval()
    totals=t.zeros(5,device=dev)
    with amp():
        for a,b,p,x in val:
            i,j=align(p,False)
            h=teach(b)[-1][0]
            y=tensor(a)[i+1]
            target=F.linear(down(h[j]),s.get_output_embeddings().weight,s.lm_head.bias)
            totals[0]+=F.cross_entropy(target,y,reduction='sum')
            totals[1]+=F.cross_entropy(student(a)[1][i],y,reduction='sum')
            totals[2]+=len(i)
            totals[3]+=F.cross_entropy(teacher.lm_head(h[:-1]),tensor(b[1:]),reduction='sum')
            totals[4]+=len(b)-1
    s.train()
    r,u,n,g,m=totals.tolist()
    res=dict(readout=r/n,student=u/n,shared_tokens=n,teacher_native=g/m,teacher_tokens=m)
    print(res)
    Path('audit.json').write_text(json.dumps(res))
audit()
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
idx,w=build_map()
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
arms=['project','reverse','hybrid_mid']
