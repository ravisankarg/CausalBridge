"""Round-robin milestones, local CUDA only. Call from repository root."""
import fcntl, gc, math, shutil, signal, datetime, statistics, csv
from model import *
import sys
RUN=ROOT/'runs'
RUN.mkdir(exist_ok=True)
def ts():return datetime.datetime.now().astimezone().isoformat(timespec='seconds')
def atomic(path,write):
    tmp=path.with_suffix(path.suffix+'.tmp')
    with tmp.open('wb') as f:
        write(f)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)
def dump(path,info):
    atomic(path,lambda f:f.write(orjson.dumps(info,option=orjson.OPT_INDENT_2)))
def digest(data):return hashlib.sha256(data).hexdigest()
def get(name):
    raw=(ROOT/f'{name}.json').read_bytes()
    return orjson.loads(raw),digest(raw)
def identity():
    return {name:digest((ROOT/name).read_bytes()) for name in ['model.py','corpus.py','run.py','probe.py','tasks.py','probe_inputs.json','dev.json','test.json']}
def lock():
    fd=open(ROOT/'run.lock','w')
    fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    return fd
def batch_list(n,seed):
    data,sha=get(n)
    order=[]
    rng=random.Random((seed<<20)+n)
    for group in data.values():rng.shuffle(group)
    for j in range(len(data[LANGS[0]])):
        for lang in rng.sample(LANGS,len(LANGS)):
            rows=data[lang]
            order.append((rows[j],rows[(j+1)%len(rows)]))
    return order,sha
@t.no_grad()
def evaluate(exp,name,teacher=False):
    exp.s.eval()
    data,sha=get(name)
    results={}
    with amp():
        for lang in LANGS:
            per=[]
            for rec in data[lang]:
                row=exp.read(rec)
                y=ids(row[1 if teacher else 0])
                if teacher:h=exp.g.model(y[None,:-1],use_cache=False).last_hidden_state[0]
                else:h=exp.s.roberta(y[None,:-1]).last_hidden_state[0]
                chunks=[]
                for j in range(0,len(h),96):
                    z=(exp.g if teacher else exp.s).lm_head(h[j:j+96]).float()
                    targets=y[j+1:j+1+len(z)]
                    nll=F.cross_entropy(z,targets,reduction='none')
                    top=z.topk(10,1).indices==targets[:,None]
                    chunks.append(t.stack([nll,z.argmax(-1)==targets,top[:,:5].any(1),top.any(1)],1))
                v=t.cat(chunks).double()
                pairs=[i for i,_,m in row[2] if m]
                counts=v.new_tensor([len(v),len(row[3].encode()),len(pairs)])
                per.append(t.cat([counts,v.sum(0),v[1:].sum(0)]))
            a=t.stack(per)
            assert t.isfinite(a).all()
            val=a.sum(0).tolist()
            n,b,matched,full=val[:4]
            m=n-len(per)
            results[lang]=dict(nll=val[7]/m,top1=100*val[8]/m,top5=100*val[9]/m,top10=100*val[10]/m,
                   bpb=full/b/math.log(2),tokens=int(m),bytes=int(b),shared=int(matched),records=a.tolist())
    exp.s.train()
    macro={k:statistics.mean(z[k] for z in results.values()) for k in ('top1','top5','top10','nll','bpb')}
    macro['ppl']=math.exp(macro['nll'])
    return dict(macro=macro,langs=results,split_sha256=sha)
def snapshot(exp,seed,arm,step,seconds,history,totals,signature):
    return dict(version=signature,seed=seed,arm=arm,step=step,seconds=seconds,history=history,totals=totals,
                s=partial(exp.s),maps=exp.maps.state_dict(),opt=exp.opt.state_dict())
def restore(exp,path,seed,arm,signature):
    exp.reset(seed,arm)
    if not path.exists():return 0,0.,{},[0.]*4
    # Deserialize optimizer directly onto this CUDA device.
    ck=t.load(path,map_location=D,weights_only=True)
    assert (ck['version'],ck['seed'],ck['arm'])==(signature,seed,arm)
    load_student(exp.s,ck['s'])
    exp.maps.load_state_dict(ck['maps'])
    exp.opt.load_state_dict(ck['opt'])
    return ck['step'],ck['seconds'],ck['history'],ck['totals']
def space():
    if shutil.disk_usage(ROOT).free<1320*10**6:raise RuntimeError('Under 1.32 GB free, stopping before a checkpoint write')
def ac():
    supplies=list(Path('/sys/class/power_supply').glob('*/type'))
    adapters=[p.parent/'online' for p in supplies if p.read_text().strip()=='Mains']
    return not adapters or any(x.read_text().strip()=='1' for x in adapters)
def wait_ac():
    if not ac():
        print(ts(),'waiting for AC power')
        while not ac():time.sleep(20)
def report():
    files=list(RUN.glob('*.dev.json'))
    events=sorted([orjson.loads(p.read_bytes()) for p in files],key=lambda v:(v['tokens'],v['seed'],v['arm']))
    cols=['seed','arm','tokens','seconds','tok_s','top1','top5','top10','nll','ppl','bpb','peak_mb']
    rows=[]
    for event in events:
        flat={**event,**event['eval']['macro']}
        rows.append(','.join(str(flat[k]) for k in cols))
    atomic(ROOT/'curve.csv',lambda f:f.write(('\n'.join([','.join(cols)]+rows)+'\n').encode()))
def initial(exp,signature):
    for is_teacher in [False,True]:
        tag='teacher' if is_teacher else 'zero'
        path=RUN/(tag+'.dev.json')
        if path.exists():
            assert orjson.loads(path.read_bytes())['version']==signature
            continue
        metrics=evaluate(exp,'dev',is_teacher)
        dump(path,dict(version=signature,seed=0,arm=tag,tokens=0,seconds=0.,tok_s=0,peak_mb=0,eval=metrics))
        report()
        print(ts(),tag,metrics['macro'])
def train(exp,arm,seed,stage,signature,order,sha):
    n=SIZES[stage]
    prev=0 if stage==0 else SIZES[stage-1]*10
    target=10*n
    assert len(order)==target-prev
    tag=f'{seed}-{arm}'
    ckpath=RUN/(tag+'.pt')
    prefix=tag+f'-{target*WINDOW}'
    done=RUN/(prefix+'.dev.json')
    testpath=RUN/(prefix+'.test.json')
    if done.exists():
        d=orjson.loads(done.read_bytes())
        assert d['version']==signature and d['history'][str(n)]==sha
        return
    space()
    wait_ac()
    start,seconds,history,totals=restore(exp,ckpath,seed,arm,signature)
    assert prev<=start<=target and history.get(str(n),sha)==sha
    history[str(n)]=sha
    print(ts(),'start',tag,start*WINDOW,'->',target*WINDOW,'free GB',round(shutil.disk_usage(ROOT).free/1e9,2))
    previous_peak=0.
    if start>prev:
        previous_peak=orjson.loads((ROOT/'status.json').read_bytes()).get('peak_mb',0.) if (ROOT/'status.json').exists() else 0.
    stats=t.tensor(totals,device=D,dtype=t.float64)
    t.cuda.reset_peak_memory_stats()
    tick=time.monotonic()
    for j in range(start,target):
        rec,contrast=order[j-prev]
        row=exp.read(rec)
        extra=exp.read(contrast) if arm=='shuffled' else None
        stats+=exp.update(row,j,extra)
        step=j+1
        if step%128==0 or step==target:
            t.cuda.synchronize()
            seconds+=time.monotonic()-tick
            summary=(stats/step).tolist()
            status=dict(at=ts(),seed=seed,arm=arm,step=step,tokens=step*WINDOW,goal=target*WINDOW,
                        seconds=seconds,tok_s=step*WINDOW/seconds,avg=summary,peak_mb=max(previous_peak,t.cuda.max_memory_allocated()/1e6))
            if step%1024==0 or step==target or not ac() or (step==384 and stage==0):
                space()
                ck=snapshot(exp,seed,arm,step,seconds,history,stats.tolist(),signature)
                atomic(ckpath,lambda f:t.save(ck,f))
                del ck
                print(ts(),'checkpoint',tag,step*WINDOW,round(status['tok_s']),summary)
            dump(ROOT/'status.json',status)
            wait_ac()
            tick=time.monotonic()
    t.cuda.synchronize()
    metrics=evaluate(exp,'dev')
    print(ts(),'dev',tag,target*WINDOW,metrics['macro'])
    info=dict(version=signature,at=ts(),seed=seed,arm=arm,tokens=target*WINDOW,seconds=seconds,
              tok_s=target*WINDOW/seconds,peak_mb=max(previous_peak,t.cuda.max_memory_allocated()/1e6),history=history,avg=(stats/target).tolist())
    if stage in (5,7) and not testpath.exists():
        wait_ac()
        import probe
        if not (RUN/'zero.probe.json').exists():
            saved={key:v.clone() for key,v in partial(exp.s).items()}
            load_student(exp.s,exp.cold)
            dump(RUN/'zero.probe.json',probe.measure(exp.s,'test'))
            load_student(exp.s,saved)
            del saved
        downstream=probe.measure(exp.s,'test')
        heldout=evaluate(exp,'test')
        heldout['probes']=downstream
        atomic(testpath,lambda f:f.write(orjson.dumps(dict(**info,eval=heldout))))
    if stage==7 and seed==SEEDS[0]:
        space()
        atomic(RUN/(tag+'.final'),lambda f:t.save(partial(exp.s),f))
    dump(done,dict(**info,eval=metrics))
    report()
    # Retire only this runner's own rolling resume after the last stage.
    if stage==7:ckpath.unlink(missing_ok=True)
def main():
    fd=lock()
    signature=identity()
    wait_ac()
    exp=Experiment()
    initial(exp,signature)
    for seed in SEEDS:
        for stage,n in enumerate(SIZES):
            order,sha=batch_list(n,seed)
            for arm in ARMS:
                train(exp,arm,seed,stage,signature,order,sha)
    print(ts(),'all done')
    dump(ROOT/'status.json',dict(done=True,at=ts()))
if __name__=='__main__':main()
