"""CUDA analysis. Paired resampling of source IDs, fixed seeds and language macro."""
import json,csv,sys,torch as t
from pathlib import Path
root=Path('multi')
data=json.loads((root/'data.json').read_text())
rows=sum(data[12:],[])
langs=[r[0][4] for r in data[12:]]
seeds=[17,29,43]
arms=['baseline','ce','reverse','lexical','project','candidate','shared','dual','dual_mid','carry_dual','carry_dual_mid','hybrid_mid','overlap','hidden']
def read(arm):
    paths=[root/'baseline.json']*3 if arm=='baseline' else [root/f'{seed}-{arm}.json' for seed in seeds]
    return [json.loads(p.read_text()) for p in paths]
ids={k:i for i,k in enumerate(sorted(set(r[-1] for r in rows)))}
gpu='cuda'
def tensor(x):return t.tensor(x,device=gpu,dtype=t.float64)
cluster=t.tensor([ids[r[-1]] for r in rows],device=gpu)
t.cuda.manual_seed(2501)
n=len(ids)
freq=t.zeros(5000,n,device=gpu,dtype=t.float32)
freq.scatter_add_(1,t.randint(n,freq.shape,device=gpu),t.ones_like(freq))
weights=freq[:,cluster].view(-1,6,256).double()
raw={a:tensor([d['test'] for d in read(a)]).view(3,6,256,6) for a in arms}
for v in raw.values():
    assert t.isfinite(v).all()
    assert (v[...,2]==tensor([len(r[0])-1 for r in rows]).view(6,256)).all()
    assert (v[...,5]==v[...,2]-1).all()
    assert (v[...,3]<=v[...,5]).all()
def pct(v):return v[...,3].sum(-1)*100/v[...,5].sum(-1)
def interval(a,b):
    v=(raw[a]-raw[b]).mean(0)
    d=((v[...,3]*weights).sum(-1)/(raw[b][0,...,5]*weights).sum(-1)).mean(1)*100
    return t.quantile(d,tensor([.025,.975])).tolist()
table=['# Multilingual next-token prediction on MASSIVE 1.1','',
       'Each language has 256 held-out utterances. Accuracy excludes the first token. NLL uses the same positions. Macro gives each language equal weight. Differences are percentage points against continued CE. Intervals are paired 95% bootstrap intervals over source IDs, conditional on the three seeds.','',
       '| Method | '+' | '.join(langs)+' | Macro % | Δ pp | 95% interval | NLL |',
       '|---|'+'---:|'*10]
with (root/'metrics.csv').open('w') as f:
    writer=csv.writer(f)
    writer.writerow(['arm','seed','locale','correct','tokens','acc_pct','nll','acc_first_included_pct','nll_first_included'])
    for a,v in raw.items():
        for seed,m in zip(seeds,v):
            if a=='baseline' and seed!=17:continue
            for l,q in zip(langs,m.sum(1).tolist()):
                hits,total_loss,count,correct,loss,num=q
                writer.writerow([a,seed if a!='baseline' else 'shared',l,int(correct),int(num),100*correct/num,loss/num,100*hits/count,total_loss/count])
        acc=pct(v).mean(0)
        macro=float(acc.mean())
        nll=float((v[...,4].sum(-1)/v[...,5].sum(-1)).mean())
        diff=0. if a=='ce' else macro-float(pct(raw['ce']).mean())
        lo,hi=interval(a,'ce')
        table.append('| '+a+' | '+' | '.join(f'{x:.2f}' for x in acc.tolist())+f' | {macro:.3f} | {diff:+.3f} | [{lo:+.3f}, {hi:+.3f}] | {nll:.4f} |')
table+=['','## Paired contrasts','','| A minus B | Seed 17 | Seed 29 | Seed 43 | Mean pp | 95% interval |','|---|---:|---:|---:|---:|---:|']
for a,b in [(a,'ce') for a in arms if a!='ce']+[('dual','reverse'),('dual_mid','dual'),('carry_dual_mid','carry_dual'),('carry_dual_mid','dual_mid'),('hybrid_mid','dual_mid')]:
    d=(pct(raw[a])-pct(raw[b])).mean(1)
    lo,hi=interval(a,b)
    table.append(f'| {a} minus {b} | '+' | '.join(f'{x:+.3f}' for x in d.tolist())+f' | {d.mean():+.3f} | [{lo:+.3f}, {hi:+.3f}] |')
table+=['',f'{len(rows)} utterances from {n} source IDs, {int(raw["ce"][0,...,5].sum())} scored positions. Intervals use 5,000 bootstrap draws and are unadjusted for multiple comparisons. The seed columns show run-to-run variability separately.','', '## Training cost and coverage','','| Arm | Mean seconds | Peak allocated MB | Coverage |','|---|---:|---:|---:|']
for a in arms[1:]:
    info=read(a)
    coverage='—' if info[0]['coverage'] is None else f"{sum(r['coverage'] for r in info)/3:.3f}"
    table.append(f"| {a} | {sum(r['seconds'] for r in info)/3:.1f} | {max(r['peak_mb'] for r in info):.0f} | {coverage} |")
table+=['','Timing includes a midpoint checkpoint and excludes preparation, warm-up, projection fitting and evaluation. Coverage is retained probability within teacher top 8,192 for project, absolute retained teacher mass for lexical, total shared mass for overlap and fraction of examples with four candidates for candidate.']
(root/'results.md').write_text('\n'.join(table)+'\n')
print(*table,sep='\n')
