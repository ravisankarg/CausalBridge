"""Family-wise exploratory intervals on test accuracy for 12 KD variants vs CE."""
from multi_report import *
methods=arms[2:]
assert len(methods)==12
delta=t.stack([(raw[a]-raw['ce']).mean(0)[...,3] for a in methods])
features=t.cat([delta,raw['ce'][0,...,5][None]],0).permute(1,2,0).contiguous()
draws=[]
t.cuda.manual_seed(371)
for _ in range(50):
    f=t.zeros(1000,n,device=gpu)
    f.scatter_add_(1,t.randint(n,f.shape,device=gpu),t.ones_like(f))
    samples=t.bmm(f[:,cluster].view(-1,6,256).transpose(0,1).double(),features)
    draws.append((samples[:,:,:-1]/samples[:,:,-1:]).mean(0)*100)
d=t.cat(draws)
alpha=.05/(2*len(methods))
bounds=t.quantile(d,tensor([alpha,1-alpha]),dim=0).T.tolist()
lines=['# Additional paired accuracy checks','','Bonferroni percentile intervals for twelve KD comparisons with CE, nominal 95% family coverage. Resampled 50,000 sets of source IDs on CUDA, conditional on the observed seeds. This post-hoc check does not resolve training-seed uncertainty.','','| Method | Lower pp | Upper pp |','|---|---:|---:|']
for a,(lo,hi) in zip(methods,bounds):lines.append(f'| {a} | {lo:+.4f} | {hi:+.4f} |')
lines.extend(['','Exploratory pairwise accuracy differences with standalone 95% intervals',''])
for a,b in [('project','overlap'),('project','reverse'),('project','candidate')]:
    v=d[:,methods.index(a)]-d[:,methods.index(b)]
    l,h=t.quantile(v,tensor([.025,.975])).tolist()
    lines.append(f'* {a} minus {b}  {(pct(raw[a])-pct(raw[b])).mean():+.3f} pp [{l:+.3f}, {h:+.3f}]')
(root/'adjusted.md').write_text('\n'.join(lines)+'\n')
