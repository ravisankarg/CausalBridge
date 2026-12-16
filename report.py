import torch as t,json
from pathlib import Path
seeds=[17,29,43]
arms='ce lexical shared candidate dual dual_mid carry_dual carry_dual_mid project reverse hybrid_mid'.split()
t.cuda.manual_seed(822)
draw=t.randint(64,(4000,64),device='cuda')
table=['| Arm | Dev NLL | Difference vs CE | 95% prompt interval | Top 1 | Seconds |','|---|---:|---:|---:|---:|---:|']
for arm in arms:
    rows=[json.loads(Path(f'{seed}-{arm}.json').read_text()) for seed in seeds]
    raw=t.tensor([r['raw'] for r in rows],device='cuda',dtype=t.float64)
    assert raw.shape==(3,64,3) and t.isfinite(raw).all()
    if arm=='ce':base=raw
    assert t.equal(raw[:,:,2],base[:,:,2])
    delta=(raw-base).mean(0)[:,0]
    n=raw[0,:,2]
    ci=t.quantile(delta[draw].sum(1)/n[draw].sum(1),t.tensor([.025,.975],device='cuda',dtype=t.float64))
    loss,hits,count=raw.sum((0,1)).tolist()
    sec=sum(r['seconds'] for r in rows)/3
    table.append(f'| {arm} | {loss/count:.5f} | {delta.sum()/n.sum():+.5f} | [{ci[0]:+.5f}, {ci[1]:+.5f}] | {100*hits/count:.2f}% | {sec:.2f} |')
    print(arm,[round(r['nll']-float(base[k,:,0].sum()/n.sum()),5) for k,r in enumerate(rows)])
print(*table,sep='\n')
Path('results.md').write_text('# Local development pilot\n\n'+ '\n'.join(table)+'\n\nNats per student token, lower is better. Paired bootstrap over 64 prompts after averaging the three fixed seeds. Intervals exclude seed uncertainty and are unadjusted for multiple comparisons. Seconds cover 64 training updates only, excluding conversion, readout calibration, mapping and evaluation.\n')
