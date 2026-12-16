from model import *
from pathlib import Path
test=Experiment()
data=orjson.loads((ROOT/'79.json').read_bytes())
rows=[test.read(data[l][n]) for n in range(3) for l in LANGS]
test.s.eval()
with amp(),t.no_grad():
    x=ids([rows[0][0]])
    y=x.clone()
    y[:,65:]=22
    assert t.equal(test.s.roberta(x).last_hidden_state[:,:65],test.s.roberta(y).last_hidden_state[:,:65])
print('causal mask verified')
for arm in ARMS:
    test.reset(17,arm)
    assert all(t.equal(v,test.cold[k]) for k,v in partial(test.s).items())
    t.cuda.reset_peak_memory_stats()
    start=time.monotonic()
    stats=[]
    for n,row in enumerate(rows[:15]):
        stat=test.update(row,n,rows[n+10])
        if not n:
            print(arm,'first',stat.tolist())
            start=time.monotonic()
        else:stats.append(stat)
    t.cuda.synchronize()
    print(arm,'tok/s',round(14*128/(time.monotonic()-start)), 'MB',round(t.cuda.max_memory_allocated()/1e6),t.stack(stats).mean(0).tolist())
