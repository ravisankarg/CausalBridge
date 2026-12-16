"""Read-only replay check. Never touches held-out scores or updates the saved state."""
from run import *
from probe import measure
fd=lock()
exp=Experiment()
ck=RUN/'17-ce.pt'
start,seconds,history,totals=restore(exp,ck,17,'ce',identity())
assert start==790
params=supervised_params(exp.s)
assert all(exp.opt.state[p]['step'].item()==790 and exp.opt.state[p]['exp_avg_sq'].is_cuda for p in params)
print('Restored',start,'updates, AdamW states:',len(params))
data,_=get('dev')
rows=[exp.read(rec) for rec in data['en'][:4]]
exp.s.eval()
with t.no_grad(),amp():
    for row,saved in zip(rows,orjson.loads((RUN/'17-ce-101120.dev.json').read_bytes())['eval']['langs']['en']['records']):
        y=ids(row[0])
        h=exp.s.roberta(y[None,:-1]).last_hidden_state[0]
        z=t.cat([exp.s.lm_head(m).float() for m in h.split(96)])
        assert int((z[1:].argmax(-1)==y[2:]).sum())==saved[8]
        assert abs(F.cross_entropy(z[1:],y[2:],reduction='none').double().sum().item()-saved[7])<1e-5
print('4 of 4 CE development records replayed')
del h,z
exp.s.train()
print('next update in memory',exp.update(exp.read(batch_list(SIZES[1],17)[0][0][0]),start).tolist())
assert exp.opt.state[params[0]]['step'].item()==791
load_student(exp.s,exp.cold)
out=measure(exp.s,'dev')
dump(RUN/'zero.probe-dev.json',out)
print('probe dev',out['macro'])
