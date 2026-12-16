"""Independent checkpoint replay and token-boundary breakdown for retained seed 17."""
import csv
from pathlib import Path
exec(Path('multilingual.py').read_text().split('def calibrate():')[0])
down.load_state_dict(t.load(out/'readout.pt',weights_only=True))
down.requires_grad_(False)
@t.no_grad()
def replay(arm):
    name='baseline' if arm=='baseline' else '17-'+arm
    load(out/(name+'.pt'))
    s.eval()
    original=json.loads((out/(name+'.json')).read_text())['test']
    observed=evaluate(test)
    assert t.allclose(observed,tensor(original).double(),rtol=1e-5,atol=1e-6)
    s.eval()
    blocks=[]
    with amp():
        for k in range(0,len(test),6):
            group=test[k:k+6]
            h,z,y,mask=forward(group)
            r,i,j,m=tensor([(r,i,j,m) for r,row in enumerate(group) for i,j,m in row[2]]).T
            pos=mask.long().flatten().cumsum(0).view_as(mask)[r,i]-1
            flags=[m==1,m==0]
            hit=(z[pos].argmax(1)==y[pos])
            values=[hit*flags[0],flags[0],hit*flags[1],flags[1]]
            if arm=='baseline':
                q=readout(teach(group)[-1][r,j])
                values.append((q.argmax(1)==y[pos])*flags[0])
            v=t.stack(values,1).float()
            blocks.append(t.zeros(len(group),len(values),device=dev).index_add_(0,r,v))
    return t.cat(blocks).view(6,256,-1).sum(1).tolist()
with (out/'boundaries.csv').open('w') as f:
    writer=csv.writer(f)
    writer.writerow(['arm','locale','exact_hits','exact_total','unmatched_hits','unmatched_total','exact_pct','unmatched_pct','teacher_readout_exact_pct'])
    for arm in ['baseline']+arms:
        values=replay(arm)
        for lang,(h,n,u,m,*q) in zip(langs,values):
            writer.writerow([arm,lang,int(h),int(n),int(u),int(m),h*100/n,u*100/m,q[0]*100/n if q else ''])
        print('verified',arm)
