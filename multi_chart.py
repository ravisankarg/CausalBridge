"""Render paired bootstrap and per-seed results calculated by multi_report.py."""
from pathlib import Path
import math
root=Path('multi')
section=(root/'results.md').read_text().split('## Paired contrasts')[1].split('## Training cost')[0]
labels={'reverse':'Teacher to student','lexical':'Lexical mapping','project':'X-Token variant','candidate':'SimCT variant','shared':'Shared Gemma head','dual':'Dual space','dual_mid':'Dual + intermediate','carry_dual':'Carry + dual','carry_dual_mid':'Carry + dual + intermediate','hybrid_mid':'Carry on intermediate only','overlap':'Exact vocabulary overlap','hidden':'Intermediate only'}
data=[]
for line in section.splitlines():
    if ' minus ce |' not in line:continue
    name,s1,s2,s3,mean,ci=[x.strip() for x in line.split('|')[1:-1]]
    arm=name.split()[0]
    if arm=='baseline':continue
    data.append((float(mean),arm,[float(x) for x in (s1,s2,s3)],*map(float,ci[1:-1].split(','))))
assert len(data)==12
span=math.ceil(10*max(abs(x) for m,a,ss,l,h in data for x in [*ss,l,h]))/10
def x(v):return 615+285*v/span
svg=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1040 710" width="1040" height="710"><rect width="1040" height="710" fill="white"/><g font-family="DejaVu Sans, sans-serif" fill="#142d45">']
def text(x,y,s,size=15,anchor='start',bold=400):
    svg.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" font-weight="{bold}">{s}</text>')
text(30,40,'Does distillation improve next-token accuracy?',26,bold=700)
text(30,72,'Change from continued cross-entropy training in percentage points, averaged over six languages',17)
text(30,111,'Method',15,bold=700)
text(1005,111,'Mean Δ',15,'end',700)
for i in range(-2,3):
    v=span*i/2
    pos=x(v)
    c='#688296' if not i else '#e4e9ef'
    svg.append(f'<path d="M{pos} 125V605" stroke="{c}" stroke-width="1.5"/>')
    text(pos,111,f'{v:+.2f}' if i else '0',14,'middle')
for k,(mean,arm,ss,lo,hi) in enumerate(sorted(data,reverse=True)):
    y=146+40*k
    text(30,y+5,labels[arm])
    color='#00796b' if mean>=0 else '#ad5439'
    svg.append(f'<path d="M{x(lo)} {y} H{x(hi)}" stroke="{color}" stroke-width="2.2"/>')
    for j,p in enumerate(ss):
        svg.append(f'<circle cx="{x(p)}" cy="{y+7*(j-1)}" r="3.2" fill="white" stroke="#455e79" stroke-width="1.2"/>')
    svg.append(f'<circle cx="{x(mean)}" cy="{y}" r="5" fill="{color}"/>')
    text(1005,y+5,f'{mean:+.3f}',16,'end',600)
text(30,645,'Filled dot = mean     Open dots = three seeds     Line = paired 95% interval over source IDs',16)
text(30,676,'MASSIVE 1.1  •  1,536 test utterances  •  First tokens excluded  •  Intervals unadjusted for multiple comparisons',14)
(root/'accuracy.svg').write_text(''.join(svg)+'</g></svg>')
