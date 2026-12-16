"""Summarize completed dev gates and local progress. Never reads held-out outcomes."""
import argparse,csv,datetime,json,io,shutil
from pathlib import Path
root=Path('direct')
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--snapshot',action='store_true',help='refresh only the aggregate dev evidence in the working tree')
    args=p.parse_args()
    status=root/'status.json'
    if status.exists():
        v=json.loads(status.read_text())
        print('Latest reported update',v)
    print('Free disk GB',round(shutil.disk_usage(root).free/1e9,2))
    if not (root/'curve.csv').exists():return
    blob=(root/'curve.csv').read_bytes()
    rows=list(csv.DictReader(io.StringIO(blob.decode())))
    print('Seed    Arm           Tokens      Top-1 %      NLL     BPB')
    meta=[]
    for r in rows:
        print(f"{r['seed']:>4}    {r['arm']:<10} {int(r['tokens']):>10,} {float(r['top1']):>10.3f} {float(r['nll']):>8.3f} {float(r['bpb']):>7.3f}")
        if args.snapshot and int(r['tokens']):
            tag=f"{r['seed']}-{r['arm']}-{r['tokens']}"
            doc=json.loads((root/'runs'/f'{tag}.dev.json').read_text())
            for lang,s in doc['eval']['langs'].items():
                meta.append([doc['at'],r['seed'],r['arm'],r['tokens'],lang]+[s[k] for k in ('top1','top5','top10','nll','bpb','tokens')])
    if args.snapshot:
        (Path('evidence')/'curve.csv').write_bytes(blob)
        with open('evidence/by_language.csv','w') as f:
            out=csv.writer(f,lineterminator='\n')
            out.writerow(['at','seed','arm','train_tokens','locale','top1','top5','top10','nll','bpb','scored_tokens'])
            out.writerows(meta)
if __name__=='__main__':main()
