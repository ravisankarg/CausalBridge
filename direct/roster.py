"""Read the indexed training tranches with the pinned tokenizers, without model inference."""
from corpus import ROOT, SOURCE, tok, read, SIZES, orjson, LANGS
import csv,sys
def validate():
    a,b=tok()
    writer=csv.writer(sys.stdout,lineterminator='\n')
    writer.writerow(['tranche','locale','records','min_exact','eligible','exact','fallback_under_32'])
    with SOURCE.open('rb') as f:
        for size in SIZES:
            data=orjson.loads((ROOT/f'{size}.json').read_bytes())
            for lang in LANGS:
                counts=[]
                total=0
                for rec in data[lang]:
                    row=read(f,rec,a,b)
                    assert row[4]==lang
                    counts.append(sum(v[2] for v in row[2]))
                    total+=len(row[2])
                writer.writerow([size,lang,len(counts),min(counts),total,sum(counts),sum(n<32 for n in counts)])
                sys.stdout.flush()
if __name__=='__main__':validate()
