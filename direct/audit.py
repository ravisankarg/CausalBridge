"""Exhaustive decoded-prefix audit over development only. No training or test scores."""
from corpus import *
from collections import Counter
from pathlib import Path
def audit():
    s,t=tok()
    result=[]
    data=orjson.loads((ROOT/'dev.json').read_bytes())
    with SOURCE.open('rb') as f:
        for lang in LANGS:
            counts=Counter()
            for rec in data[lang]:
                a,b,p,x,l,_=read(f,rec,s,t)
                assert l==lang
                counts['docs']+=1
                counts['pairs']+=len(p)
                counts['eligible_exact']+=sum(v[2] for v in p)
                counts['min32']+=int(sum(v[2] for v in p)>=32)
                for i,j,m in p:
                    u=s.decode(a[1:i+1],skip_special_tokens=False)
                    v=t.decode(b[1:j+1],skip_special_tokens=False)
                    counts['errors']+=int(not (u and x.startswith(u) and u.startswith(v) and bool(m)==(u==v)))
            result.append(dict(lang=lang,**counts))
    print('language,docs,eligible,exact,at_least_32_exact,invalid_prefixes')
    for r in result:print('{lang},{docs},{pairs},{eligible_exact},{min32},{errors}'.format(**r))
    assert sum(r['errors'] for r in result)==0
if __name__=='__main__':audit()
