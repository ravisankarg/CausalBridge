"""Optional checkpoint replay of top-1 concentration on a fixed development subset."""
from model import D, WINDOW, LANGS, ARMS, SW, ST, ids, amp, load_student, read, tok, SOURCE
from model import t, XLMRobertaForCausalLM, XLMRobertaConfig, load_file
from pathlib import Path
import csv, orjson


@t.no_grad()
def inspect_predictions(root, seed, tokens, signature):
    """Caller holds run.lock. Only score weights with the exact recorded checkpoint step."""
    data = orjson.loads((root/'dev.json').read_bytes())
    st, tt = tok()
    with SOURCE.open('rb') as f:
        samples = [read(f,r,st,tt)[0] for lang in LANGS for r in data[lang][:4]]
    x = ids(samples)
    cfg = XLMRobertaConfig.from_pretrained(ST,is_decoder=True,use_cache=False)
    s = XLMRobertaForCausalLM(cfg).to(D).eval()
    s.get_input_embeddings().requires_grad_(False)
    s.load_state_dict(load_file(str(SW),device=D),strict=False)
    s.tie_weights()
    rows = []
    for arm in ARMS:
        tag = f'{seed}-{arm}'
        fixed = root/'runs'/f'{tag}-{tokens}.ref'
        ck = fixed if fixed.exists() else root/'runs'/f'{tag}.pt'
        if not ck.is_file():
            continue
        saved = t.load(ck,map_location=D,weights_only=True)
        if saved['step']*WINDOW != tokens:
            del saved
            continue
        assert saved['version']==signature and saved['arm']==arm and saved['seed']==seed
        load_student(s,saved['s'])
        del saved
        out = []
        with amp():
            for row in x:
                h = s.roberta(row[None,:-1]).last_hidden_state[0]
                pred = t.cat([s.lm_head(chunk).float().argmax(1) for chunk in h.split(96)])
                out.append(pred[1:])
        p = t.stack(out)
        ref = orjson.loads((root/'runs'/f'{tag}-{tokens}.dev.json').read_bytes())['eval']['langs']
        expected = [r[8] for lang in LANGS for r in ref[lang]['records'][:4]]
        assert (p==x[:,2:]).sum(1).tolist()==expected
        counts = p.flatten().bincount(minlength=cfg.vocab_size)
        mode = counts.argmax()
        rows.append([seed,arm,tokens,len(samples),p.numel(),int((counts>0).sum()),int(mode),
                     int(counts[mode]),float((p==x[:,2:]).float().mean()*100)])
    if rows:
        filename = root/f'analysis-dev-{tokens}-{seed}-diversity.csv'
        with filename.open('w') as f:
            writer=csv.writer(f,lineterminator='\n')
            writer.writerow(['seed','arm','training_tokens','documents','positions','distinct_top1','modal_id','modal_count','accuracy_pct'])
            writer.writerows(rows)
        print('Replayed available checkpoints:',filename)
