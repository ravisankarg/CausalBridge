"""Analyze a complete matched gate on the local GPU. Missing cells are never imputed."""
import argparse
import csv
from pathlib import Path
import statistics

from run import ARMS, SEEDS, SIZES, WINDOW, D, RUN, ROOT, LANGS, identity, orjson, t, lock, get


def paths(split, stage, seeds, root=RUN):
    tokens = SIZES[stage] * len(LANGS) * WINDOW
    if split not in ('dev', 'test'):
        raise ValueError('Unknown split')
    if split == 'test' and (stage not in (5, 7) or list(seeds) != SEEDS):
        raise ValueError('Test analysis requires all three seeds at the 10M or 50M gate')
    return {(seed, arm): root / f'{seed}-{arm}-{tokens}.{split}.json'
            for seed in seeds for arm in ARMS}


def require_complete(files):
    missing = [p.name for p in files.values() if not p.is_file()]
    if missing:
        raise SystemExit(f'Incomplete gate. {len(missing)} missing, including {missing[0]}. No outcomes opened.')


def paired(records, draws=50000):
    """Input [seed,arm,language,doc] of correct counts. All docs have 127 scored tokens."""
    if not records.is_cuda or records.shape[1:3] != (len(ARMS), len(LANGS)):
        raise ValueError('Expected a complete CUDA cohort')
    _, _, languages, n = records.shape
    values = records.double() * (100. / (WINDOW-1))
    observed = values.mean((2, 3))
    delta = (values[:, 1:] - values[:, :1]).mean(0).permute(1, 2, 0).contiguous()
    t.cuda.manual_seed(371)
    sims = []
    for first in range(0, draws, 128):
        count = min(128, draws-first)
        shape = (languages, count, n)
        idx = t.randint(n, shape, device=D)
        freq = t.zeros(shape, device=D, dtype=t.float64)
        freq.scatter_add_(2, idx, t.ones_like(freq))
        sims.append(t.bmm(freq, delta).mean(0)/n)
    alpha = .05 / (2*(len(ARMS)-1))
    bounds = t.quantile(t.cat(sims), delta.new_tensor([alpha, 1.-alpha]), dim=0)
    return observed.tolist(), bounds.T.tolist()


def analyze(split, stage, seeds):
    files = paths(split, stage, seeds)
    require_complete(files)
    guard = lock()
    if not t.cuda.is_available():
        raise SystemExit('CUDA required')
    sig = identity()
    split_hash = get(split)[1]
    count = 48 if split == 'dev' else 1024
    histories = {str(n):get(n)[1] for n in SIZES[:stage+1]}
    tokens = SIZES[stage]*len(LANGS)*WINDOW
    hits, info, by_lang = [], {}, []
    for seed in seeds:
        cells = []
        for arm in ARMS:
            r = orjson.loads(files[seed,arm].read_bytes())
            assert (r['seed'], r['arm'], r['tokens']) == (seed, arm, tokens)
            assert r['history'] == histories and r['version'] == sig
            scores = r['eval']
            assert scores['split_sha256'] == split_hash
            metrics = dict(scores['macro'], seconds=r['seconds'], tok_s=r['tok_s'])
            if split == 'test':
                assert scores['probes']['part'] == 'test'
                assert scores['probes']['sha256'] == sig['probe_inputs.json']
                metrics.update(scores['probes']['macro'])
            info[seed,arm] = metrics
            cell = []
            for lang in LANGS:
                z = scores['langs'][lang]
                assert len(z['records']) == count
                assert all(v[0] == WINDOW and 0 <= v[8] <= WINDOW-1 for v in z['records'])
                cell.append([v[8] for v in z['records']])
                by_lang.append([seed, arm, lang, z['top1'], z['top5'], z['top10'], z['nll'], z['bpb']])
            cells.append(cell)
        hits.append(cells)
    observed, intervals = paired(t.tensor(hits, device=D))
    keys = list(info[seeds[0],'ce'])
    stem = ROOT/f"analysis-{split}-{tokens}-{'-'.join(map(str,seeds))}"
    with open(str(stem)+'-locales.csv','w') as f:
        writer = csv.writer(f)
        writer.writerow(['seed','arm','locale','top1','top5','top10','nll','bpb'])
        writer.writerows(by_lang)
    with open(str(stem)+'-paired.csv','w') as f:
        writer = csv.writer(f)
        writer.writerow(['arm',*keys,'delta_pp','lower_adjusted','upper_adjusted',*[f'delta_{s}' for s in seeds]])
        for j, arm in enumerate(ARMS):
            for s, v in zip(seeds, observed):
                assert abs(v[j]-info[s,arm]['top1']) < 1e-7
            differences = [row[j]-row[0] for row in observed]
            interval = intervals[j-1] if j else [0,0]
            writer.writerow([arm,*[statistics.mean(info[s,arm][k] for s in seeds) for k in keys],
                             statistics.mean(differences),*interval,*differences])
    print(stem, 'paired and locale CSV written. Intervals condition on the listed seeds.')
    if split == 'dev' and len(seeds)==1:
        from diversity import inspect_predictions
        inspect_predictions(ROOT,seeds[0],tokens,sig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--split', choices=['dev','test'], default='dev')
    parser.add_argument('--stage', type=int, choices=range(8), default=5)
    parser.add_argument('--seed', type=int, choices=SEEDS, help='one complete exploratory development cohort only')
    opt = parser.parse_args()
    analyze(opt.split, opt.stage, [opt.seed] if opt.seed else SEEDS)
