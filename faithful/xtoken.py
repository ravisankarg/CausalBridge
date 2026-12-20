"""X-Token v2 algorithms 1/2. All probability operations run on CUDA."""

import re
from collections import defaultdict

import torch
from torch.nn import functional as F

from bridge.engine import amp, ids

from .alignment import align

EPS = 1e-10
SPECIAL = {0: 2, 1: 0, 2: 1, 3: 3}  # bos, pad, eos, unk


def canonical(piece):
    if re.fullmatch(r"<0x[0-9a-fA-F]{2}>", piece):
        return bytes([int(piece[3:5], 16)])
    return (
        piece.replace("▁", " ")
        .replace("Ġ", " ")
        .replace("Ċ", "\n")
        .replace("\\n", "\n")
        .encode()
    )


def decompose(seq):
    # Algorithm 2 line 11 assigns (not +=). Last repeated occurrence wins.
    last = {t: i for i, t in enumerate(seq)}
    return sorted(last.items(), key=lambda x: x[1])[:4]


def mapping(st, tt):
    targets = defaultdict(list)
    for i in range(tt.get_vocab_size(with_added_tokens=False)):
        if i not in SPECIAL.values():
            targets[canonical(tt.id_to_token(i))].append(i)
    rows, powers, exact = [], [], 0
    for s in range(st.get_vocab_size()):
        p = st.id_to_token(s)
        candidates = [SPECIAL[s]] if s in SPECIAL else targets.get(canonical(p), [])
        if candidates:
            exact += 1
            row = [(t, 0) for t in candidates[:4]]
        else:
            row = decompose(
                tt.encode(p.replace("▁", " "), add_special_tokens=False).ids
            )
        if not row:
            raise ValueError(f"empty row {s}")
        rows.append([t for t, _ in row] + [-1] * (4 - len(row)))
        powers.append([i for _, i in row] + [0] * (4 - len(row)))
    exponent = ids(powers).float()
    init = torch.log(exponent.new_tensor(0.9)) + exponent * torch.log(
        exponent.new_tensor(0.1)
    )
    return ids(rows), init, exact


def weights(dest, logits):
    return logits.masked_fill(dest < 0, -torch.inf).softmax(-1)


def common(dest, w, nt):
    # Max-weight collision resolution, deterministic low student id for ties.
    v, choice = w.max(1)
    t = dest.gather(1, choice[:, None]).flatten()
    best = v.new_zeros(nt).scatter_reduce_(0, t, v, "amax")
    s = torch.arange(len(t), device=t.device)
    winners = t.new_full((nt,), len(t)).scatter_reduce_(
        0, t, torch.where(v == best[t], s, len(t)), "amin"
    )
    tid = torch.where(winners < len(t))[0]
    sid = winners[tid]
    uncommon = torch.ones_like(s, dtype=torch.bool)
    uncommon[sid] = False
    return sid, tid, torch.where(uncommon)[0], torch.where(winners == len(t))[0]


def support(t, k=8192):
    return t.amax(0).topk(min(k, t.shape[1])).indices.sort().values


def edges(dest, w, keep, nt):
    index = keep.new_full((nt + 1,), -1)
    index[keep] = torch.arange(len(keep), device=keep.device)
    local = index[dest]
    s, col = torch.where(local >= 0)
    return s, local[s, col], w[s, col]


def project(p, edge, k):
    s, t, w = edge
    values = p.index_select(1, s) * w
    out = p.new_zeros((len(p), k)).scatter_add_(1, t.expand_as(values), values)
    return out / (out.sum(1, keepdim=True) + EPS)


def merge(z, intervals):
    # Product of per-candidate probabilities along observed prefixes. Softmax
    # cancels the sum of the original position-specific log-normalizers.
    groups = [0] * len(z)
    for i, (lo, hi) in enumerate(intervals, 1):
        groups[lo:hi] = [i] * (hi - lo)
    return F.one_hot(ids(groups), len(intervals) + 1)[:, 1:].T.float() @ z.float()


def hybrid(s, t, partition):
    si, ti, su, tu = partition
    sl, tl = s.log_softmax(-1), t.log_softmax(-1)
    common_t = tl.index_select(1, ti)
    kl = (common_t.exp() * (common_t - sl.index_select(1, si))).sum(-1)
    a = sl.index_select(1, su).exp().sort(descending=True).values
    b = tl.index_select(1, tu).exp().sort(descending=True).values
    n = max(a.size(1), b.size(1))
    return kl + (F.pad(a, (0, n - a.size(1))) - F.pad(b, (0, n - b.size(1)))).abs().sum(
        -1
    )


def distill(z, t, spans, dest, w, partition=None, k=8192, tile=32):
    keep = support(t, k)
    if partition is None:
        edge = edges(dest, w, keep, t.shape[1])
    sm = merge(z, [(i, j) for i, j, _, _ in spans])
    tm = merge(t, [p[2:] for p in spans])
    losses, unreachable = [], []
    for s, b in zip(sm.split(tile), tm.split(tile)):
        if partition is not None:
            losses.append(hybrid(s, b, partition))
        else:
            a = b.index_select(1, keep).log_softmax(-1)
            q = project(s.softmax(-1), edge, len(keep))
            losses.append((a.exp() * (a - (q + EPS).log())).sum(-1))
            unreachable.append((a.exp() * (q.detach() == 0)).sum(-1))
    mass = torch.cat(unreachable).mean() if unreachable else z.new_zeros(())
    return torch.cat(losses).mean(), mass


def scaled(ce, kd):
    gamma = (ce / kd).detach()
    return ce + gamma * kd, gamma


def loss(e, rec, dest, learn, partition=None, audit=False):
    x, y, *_ = e.corpus.row(rec)
    spans, rejected = align(e.corpus, x[1:], y[1:], audit)
    x = ids(x)
    with torch.no_grad(), amp():
        t = e.teacher(ids(y[:-1])[None], use_cache=False).logits[0]
    with amp():
        z = e.student.words.logits(e.student(x))[:-1]
    z = z.float()
    ce = (z.logsumexp(-1) - z.gather(1, x[1:, None]).flatten()).clamp_min(0).mean()
    kd, miss = distill(z, t, spans, dest, weights(dest, learn), partition)
    total, g = scaled(ce, kd)
    if not torch.isfinite(total) or kd <= 0:
        raise FloatingPointError("invalid dynamic scaling")
    stats = [
        ce,
        kd,
        g,
        miss,
        ids([len(spans), sum(j - i for i, j, _, _ in spans), rejected]).float(),
    ]
    return total, torch.cat([x.detach().reshape(-1) for x in stats])
