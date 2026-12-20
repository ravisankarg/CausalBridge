"""SimCT v5 Algorithm 1, using all unique units at every generated prefix."""

from dataclasses import dataclass

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from bridge.engine import amp, ids
from bridge.model import HEADS, D, rotate

from .alignment import decode, pieces

LIMIT = 16


@dataclass
class Shared:
    s: torch.Tensor
    t: torch.Tensor
    surfaces: set


def overlap(c):
    def vocab(tok):
        # Stable ordering even if a tokenizer has two equivalent aliases.
        return {
            k.replace("Ġ", "▁"): v
            for k, v in sorted(tok.get_vocab().items(), key=lambda pair: pair[1])
        }

    s, t = vocab(c.st), vocab(c.tt)
    # Student EOS also matches Gemma literal </s> (212). Pair its role only once.
    keys = sorted(k for k in s.keys() & t.keys() if s[k] != 2 and t[k] != 1)
    a, b = [s[k] for k in keys], [t[k] for k in keys]
    if 2 not in a or 1 not in b:
        a.append(2)
        b.append(1)
    assert len(set(a)) == len(set(b)) == len(a)
    assert max(b) < 262144 and max(a) < 250002
    return Shared(ids(a), ids(b), {k.replace("▁", " ").encode() for k in keys})


def units(a, b, sa, tb, shared):
    """Greedy shortest synchronized *byte* spans. Keep both original ID paths."""
    i = j = 0
    found = {}
    while i < len(a) and j < len(b):
        u, v = i, j
        x, y = a[i], b[j]
        i += 1
        j += 1
        while len(x) != len(y):
            if len(x) < len(y):
                x += a[i]
                i += 1
            else:
                y += b[j]
                j += 1
        if x != y or not x:
            raise ValueError("unequal or empty MAU")
        if x not in shared:
            found.setdefault(x, (sa[u:i], tb[v:j]))
    if i != len(a) or j != len(b):
        raise ValueError("unaligned tail")
    return list(found.values())


def prompt(c, rec):
    x, _, _, text, lang, _ = c.row(rec)
    for n in range(24, 1, -1):
        p = decode(c.st, x[1 : n + 1])
        if (
            text.startswith(p)
            and not p.endswith(" ")
            and c.st.encode(p, add_special_tokens=False).ids == x[1 : n + 1]
        ):
            return x[: n + 1], p, text[len(p) :], lang
    raise ValueError("missing prompt")


def paths(c, x, y, shared):
    # A draw supplies the actual student tokenization, even if it is noncanonical.
    # Keep any sampled EOS as a prediction position, not a literal string.
    suffix = y[:-1] if y[-1] == 2 else y
    p = decode(c.st, x[1:])
    emitted = pieces(c.st, x[1:] + suffix, True)[len(x) - 1 :]
    text = b"".join(emitted).decode()
    assert decode(c.st, x[1:] + suffix) == p + text
    ty = c.tt.encode(text, add_special_tokens=False).ids
    assert decode(c.tt, ty) == text
    candidates = units(emitted, pieces(c.tt, ty), suffix, ty, shared.surfaces)
    sp, tp = [], []
    for i in range(len(y)):
        stream = x + y[:i]
        current = decode(c.st, stream[1:])
        assert current == p + b"".join(emitted[:i]).decode()
        ht = c.tt.encode(current, add_special_tokens=False).ids
        assert decode(c.tt, ht) == current
        sp.append(stream)
        tp.append([2] + ht)
    return (
        sp,
        tp,
        candidates,
        int(c.st.encode(p + text, add_special_tokens=False).ids != x[1:] + suffix),
    )


def padded(seqs):
    width = max(map(len, seqs))
    return ids([s + [0] * (width - len(s)) for s in seqs]), ids(
        [len(s) - 1 for s in seqs]
    )


def batch_body(m, x):
    # Same decoder as bridge.model, with a leading batch dimension. All pad
    # tokens are on the right, after every hidden state read by the loss.
    b, n = x.shape
    assert n <= len(m.c)
    h = m.words.lookup(x)
    dtype = torch.bfloat16 if torch.is_autocast_enabled("cuda") else h.dtype
    c, s = m.c[:n].to(dtype), m.s[:n].to(dtype)
    for block in m.blocks:
        q, k, v = (
            block.qkv(block.norm(h))
            .view(b, n, 3, HEADS, -1)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        a = F.scaled_dot_product_attention(
            rotate(q, c, s), rotate(k, c, s), v, is_causal=True
        )
        h = h + block.out(a.transpose(1, 2).reshape(b, n, D))
        h = h + block.ff(h)
    return m.norm(h)


def next_logits(m, seqs, student, steps=1):
    x, end = padded(seqs)
    with amp():
        h = (
            batch_body(m, x)
            if student
            else m.model(x, use_cache=False).last_hidden_state
        )
        last = end[:, None] + torch.arange(1 - steps, 1, device=x.device)
        h = h[torch.arange(len(x), device=x.device)[:, None], last]
        z = m.words.logits(h) if student else m.lm_head(h)
        if not student and getattr(m.config, "final_logit_softcapping", None):
            cap = m.config.final_logit_softcapping
            z = (z / cap).tanh() * cap
    return z.float()


def draw(z):
    prob, index = (z.float() / 0.6).softmax(-1).sort(-1, descending=True)
    kept = prob.masked_fill(prob.cumsum(-1) - prob >= 0.95, 0.0)
    return index.gather(-1, torch.multinomial(kept, 1))


@torch.no_grad()
def rollout(m, x):
    seq = ids(x)
    for _ in range(LIMIT):
        with amp():
            z = m.words.logits(m(seq)[-1:])
        token = draw(z).flatten()
        seq = torch.cat((seq, token))
        if int(token) == 2:
            break
    return seq[len(x) :].tolist()


def score_table(first, cands, over, tail):
    # first is the complete normalized next-token table, including probabilities
    # outside the candidate space. The tails must be conditioned on each unit.
    cols = [first.index_select(1, over)]
    for u in cands:
        row = first[:, u[0]]
        if len(u) > 1:
            row = (row + tail(u)) / len(u)
        cols.append(row[:, None])
    return torch.cat(cols, dim=-1)


def scores(m, prefixes, cands, over, student):
    first = next_logits(m, prefixes, student)[:, 0].log_softmax(-1)

    def tail(u):
        steps = len(u) - 1

        def calculate(dummy):
            values = []
            per = max(1, 32 // steps)
            for i in range(0, len(prefixes), per):
                seqs = [h + u[:-1] for h in prefixes[i : i + per]]
                logp = next_logits(m, seqs, student, steps).log_softmax(-1)
                values.append(
                    logp.gather(
                        2, ids(u[1:])[None, :, None].expand(len(seqs), -1, 1)
                    ).sum((1, 2))
                )
            return torch.cat(values)

        if student and torch.is_grad_enabled():
            return checkpoint(calculate, first, use_reentrant=False)
        return calculate(first)

    table = score_table(first, cands, over, tail)
    if student:
        return table
    # Appendix H.1 counts distinct original teacher IDs, once each (all factors).
    coverage = (
        over
        if not cands
        else torch.unique(torch.cat((over, ids([j for u in cands for j in u]))))
    )
    return table, first.index_select(1, coverage).exp().sum(-1)


def reverse(student, teacher, masked):
    t = teacher.detach()
    z = t.exp().sum(-1)
    mask = z >= 0.5 if masked else torch.ones_like(z, dtype=torch.bool)
    logq = student.log_softmax(-1)
    rkl = (logq.exp() * (logq - t.log_softmax(-1))).sum(-1)
    return torch.where(mask, rkl, 0.0), mask, z


def objective(e, shared, x, y, sim):
    sp, tp, all_units, noncanonical = paths(e.corpus, x, y, shared)
    chosen = all_units if sim else []
    with torch.no_grad():
        target, coverage = scores(
            e.teacher, tp, [b for a, b in chosen], shared.t, False
        )
    student = scores(e.student, sp, [a for a, b in chosen], shared.s, True)
    losses, kept, z = reverse(student, target, sim)
    stats = torch.stack(
        (
            losses.detach().sum(),
            kept.sum(),
            z.sum(),
            coverage.sum(),
            *ids(
                [
                    len(y),
                    len(chosen),
                    noncanonical,
                    sum(len(b) > 1 for a, b in chosen),
                    sum(len(a) > 1 for a, b in chosen),
                ]
            ).unbind(),
        )
    )
    return losses.sum(), stats
