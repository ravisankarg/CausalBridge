"""Subword ALM and CE. See docs/BASELINES.md for the exact upstream revision."""

import itertools
import re

import torch

from .model import DEVICE


def boundary_mask(tokenizer, size):
    # Tokenizers are SentencePiece variants. Preserve the leading metaspace on
    # internal tokens, including byte fallback and literal whitespace.
    specials = {i for i, t in tokenizer.get_added_tokens_decoder().items() if t.special}

    def starts(i):
        p = tokenizer.id_to_token(i)
        if not p:
            return False
        if re.fullmatch(r"<0x[0-9a-fA-F]{2}>", p):
            return int(p[3:5], 16) in (9, 10, 32)
        return i in specials or p.startswith(("▁", " ", "\t", "\n"))

    return torch.tensor(
        [starts(i) for i in range(size)], device=DEVICE, dtype=torch.bool
    )


def boundaries(s, t):
    """Decoded byte ends, including end of text. Index 0 is BOS for each model."""
    assert s[0] == t[0] == 0 and s[-1] == t[-1] > 0
    reverse = {b: i for i, b in enumerate(t) if b}
    pairs = [(i, reverse[b]) for i, b in enumerate(s) if b and b in reverse]
    assert pairs[-1] == (len(s) - 1, len(t) - 1)
    assert all(a[0] < b[0] and a[1] < b[1] for a, b in itertools.pairwise(pairs))
    return pairs


def statistics(logits, targets, mask):
    """Observed logp plus log mass starting the next pretoken at each state."""
    z = logits.float()
    norm = z.logsumexp(-1)
    path = (
        z[: len(targets)].gather(1, targets[:, None]).squeeze(1) - norm[: len(targets)]
    )
    space = z.masked_fill(~mask, -torch.inf).logsumexp(-1) - norm
    return path.clamp_max(0.0), space.clamp_max(0.0)


def merged_scores(path, space, ends, cut):
    # Prefix sums use endpoint state i for the probability AFTER i emitted tokens.
    # The final span is always retained, including a below-threshold tail.
    cumulative = path.cumsum(0)[ends - 1]
    edge = torch.where(cut, cumulative, 0.0)
    prev_idx = (
        torch.where(cut, torch.arange(len(ends), device=ends.device) + 1, 0)
        .cummax(0)
        .values
    )
    previous = torch.cat((edge.new_zeros(1), edge))[prev_idx[:-1]]
    return cumulative - torch.cat((edge.new_zeros(1), previous)) + space[ends]


def alm(student, teacher, pairs):
    sp, sw = student
    tp, tw = (v.detach() for v in teacher)
    i, j = pairs.T
    cut = tw[j].exp() > 0.1
    cut[-1] = True
    log_s = merged_scores(sp, sw, i, cut) / 100.0 - 1e-6
    log_t = merged_scores(tp, tw, j, cut) / 100.0 - 1e-6
    # Bernoulli cross entropy. Subtracting the teacher entropy gives KL
    # without changing any student gradient. expm1 is stable around zero.
    bce = -(log_t.exp() * log_s - torch.expm1(log_t) * torch.log(-torch.expm1(log_s)))
    return (bce * cut).sum() / cut.sum(), cut.sum()


def balance(ce, kd, params):
    params = tuple(params)

    def norm(loss):
        grad = torch.autograd.grad(loss, params, retain_graph=True)
        return torch.linalg.vector_norm(
            torch.stack([g.detach().float().norm() for g in grad])
        )

    nc, nk = norm(ce), norm(kd)
    inv = 1 / (torch.stack([nc, nk]) + 1e-8)
    weights = inv / inv.sum()
    return weights[0] * ce + weights[1] * kd, nc, nk, weights[1]
