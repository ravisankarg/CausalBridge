"""Reference kernels and independent small dense value/gradient oracles."""

import json

import torch

from bridge.data import Corpus
from bridge.engine import exclusive, ids

from . import xtoken as x
from .alignment import align, dp
from .common import OUT, guard, now, report, setup
from .reference import NEMO, kernels


def check():
    torch.cuda.manual_seed(20261219)
    ref = kernels(
        NEMO,
        [
            "Fp32SparseMM",
            "select_teacher_topk_indices",
            "chunk_log_prob_sums",
            "slice_sparse_projection_cols",
            "project_student_to_teacher_vocab",
        ],
    )
    assert dp([b"a", b"bc", b"d", b"e"], [b"a", b"b", b"c", b"de"]) == (
        [(0, 1, 0, 1), (1, 2, 1, 3), (2, 4, 3, 4)],
        0,
        6,
    )
    assert dp([b"a"], [b"BOS", b"a"])[2] == 1
    assert dp([b"a"], [b"b"]) == ([], 1, -2)
    assert x.decompose([2, 5, 3, 4, 0, 2]) == [(5, 1), (3, 2), (4, 3), (0, 4)]
    assert x.canonical("▁A") == x.canonical("ĠA") == b" A"
    assert x.canonical("<0x0A>") == x.canonical(r"\n") == x.canonical("Ċ") == b"\n"
    s = torch.randn(5, 5, device="cuda", requires_grad=True)
    t = torch.randn(5, 7, device="cuda")
    d = ids([[0, -1], [1, 0], [2, -1], [2, -1], [3, 1]])
    l = torch.randn(5, 2, device="cuda", requires_grad=True)
    w = x.weights(d, l)
    a = [(0, 1, 0, 2), (1, 4, 2, 3), (4, 5, 3, 5)]
    keep = x.support(t, 6)
    close = torch.testing.assert_close
    close(keep, ref["select_teacher_topk_indices"](t[None], 6))
    raw = ref["chunk_log_prob_sums"](s[None], ids([[0, 1, 1, 1, 2]]), 3)[0][0]
    close(raw, x.merge(s, [p[:2] for p in a]))
    dense = s.new_zeros((5, 7)).scatter_add(1, d.clamp_min(0), w)
    sliced = ref["slice_sparse_projection_cols"](
        dense.detach().to_sparse().coalesce(), keep
    )
    upstream = ref["project_student_to_teacher_vocab"](s.softmax(-1)[None], sliced)[0]
    q0 = upstream / (upstream.sum(1, keepdim=True) + x.EPS)
    q = x.project(s.softmax(-1), x.edges(d, w, keep, 7), 6)
    close(q0, q)
    grad = lambda y, p: torch.autograd.grad(y, p, retain_graph=True)
    close(grad(q0.square().sum(), s), grad(q.square().sum(), s))

    def brute(z, i, j):
        p = z[i:j].softmax(-1).prod(0)
        return p / p.sum()

    gold = []
    hgold = []
    part = x.common(d, w, 7)
    si, ti, su, tu = part
    assert 2 in si.tolist() and 3 not in si.tolist()
    for i, j, u, v in a:
        ps, pt = brute(s, i, j), brute(t, u, v)
        ps0, pt0 = (ps @ dense)[keep], pt[keep]
        proj = ps0 / (ps0.sum() + x.EPS)
        target = pt0 / pt0.sum()
        gold.append((target * (target.log() - (proj + x.EPS).log())).sum())
        tail = ps[su].sort().values
        other = pt[tu].sort().values
        overlap = (pt[ti] * torch.log(pt[ti] / ps[si])).sum()
        hgold.append(
            overlap
            + (torch.cat([tail.new_zeros(len(other) - len(tail)), tail]) - other)
            .abs()
            .sum()
        )
    expect = torch.stack(gold).mean()
    for tile in [1, 2, 32]:
        got, missing = x.distill(s, t, a, d, w, k=6, tile=tile)
        assert missing > 0
        close(expect, got)
        close(grad(expect, (s, l)), grad(got, (s, l)))
    h = x.distill(s, t, a, d, w, part)[0]
    he = torch.stack(hgold).mean()
    close(h, he)
    close(grad(h, s), grad(he, s))
    ce = s.square().sum()
    total, scale = x.scaled(ce, got)
    assert not scale.requires_grad
    close(grad(total, s)[0], grad(ce, s)[0] + scale * grad(got, s)[0])
    # Show why the published and released multi-token merges must be separated.
    release_teacher = t[:2, keep].log_softmax(-1).mean(0).exp().sum()
    assert release_teacher < 1
    c = Corpus(101)
    d, l, exact = x.mapping(c.st, c.tt)
    w = x.weights(d, l)
    close(w.sum(1), torch.ones(len(d), device="cuda"))
    assert d[:4, 0].tolist() == [2, 0, 1, 3]
    assert int(d.max()) < 262144
    chosen = x.common(d, w, 262144)[0]
    categories = {}
    for label, rule in [
        ("digit1", r"[0-9]"),
        ("digit2", r"[0-9]{2}"),
        ("digit3", r"[0-9]{3}"),
        ("punct", r"[!-\/:-@\[-`{-~]+"),
    ]:
        group = ids(
            [
                i
                for i in range(len(d))
                if x.re.fullmatch(rule, c.st.id_to_token(i).lstrip("▁"))
            ]
        )
        categories[label] = [int(torch.isin(group, chosen).sum()), len(group)]
    count = reject = 0
    for rows in c.dev.values():
        guard()
        for rec in rows:
            s, t, *_ = c.row(rec)
            chunks, bad = align(c, s[1:], t[1:], True)
            count += len(chunks)
            reject += bad
    details = {
        "at": now(),
        "nemo_primitives": "passed",
        "dense_loss_and_gradients": "passed",
        "example_nemo_teacher_mass": float(release_teacher),
        "exact": exact,
        "common": len(chosen),
        "mapped": int((w.sum(1) > 0).sum()),
        "multiple": int((d[:, 1] >= 0).sum()),
        "category_common_total": categories,
        "dev_prefix_verified": count,
        "dev_rejected": reject,
    }
    print(json.dumps(details))
    report(OUT / "checks-x.json", details)


if __name__ == "__main__":
    with exclusive():
        setup()
        check()
