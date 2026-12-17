"""Independent small CUDA references, then reversible full-shape gradient/Adam checks."""

import gc
import tempfile
from pathlib import Path

import torch
from torch.nn import functional as F

from .data import SW, Corpus
from .engine import SEED, Engine, amp, exclusive, ids, optimizer, step
from .model import DEVICE, Decoder, Tied, table
from .objectives import alm, balance, boundaries, statistics


def compare(a, b, tolerance=2e-6):
    torch.testing.assert_close(a, b, atol=tolerance, rtol=tolerance)


def small():
    torch.cuda.manual_seed(101)

    def rand(*shape):
        return torch.randn(shape, device=DEVICE)

    # Independent full-matrix route used only for this 23-row reference.
    emb = Tied(rand(23, 6), 3)
    idx = ids([1, 2, 3, 7, 2, 4])
    for i in range(2):
        if i:
            with torch.no_grad():
                emb.a.normal_(std=0.1)
        w = emb.base + emb.a @ emb.b
        z = emb.logits(emb.lookup(idx))
        ref = w[idx] @ w.T
        compare(z, ref, 1e-5)
        params = tuple(emb.parameters())

        def grad(logits, params=params):
            return torch.autograd.grad(F.cross_entropy(logits[:-1], idx[1:]), params)

        for a, b in zip(grad(z), grad(ref)):
            compare(a, b, 1e-5)
    # Cross-tokenizer synthetic spans including a partial UTF-8 boundary,
    # one-to-many, many-to-one, low-boundary-probability merges and tail.
    assert boundaries([0, 1, 2, 4, 8], [0, 2, None, 4, 5, 8]) == [
        (2, 1),
        (3, 3),
        (4, 5),
    ]
    x = rand(7, 13).requires_grad_()
    y = rand(8, 17).requires_grad_()
    with torch.no_grad():
        y[:, 0] = -16.0
        y[3, 0] = 12.0
        y[4, 0] = 12.0
    s = ids([4, 2, 3, 1, 5, 7])
    t = ids([6, 8, 2, 5, 3, 7, 4])
    p = statistics(x, s, torch.arange(13, device=DEVICE) == 0)
    q = statistics(y, t, torch.arange(17, device=DEVICE) == 0)
    loss, n = alm(p, q, ids([(1, 2), (3, 3), (4, 4), (6, 7)]))
    assert n.item() == 3

    def scores(z, labs, spans):
        probs = z.double().softmax(-1)
        vals = []
        for a, b in spans:
            prob = (
                torch.stack([probs[k, labs[k]] for k in range(a, b)]).prod()
                * probs[b, 0]
            )
            vals.append((prob.log() / 100 - 1e-6).exp())
        return torch.stack(vals)

    truth = scores(y.detach(), t, [(0, 3), (3, 4), (4, 7)])
    pred = scores(x, s, [(0, 3), (3, 4), (4, 6)])
    ref = F.binary_cross_entropy(pred, truth)
    compare(loss, ref.float())
    g = torch.autograd.grad(loss, (x, y), allow_unused=True, retain_graph=True)
    assert g[1] is None
    compare(g[0], torch.autograd.grad(ref, x)[0], 2e-7)
    ce = F.cross_entropy(x[:-1], s)
    compare(-p[0].mean(), ce)
    tiled = (
        sum(
            F.cross_entropy(x[i : i + 2], s[i : i + 2], reduction="sum")
            for i in range(0, 6, 2)
        )
        / 6
    )
    compare(ce, tiled)
    for v in (ce, tiled):
        compare(
            torch.autograd.grad(-p[0].mean(), x, retain_graph=True)[0],
            torch.autograd.grad(v, x, retain_graph=True)[0],
        )
    z = rand(3)
    z.requires_grad_(True)
    total, nc, nk, w = balance(z.sum(), (z * 4).sum(), [z])
    compare(w, nc / (nc + nk))
    compare(torch.autograd.grad(total, z)[0], torch.ones_like(z) * 1.6)
    print("PASS tied lookup/readout, CE, alignment, ALM value and gradients, GradMag")


def snapshot_values(model, opt):
    p = [t.detach().clone() for t in model.parameters()]
    m = [
        opt.state[t][key].detach().clone()
        for t in model.parameters()
        for key in ("exp_avg", "exp_avg_sq", "step")
    ]
    return p + m


def full():
    c = Corpus(SEED)
    e = Engine(c, "alm")
    assert "words.base" not in e.student.state_dict()
    assert e.e.data_ptr() == e.student.words.base.data_ptr()
    a = ids(c.row(c.train[0])[0])
    b = a.clone()
    b[60:] = 12
    with torch.no_grad(), amp():
        compare(e.student(a)[:60], e.student(b)[:60], 0)
    print("PASS suffix invariance")

    # Same architecture, inputs, seed and optimizer. Compare every parameter.
    def check_step(method):
        e.method = method
        e.student = Decoder(e.e, SEED)
        e.opt = optimizer(e.student)
        loss, _ = e.loss(c.train[0], zero_weight=True)
        loss.backward()
        grads = [p.grad.detach().clone() for p in e.student.parameters()]
        step(e.student, e.opt, 1)
        return [loss.detach()] + grads + snapshot_values(e.student, e.opt)

    expected = check_step("ce")
    actual = check_step("alm")
    for l, r in zip(expected, actual, strict=True):
        compare(l, r, 0)
    del expected, actual
    gc.collect()
    print("PASS zero-weight ALM == CE: loss, gradients, clipped update, Adam moments")

    # Nonzero KD. Do one step, save, replay a second step after restoring from disk.
    def next_update(rec, k):
        loss, stats = e.loss(rec)
        loss.backward()
        assert stats[2] > 0 and stats[3] > 0 and stats[4] > 0
        step(e.student, e.opt, k)
        return stats

    next_update(c.train[1], 2)
    with tempfile.TemporaryDirectory(dir="local-runs") as d:
        path = Path(d) / "temporary.pt"
        torch.save((e.student.state_dict(), e.opt.state_dict()), path)
        a = next_update(c.train[2], 3)
        expected = snapshot_values(e.student, e.opt)
        new = Decoder(e.e, SEED + 1)
        opt = optimizer(new)
        state = torch.load(path, weights_only=True, map_location=DEVICE)
        new.load_state_dict(state[0])
        opt.load_state_dict(state[1])
        del state
        e.student, e.opt = new, opt
        b = next_update(c.train[2], 3)
        compare(a, b, 1e-5)
        actual = snapshot_values(e.student, e.opt)
        for l, r in zip(expected, actual, strict=True):
            compare(l, r, 1e-5)
    assert e.e.grad is None and torch.equal(e.e, table(SW))
    assert all(p.grad is None for p in e.teacher.parameters())
    print("PASS nonzero ALM restart, unchanged full FP16 table, frozen teacher")


if __name__ == "__main__":
    with exclusive():
        small()
        full()
