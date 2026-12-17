"""CUDA parity checks before the two independent ULD runs."""

import gc
import itertools
import tempfile
from pathlib import Path

import torch
from torch.nn import functional as F

from bridge.checks import snapshot_values
from bridge.data import SW, Corpus
from bridge.engine import SEED, amp, exclusive, ids, optimizer, step
from bridge.model import DEVICE, Decoder, table

from .loss import METHODS, ULD, ce_terms, positions, rank_l1


def toy():
    # For distinct scores use exhaustive assignments instead of sorting.
    # Check both padding directions and the zero gradient at equality.
    for a, b in (
        ([1.0, -2.0, 0.5], [0.3, -0.2, 1.0, -0.7]),
        ([0.3, -0.2, 1.0, -0.7], [1.0, -2.0, 0.5]),
    ):
        s = torch.tensor([a], device=DEVICE, requires_grad=True)
        t = torch.tensor([b], device=DEVICE, requires_grad=True)
        result = rank_l1(s, t).sum()
        n = max(len(a), len(b))
        p = F.pad(s.double().softmax(-1), (0, n - len(a)))
        q = F.pad(t.detach().double().softmax(-1), (0, n - len(b)))
        ref = torch.stack(
            [(p - q[:, perm]).abs().sum() for perm in itertools.permutations(range(n))]
        ).min()
        gs, gt = torch.autograd.grad(result, (s, t), allow_unused=True)
        assert gt is None
        torch.testing.assert_close(result, ref.float(), atol=2e-7, rtol=1e-5)
        torch.testing.assert_close(
            gs, torch.autograd.grad(ref, s)[0], atol=2e-7, rtol=1e-5
        )
        assert rank_l1(s, s).item() == 0
        torch.testing.assert_close(result, rank_l1(s.flip(-1), t).sum())
    ends = [(1, 2), (3, 3), (5, 4)]
    assert positions(METHODS[0], 5, 4, ends) == (4, [(0, 0), (1, 1), (2, 2), (3, 3)])
    assert positions(METHODS[1], 5, 4, ends) == (5, [(0, 0), (1, 2), (3, 3)])
    print(
        "PASS exhaustive assignments, probability gradient, permutation, support padding and both index rules"
    )


def equal(left, right, exact=True):
    for a, b in zip(left, right, strict=True):
        tol = 0 if exact else 1e-5
        torch.testing.assert_close(a, b, atol=tol, rtol=tol)


def check(e, method, rec):
    def reset():
        e.student = Decoder(e.e, SEED)
        e.opt = optimizer(e.student)
        e.method = method

    x, y, ends = e.corpus.example(rec)
    n, pairs = positions(method, len(x) - 1, len(y) - 1, ends)
    reset()
    ix = ids(x)
    with amp():
        logits = e.student.words.logits(e.student(ix))
    ref = ce_terms(logits, ix[1:])[:n].mean()
    torch.testing.assert_close(ref, F.cross_entropy(logits[:n].float(), ix[1 : n + 1]))
    ref.backward()
    grads = [p.grad.detach().clone() for p in e.student.parameters()]
    step(e.student, e.opt, 1)
    goal = snapshot_values(e.student, e.opt)
    del logits
    reset()
    got, raw = e.loss(rec, coefficient=0.0)
    assert raw[3].item() == n and raw[4].item() == len(pairs)
    equal([ref.detach()], [got.detach()])
    got.backward()
    equal(grads, [p.grad for p in e.student.parameters()])
    del grads
    step(e.student, e.opt, 1)
    equal(goal, snapshot_values(e.student, e.opt))
    del goal
    print(method, "PASS lambda=0 vs corresponding CE loss, gradients and Adam states")

    reset()

    def advance(k):
        loss, stats = e.loss(rec)
        assert 0 < stats[1].item() <= 2.00001
        torch.testing.assert_close(loss.detach(), stats[0] + 1.5 * stats[1])
        loss.backward()
        step(e.student, e.opt, k)
        return stats

    advance(1)
    with tempfile.TemporaryDirectory(dir="local-runs") as d:
        file = Path(d) / "check.pt"
        assert "words.base" not in e.student.state_dict()
        torch.save((e.student.state_dict(), e.opt.state_dict()), file)
        a = advance(2)
        expected = snapshot_values(e.student, e.opt)
        reset()
        state = torch.load(file, weights_only=True, map_location=DEVICE)
        e.student.load_state_dict(state[0])
        e.opt.load_state_dict(state[1])
        del state
        b = advance(2)
        equal([a], [b], exact=False)
        equal(expected, snapshot_values(e.student, e.opt), exact=False)
    assert e.e.grad is None and torch.equal(e.e, table(SW))
    assert all(p.grad is None for p in e.teacher.parameters())
    print(method, "PASS nonzero ULD checkpoint replay and frozen parameters")


if __name__ == "__main__":
    with exclusive():
        toy()
        engine = ULD(Corpus(SEED), METHODS[0])
        rec = next(r for r in engine.corpus.train if len(engine.corpus.row(r)[1]) < 129)
        for method in METHODS:
            check(engine, method, rec)
            gc.collect()
