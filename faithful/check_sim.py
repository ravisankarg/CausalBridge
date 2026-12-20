"""Algorithm-1 oracles, comparison with pinned SimCT, then real rollout/backprop."""

import json
from types import SimpleNamespace

import torch

from bridge.data import Corpus
from bridge.engine import Engine, amp, exclusive, ids
from campaign.plan import ROOT

from . import simct as sc
from .common import OUT, load, now, report, setup, teacher
from .reference import SIM, kernels


def fixtures():
    torch.cuda.manual_seed(91)
    ref = kernels(
        SIM,
        ["_build_virtual_vocab_logits", "_compute_segment_teacher_Z"],
        "SpanCrossTokenizerKD",
    )
    close = torch.testing.assert_close
    assert sc.units(
        [b"a", b"b", b"ab", b"c"],
        [b"ab", b"a", b"b", b"c"],
        [1, 2, 3, 4],
        [7, 8, 9, 0],
        {b"c"},
    ) == [([1, 2], [7])]
    assert sc.units([b"x" * 12], [b"x"] * 12, [5], [1] * 12, set()) == [([5], [1] * 12)]
    # Mask boundary and gradients. The exact half is a single candidate here.
    probs = torch.tensor([[0.49], [0.5], [0.51]], device="cuda")
    s = torch.randn(3, 1, device="cuda")
    assert sc.reverse(s, probs.log(), True)[1].tolist() == [False, True, True]
    s = torch.randn(3, 2, device="cuda", requires_grad=True)
    p = torch.tensor([[0.2, 0.1], [0.3, 0.4], [0.05, 0.04]], device="cuda")
    r, mask, _ = sc.reverse(s, p.log(), True)
    assert mask.tolist() == [False, True, False] and not r[~mask].any()
    assert not torch.autograd.grad(r.sum(), s)[0][~mask].any()
    assert sc.reverse(s, p.log(), False)[1].all()
    a, b = ids([0, 3]), ids([1, 2])
    ctx = SimpleNamespace(
        student_overlap_token_ids=a, teacher_overlap_token_ids=b, _span_debug_count=1
    )
    s = torch.randn(4, 7, device="cuda", requires_grad=True)
    t = torch.randn(4, 8, device="cuda")
    seg = [(i, i + 1, i, i + 1) for i in range(4)]
    sr, tr = ref["_build_virtual_vocab_logits"](ctx, seg, s, t, [0] * 4, [1] * 4)
    close(sr.softmax(-1), s.log_softmax(-1)[:, a].softmax(-1))
    close(tr.softmax(-1), t.log_softmax(-1)[:, b].softmax(-1))
    close(
        ref["_compute_segment_teacher_Z"](ctx, seg, t, [1] * 4),
        t.softmax(-1)[:, b].sum(1),
    )
    seg = [(0, 2, 0, 2), (2, 4, 2, 4)]
    ss, tt = ref["_build_virtual_vocab_logits"](
        ctx, seg, s, t, [4, 5, 6, 1], [3, 4, 5, 6]
    )
    assert ss[0, -1] < -1e8 and tt[1, -2] < -1e8
    # Independent enumerations of two hypothetical multi-token continuations
    # at both prefixes, including gradients through every conditional branch.
    tails = torch.randn(2, 2, 7, device="cuda", requires_grad=True)
    cand = [[4, 5], [6, 1]]
    v = sc.score_table(
        s[:2].log_softmax(-1),
        cand,
        a,
        lambda u: tails[cand.index(u)].log_softmax(-1)[:, u[1]],
    )
    expected = []
    for i in range(2):
        q = s[i].softmax(-1)
        values = [q[0], q[3]]
        for j, (one, two) in enumerate(cand):
            values.append((q[one] * tails[j, i].softmax(-1)[two]).sqrt())
        row = torch.stack(values)
        expected.append(row / row.sum())
    q = torch.stack(expected)
    close(q, v.softmax(-1))
    assert q[0, -1] > 0
    target = t[:2, :4].log_softmax(-1)
    r, mask, _ = sc.reverse(v, target, True)
    oracle = (q * (q / target.exp()).log()).sum(-1)
    close(r, oracle)
    close(
        torch.autograd.grad(r.sum(), (s, tails)),
        torch.autograd.grad(oracle.sum(), (s, tails)),
    )
    return float(q[0, -1].detach())


def real():
    c = Corpus(101)
    e = Engine(c, "ce")
    e.teacher = teacher()
    path = ROOT / "101-lora-ce-2501120.pt"
    e.student.load_state_dict(load(path)["model"])
    shared = sc.overlap(c)
    x, _, _, _ = sc.prompt(c, c.train[0])
    prompts = [x, x[:-2]]
    # Check the entire vocabulary and the actual Gemma head, including softcap.
    with torch.no_grad(), amp():
        t = e.teacher(ids(x)[None], use_cache=False).logits[0, -1].float()
        base = e.student.words.logits(e.student(ids(x))[-1:])[0].float()
    with torch.no_grad():
        bt = sc.next_logits(e.teacher, prompts, False)[0, 0]
        bs = sc.next_logits(e.student, prompts, True)[0, 0]
        pad, end = sc.padded(prompts)
        with amp():
            actual = e.teacher(pad, use_cache=False).logits[0, end[0]].float()
        torch.testing.assert_close(bt, actual, atol=0.0, rtol=0.0)
        # BF16 attention reduction depends on batch shape. Quantify this
        # separately from same-shape head parity, with a distribution check.
        tv = (bt.softmax(-1) - t.softmax(-1)).abs().sum() * 0.5
        print("batched v serial Gemma TV", float(tv))
        assert tv < 0.05 and bt.argmax() == t.argmax()
        torch.testing.assert_close(bs, base, atol=0.16, rtol=0.02)
    # Compare prefix-batched student with a serial reference in FP32.
    serial = torch.stack([e.student(ids(h))[-1] for h in prompts])
    pad, end = sc.padded(prompts)
    batched = sc.batch_body(e.student, pad)[ids([0, 1]), end]
    torch.testing.assert_close(batched, serial, atol=3e-5, rtol=2e-5)
    param = e.student.blocks[-1].out.weight
    torch.testing.assert_close(
        torch.autograd.grad(batched.sum(), param)[0],
        torch.autograd.grad(serial.sum(), param)[0],
        atol=3e-5,
        rtol=3e-5,
    )
    del serial, batched
    rows = []
    for rec in c.train[:10]:
        x, *_ = sc.prompt(c, rec)
        y = sc.rollout(e.student, x)
        for sim in [False, True]:
            loss, stats = sc.objective(e, shared, x, y, sim)
            loss.backward()
            assert torch.isfinite(loss) and all(
                p.grad is None for p in e.teacher.parameters()
            )
            norm = param.grad.norm()
            if stats[1] > 0:
                assert torch.isfinite(norm) and norm > 0
            rows.append(stats)
            e.student.zero_grad(set_to_none=True)
    counts = torch.stack(rows)[1::2].sum(0)
    assert counts[5] > 0 and counts[7] > 0
    return {
        "overlap": len(shared.s),
        "prefixes": int(counts[4]),
        "unmasked": int(counts[1]),
        "units": int(counts[5]),
        "noncanonical": int(counts[6]),
        "multi_teacher": int(counts[7]),
        "multi_student": int(counts[8]),
        "max_bf16_student_error": float((bs - base).abs().max()),
        "max_bf16_teacher_error": float((bt - t).abs().max()),
        "teacher_tv": float(tv),
        "peak": torch.cuda.max_memory_allocated(),
    }


if __name__ == "__main__":
    with exclusive():
        setup()
        gap = fixtures()
        print("fixtures passed", gap)
        value = dict(at=now(), missing_candidate_probability=gap, **real())
        print(json.dumps(value))
        report(OUT / "checks-sim.json", value)
