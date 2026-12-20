"""Run the authors' eager RKL and segment builder. Compare gradients and coverage."""

import ast
import json
from types import SimpleNamespace as NS

import torch

from bridge.data import Corpus, sha
from bridge.engine import Engine, amp, exclusive, ids

from .alignment import decode
from .common import OUT, load, now, report, setup, teacher
from .reference import SIM, SOURCES, kernels
from .simct import objective, overlap, paths, prompt, reverse, rollout


def rkl_kernel():
    file = (SOURCES / SIM).parents[1] / "loss/reverse_kl_div.py"
    assert (
        sha(file) == "abca69fdbe4f7d90a7ca990300189147230cce8f20d589c934d88f0b63c4edf6"
    )
    fn = next(
        n
        for n in ast.parse(file.read_text()).body
        if isinstance(n, ast.FunctionDef) and n.name == "compute_reverse_kl_div"
    )
    fn.decorator_list = []  # registry and compiler wrappers only
    env = {"torch": torch}
    exec(ast.unparse(fn), env)  # noqa: S102 - pinned eager RKL
    return env["compute_reverse_kl_div"]


def check():
    rkl = rkl_kernel()
    ref = kernels(
        SIM,
        [
            "_align_sequences_with_spans",
            "_build_virtual_vocab_logits",
            "_compute_segment_teacher_Z",
        ],
        "SpanCrossTokenizerKD",
    )
    c = Corpus(101)
    e = Engine(c, "ce")
    e.teacher = teacher()
    warm = OUT / "101-opd640-sft-20.pt"
    anchor = json.loads(warm.with_suffix(".dev.json").read_bytes())
    state = load(warm)
    assert state["id"] == anchor["id"] and state["cursor"] == 20
    e.student.load_state_dict(state["model"])
    del state
    assert e.evaluate()["langs"] == anchor["langs"]
    print("matched saved warm development predictions")
    shared = overlap(c)
    ctx = NS(
        student_overlap_token_ids=shared.s,
        teacher_overlap_token_ids=shared.t,
        _span_debug_count=1,
        _debug_count=3,
        student_tokenizer=NS(decode=lambda seq: decode(c.st, seq), eos_token="</s>"),
        teacher_tokenizer=NS(decode=lambda seq: decode(c.tt, seq), eos_token="<eos>"),
    )
    samples = []
    torch.cuda.manual_seed(437)
    for rec in c.train[:10]:
        x, p, *_ = prompt(c, rec)
        y = rollout(e.student, x)
        sp, tp, maus, changed = paths(c, x, y, shared)
        suffix = y[:-1] if y[-1] == 2 else y
        text = decode(c.st, x[1:] + suffix)[len(p) :]
        ty = c.tt.encode(text, add_special_tokens=False).ids
        if y[-1] == 2:
            ty.append(1)
        segments, _, _ = ref["_align_sequences_with_spans"](ctx, ty, y)
        matched = 0
        for i, _, j, _ in segments:
            if decode(c.st, x[1:] + y[:j]) == p + decode(c.tt, ty[:i]):
                matched += 1
        row = {
            "generated": len(y),
            "all_prefixes": len(sp),
            "units": len(maus),
            "retokenizes_differently": changed,
            "segments": len(segments),
            "same_start": matched,
        }
        assert len(tp) == len(sp) == len(y)
        if segments:
            # Compute the released segment objective on this rollout as a
            # diagnostic only. No update is allowed with unequal histories.
            with torch.no_grad(), amp():
                h = e.student(ids(x + y[:-1]))[len(x) - 1 :]
                s = e.student.words.logits(h).float()
                t = (
                    e.teacher(ids(tp[0] + ty[:-1])[None], use_cache=False)
                    .logits[0, len(tp[0]) - 1 :]
                    .float()
                )
            s = s.requires_grad_()
            a, b = ref["_build_virtual_vocab_logits"](ctx, segments, s, t, y, ty)
            z = ref["_compute_segment_teacher_Z"](ctx, segments, t, ty)
            native = rkl(a, b)
            ours = reverse(a, b, False)[0]
            torch.testing.assert_close(ours, native)
            torch.testing.assert_close(
                torch.autograd.grad(ours.sum(), s, retain_graph=True),
                torch.autograd.grad(native.sum(), s),
            )
            row["release_kept"] = int((z >= 0.5).sum())
        for method in ("simple", "simct"):
            loss, stats = objective(e, shared, x, y, method == "simct")
            loss.backward()
            assert torch.isfinite(loss) and all(
                param.grad is None for param in e.teacher.parameters()
            )
            norm = e.student.words.a.grad.norm()
            assert torch.isfinite(norm)
            if stats[1] > 0:
                assert norm > 0
            row[method + "_kept"] = int(stats[1])
            row[method + "_lora_grad"] = float(norm)
            e.student.zero_grad(set_to_none=True)
        samples.append(row)
    assert any(row["segments"] for row in samples)
    totals = {
        k: int(ids([case.get(k, 0) for case in samples]).sum())
        for k in [
            "generated",
            "all_prefixes",
            "units",
            "segments",
            "same_start",
            "simple_kept",
            "simct_kept",
            "release_kept",
        ]
    }
    print("SimCT reference segments, RKL and gradients passed", totals)
    report(
        OUT / "checks-sim-release.json",
        {"at": now(), "checkpoint": warm.name, "totals": totals, "cases": samples},
    )


if __name__ == "__main__":
    with exclusive():
        setup()
        check()
