"""Isolate merge differences while holding the support, map and spans fixed."""

import ast
from types import SimpleNamespace

import torch

from bridge.data import sha
from bridge.engine import exclusive, ids

from .common import OUT, now, report, setup
from .reference import NEMO, SOURCES, kernels
from .xtoken import distill, weights


def kernel(sparse):
    src = (SOURCES / NEMO).parents[1] / "loss/loss_functions.py"
    assert (
        sha(src) == "c5e6decdb1b6c4d18caa583ef3778f3e239f6e01acec923b7c32edd68a048a22"
    )
    methods = next(
        n.body
        for n in ast.parse(src.read_text()).body
        if isinstance(n, ast.ClassDef) and n.name == "CrossTokenizerDistillationLossFn"
    )
    fn = next(
        n
        for n in methods
        if isinstance(n, ast.FunctionDef) and n.name == "_compute_p_kl"
    )
    functions = kernels(
        NEMO,
        [
            "Fp32SparseMM",
            "select_teacher_topk_indices",
            "chunk_log_prob_sums",
            "slice_sparse_projection_cols",
            "project_student_to_teacher_vocab",
            "chunk_average_log_probs",
            "chunk_average_finalize",
            "valid_chunk_mask",
        ],
    )
    # Single-rank identity collectives and in-memory test fixture for file I/O.
    functions.update(
        get_sparse_projection_matrix=lambda *a, **kw: sparse,
        group_all_reduce_sum=lambda x, **kw: x,
        vocab_parallel_log_softmax=lambda z, temp, **kw: (z / temp).log_softmax(-1),
    )
    exec("from __future__ import annotations\n" + ast.unparse(fn), functions)  # noqa: S102 - exact pinned method
    return functions["_compute_p_kl"]


def check():
    torch.cuda.manual_seed(19)
    s = torch.randn(4, 4, device="cuda", requires_grad=True)
    t = torch.randn(4, 6, device="cuda")
    d = ids([[1, -1], [2, 3], [3, 4], [5, 0]])
    w = weights(d, torch.randn(4, 2, device="cuda"))
    mat = s.new_zeros(4, 6).scatter_add_(1, d.clamp_min(0), w)
    sparse = mat.to_sparse().coalesce()
    run = kernel(sparse)
    opts = SimpleNamespace(
        temperature=1.0,
        vocab_topk=5,
        student_vocab_size=4,
        reverse_kl=False,
        exact_token_match_only=False,
    )
    rows = []
    for segs in [
        [(i, i + 1, i, i + 1) for i in range(4)],
        [(0, 1, 0, 2), (1, 3, 2, 3), (3, 4, 3, 4)],
    ]:
        align = SimpleNamespace(
            pair_valid=ids([[1] * len(segs)]).bool(), sample_mask=ids([1])
        )
        align.student_chunk_id = ids(
            [[k for k, (a, b, _, _) in enumerate(segs) for _ in range(a, b)]]
        )
        align.teacher_chunk_id = ids(
            [[k for k, (_, _, a, b) in enumerate(segs) for _ in range(a, b)]]
        )
        official = run(
            opts,
            s[None],
            t[None],
            align,
            projection_matrix_path=None,
            teacher_vocab_size=6,
        )[0]
        # Independent dense expression for NeMo's projection-before-average.
        keep = t.max(0).values.topk(5).indices.sort().values
        terms = []
        for a, b, i, j in segs:
            q = (s[a:b].softmax(-1) @ mat[:, keep]).mean(0)
            logq = (q / (q.sum() + 1.0e-10) + 1.0e-10).log()
            logp = t[i:j][:, keep].log_softmax(-1).mean(0)
            terms.append((logp.exp() * (logp - logq)).sum())
        dense = torch.stack(terms).mean()
        local = distill(s, t, segs, d, w, k=5)[0]

        def grad(v):
            return torch.autograd.grad(v, s, retain_graph=True)[0]

        torch.testing.assert_close(official, dense)
        torch.testing.assert_close(grad(official), grad(dense))
        if len(segs) == 4:
            torch.testing.assert_close(official, local)
            torch.testing.assert_close(grad(official), grad(local))
        else:
            assert not torch.isclose(official, local)
        rows.append(
            {
                "chunks": len(segs),
                "nemo": float(official.detach()),
                "paper_merge": float(local.detach()),
                "gradient_delta": float((grad(official) - grad(local)).abs().max()),
            }
        )
    print("NeMo forward and backward", rows)
    report(OUT / "checks-release.json", {"at": now(), "rows": rows})


if __name__ == "__main__":
    with exclusive():
        setup()
        check()
