"""Compare the legacy-of-record ALM and ordinal ULD kernels with upstream."""

import ast
from types import SimpleNamespace as NS

import torch
from torch import nn
from torch.nn import functional as F

from bridge.data import sha
from bridge.engine import exclusive, ids
from bridge.objectives import alm, statistics
from ranked.loss import COEFFICIENT, rank_l1

from .alm_release import reference_alm
from .common import OUT, now, report, setup
from .reference import SOURCES

TOKEN = "tokenkit-bcacdef43fb01397ff562ed397bddf9c20273194/tokenkit/"
PINS = {
    "uld.py": "9ef650ddad3ea5b00a6fc3fd6da08b131855db0c0e45f8ba262311f7943e4b57",
    TOKEN
    + "training/losses.py": "e846f6f797430ae6e06d674a80b949e16a000dc734d8824e5f46806553bf4ca3",
    TOKEN
    + "utils.py": "305f3e08aee049da9f16d35fde27a9ae143858733426871c1b9bed56f1e1b6d4",
}


def source(file, names, env):
    path = SOURCES / file
    assert sha(path) == PINS[file]
    nodes = [
        n
        for n in ast.parse(path.read_text()).body
        if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names
    ]
    assert len(nodes) == len(names)
    src = "from __future__ import annotations\n" + ast.unparse(
        ast.Module(body=nodes, type_ignores=[])
    )
    exec(compile(src, str(path), "exec"), env)  # noqa: S102 - exact hash and selected pure loss functions


def uld():
    env = {"torch": torch, "nn": nn, "F": F}
    source("uld.py", ["DistillationLoss"], env)
    ref = env["DistillationLoss"](distillation_weight=COEFFICIENT)
    cases = []
    for ns, nt, vs, vt in [
        (5, 5, 7, 8),
        (6, 3, 8, 7),
        (3, 6, 7, 8),
        (6, 3, 250002, 262144),
    ]:
        s = torch.randn(ns, vs, device="cuda", requires_grad=True)
        t = torch.randn(nt, vt, device="cuda")
        y = ids([1] * ns)
        ce = F.cross_entropy(s, y)
        shorter = min(ns, nt)
        paper_ce = F.cross_entropy(s[:shorter], y[:shorter])
        upstream, _, dist = ref(
            NS(logits=s[None].clone(), loss=ce),
            NS(logits=t[None].clone()),
            y[None],
            ids([[2] * nt]),
        )
        local = rank_l1(s[:shorter], t[:shorter]).mean() * COEFFICIENT
        torch.testing.assert_close(local, dist)
        torch.testing.assert_close(upstream, ce + local)
        torch.testing.assert_close(
            torch.autograd.grad(upstream, s, retain_graph=True),
            torch.autograd.grad(ce + local, s),
        )
        cases.append(
            {
                "ns": ns,
                "nt": nt,
                "vs": vs,
                "vt": vt,
                "paper_minus_release_ce": float((paper_ce - ce).detach()),
            }
        )
    print("ULD pinned loss + gradients", cases)
    report(OUT / "checks-uld.json", {"at": now(), "cases": cases})


def tokenkit():
    import jax
    import jax.numpy as jnp

    assert jax.default_backend() == "gpu" and all(
        "3050" in d.device_kind for d in jax.devices()
    )
    print(jax.devices())
    env = {"jnp": jnp, "jax": jax}
    source(TOKEN + "utils.py", ["get_large_negative_number"], env)
    env["utils"] = NS(get_large_negative_number=env["get_large_negative_number"])
    source(
        TOKEN + "training/losses.py",
        ["get_last_index_per_column", "log1mexp", "compute_alm_loss"],
        env,
    )
    args = NS(
        alm_diff_fn="binary_ce",
        binarization_temp=100.0,
        alm_mode="merge_by_space_prob+append_space",
        tokenizer_pair_bias_threshold=0.1,
        distill_chunk_sizes=[1],
        distill_main_path_numerator="chunk_count",
        distill_main_path_denominator="chunk_count",
    )

    def tojax(tensor):
        return jax.dlpack.from_dlpack(tensor.detach().contiguous())

    def fixture(cuts):
        s = torch.randn(7, 8, device="cuda", requires_grad=True)
        t = torch.randn(6, 7, device="cuda")
        sids = ids([0, 1, 3, 4, 2, 5, 2])
        tids = ids([0, 1, 2, 5, 4, 3])
        pairs = ids([[1, 1], [3, 2], [4, 4], [6, 5]])
        sm = ids([0] * 7 + [1]).bool()
        tm = ids([0] * 6 + [1]).bool()
        t[pairs[:, 1], -1] = ids(cuts).float()
        local, n = alm(statistics(s, sids[1:], sm), statistics(t, tids[1:], tm), pairs)
        data = {}
        for which, name, seq, end in [
            ("a", "new", sids, pairs[:, 0]),
            ("b", "original", tids, pairs[:, 1]),
        ]:
            pos = torch.arange(len(seq), device="cuda")[:, None]
            lowest = torch.cat((end.new_zeros(1), end[:-1]))
            mat = (pos > lowest) & (pos <= end)
            data["alignment_matrix_" + which + "_unconstrained"] = tojax(mat[None])
            data["input_ids_" + name] = tojax(seq.int()[None])
            data["loss_mask_" + name] = tojax(
                torch.ones_like(seq, dtype=torch.bool)[None]
            )
        teacher = jax.nn.log_softmax(tojax(t)[None], -1)

        def ref(logits):
            st = jax.nn.log_softmax(logits[None], -1)
            kwargs = NS(
                batch=data,
                global_batch=data,
                scalar_report={},
                student_logprobs=st,
                teacher_logprobs=teacher,
                student_probs=jnp.exp(st),
                teacher_probs=jnp.exp(teacher),
                space_mask_teacher=tojax(tm).astype(jnp.float32),
                space_mask_new=tojax(sm).astype(jnp.float32),
            )
            return env["compute_alm_loss"]("unconstrained", args, kwargs)

        val, grad = jax.value_and_grad(ref)(tojax(s))
        target = torch.from_dlpack(val)
        dg = torch.from_dlpack(grad)
        assert dg.is_cuda and target.is_cuda
        ours = torch.autograd.grad(local, s)[0]
        corrected, _, denom = reference_alm(
            statistics(s, sids[1:], sm), statistics(t, tids[1:], tm), pairs
        )
        cg = torch.autograd.grad(corrected, s)[0]
        torch.testing.assert_close(corrected, target, rtol=2e-5, atol=2e-6)
        torch.testing.assert_close(cg, dg, rtol=2e-4, atol=2e-6)
        ratio = target / local.detach()
        # Check separately for any global-count re-aggregation in the reference.
        torch.testing.assert_close(dg, ours * ratio, rtol=2e-4, atol=2e-6)
        if all(i > 0 for i in cuts):
            torch.testing.assert_close(target, local)
        return {
            "cuts": cuts,
            "retained": int(n),
            "upstream_denominator": int(denom),
            "corrected": float(corrected.detach()),
            "corrected_grad_max_diff": float((dg - cg).abs().max()),
            "local": float(local.detach()),
            "upstream": float(target),
            "scale": float(ratio),
            "grad_max_diff": float((dg - ours).abs().max()),
        }

    from itertools import product

    cases = [fixture(list(x)) for x in product([-8, 8], repeat=4)]
    print("ALM pinned JAX loss + gradients passed", len(cases))
    report(OUT / "checks-alm.json", {"at": now(), "cases": cases})


if __name__ == "__main__":
    with exclusive():
        setup()
        torch.cuda.manual_seed(137)
        uld()
        tokenkit()
