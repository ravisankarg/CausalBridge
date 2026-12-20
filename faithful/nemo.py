"""NeMo's actual P-KL loss, evaluated with the same map and audited DP spans."""

from types import SimpleNamespace

import torch

from bridge.engine import amp, ids

from .alignment import align
from .check_release import kernel
from .xtoken import mapping, weights


class NeMo:
    def __init__(self, c):
        d, l, _ = mapping(c.st, c.tt)
        assert int(d.max()) < 262144
        w = weights(d, l)
        s, i = torch.where(d >= 0)
        matrix = torch.sparse_coo_tensor(
            torch.stack([s, d[s, i]]), w[s, i], (len(d), 262144), device="cuda"
        ).coalesce()
        self.compute = kernel(matrix)
        self.opts = SimpleNamespace(
            temperature=1.0,
            vocab_topk=8192,
            student_vocab_size=len(d),
            reverse_kl=False,
            exact_token_match_only=False,
        )

    def __call__(self, e, rec):
        x, y, *_ = e.corpus.row(rec)
        spans, _ = align(e.corpus, x[1:], y[1:], audit=True)
        a = [-1] * (len(x) - 1)
        b = [-1] * (len(y) - 1)
        for k, (i, j, u, v) in enumerate(spans):
            a[i:j] = [k] * (j - i)
            b[u:v] = [k] * (v - u)
        aligned = SimpleNamespace(
            pair_valid=ids([[1] * len(spans)]).bool(),
            sample_mask=ids([1]),
            student_chunk_id=ids([a]),
            teacher_chunk_id=ids([b]),
        )
        with torch.no_grad(), amp():
            t = e.teacher(ids(y[:-1])[None], use_cache=False).logits
        x = ids(x)
        with amp():
            s = e.student.words.logits(e.student(x))[:-1]
        z = s.float()
        ce = (
            (z.logsumexp(-1) - z.gather(1, x[1:, None]).flatten()).clamp_min(0.0).mean()
        )
        kd, n, _ = self.compute(
            self.opts,
            z[None],
            t.float(),
            aligned,
            projection_matrix_path=None,
            teacher_vocab_size=t.size(-1),
        )
        scale = torch.where(
            kd.detach().abs() > 0, ce.detach().abs() / kd.detach().abs(), 1.0
        )
        assert int(n) == len(spans)
        return ce + scale * kd, len(spans), len(spans)
