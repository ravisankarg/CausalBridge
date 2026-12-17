"""Full-support Universal Logit Distillation (Boizard et al., equations 4 and 5)."""

import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM

from bridge.data import TE
from bridge.engine import SEED, Engine, amp, ids
from bridge.model import DEVICE

METHODS = ("uld_ordinal", "uld_prefix")
COEFFICIENT = 1.5
TILE = 32


def positions(method, ns, nt, ends):
    """BOS corresponds to position 0. End of document has no next label."""
    if method == METHODS[0]:
        n = min(ns, nt)
        return n, [(p, p) for p in range(n)]
    if method != METHODS[1]:
        raise ValueError(method)
    assert ends[-1] == (ns, nt)
    return ns, [(0, 0), *ends[:-1]]


def rank_l1(student, teacher):
    """L1 of descending probabilities with the smaller support zero extended."""
    if not student.is_cuda or not teacher.is_cuda:
        raise RuntimeError("Local CUDA only")
    s = student.float().softmax(-1).sort(dim=-1, descending=True, stable=True).values
    t = (
        teacher.detach()
        .float()
        .softmax(-1)
        .sort(dim=-1, descending=True, stable=True)
        .values
    )
    width = max(s.shape[-1], t.shape[-1])
    return (
        (F.pad(s, (0, width - s.shape[-1])) - F.pad(t, (0, width - t.shape[-1])))
        .abs()
        .sum(-1)
    )


def ce_terms(z, labels):
    scores = z.float()
    return (
        scores.logsumexp(-1)[:-1] - scores[:-1].gather(1, labels[:, None]).squeeze(1)
    ).clamp_min(0.0)


class ULD(Engine):
    def __init__(self, corpus, method):
        super().__init__(corpus, "ce", SEED)
        assert method in METHODS
        self.method = method
        self.teacher = (
            AutoModelForCausalLM.from_pretrained(
                TE, dtype=torch.bfloat16, local_files_only=True
            )
            .to(DEVICE)
            .eval()
            .requires_grad_(False)
        )
        assert all(p.is_cuda and not p.requires_grad for p in self.teacher.parameters())

    def loss(self, rec, coefficient=COEFFICIENT):
        x, y, ends = self.corpus.example(rec)
        nce, pairs = positions(self.method, len(x) - 1, len(y) - 1, ends)
        x, y = ids(x), ids(y)
        i, j = ids(pairs).T
        with torch.no_grad(), amp():
            hidden = self.teacher.model(
                y[None, :-1], use_cache=False
            ).last_hidden_state[0]
        with amp():
            z = self.student.words.logits(self.student(x))
        ce = ce_terms(z, x[1:])[:nce].mean()
        distances = []
        for a in range(0, len(pairs), TILE):
            with torch.no_grad(), amp():
                teacher = self.teacher.lm_head(hidden.index_select(0, j[a : a + TILE]))
            student = z.index_select(0, i[a : a + TILE])
            distances.append(rank_l1(student, teacher))
        kd = torch.cat(distances).mean()
        objective = ce + coefficient * kd
        return objective, torch.stack(
            (
                ce.detach(),
                kd.detach(),
                objective.detach(),
                ce.new_tensor(nce),
                ce.new_tensor(len(pairs)),
            )
        )
