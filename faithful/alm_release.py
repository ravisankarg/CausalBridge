"""Tokenkit bcacdef merge_by_space_prob, chunk size 1, one document per call."""

import torch

from bridge.engine import amp, ids
from bridge.objectives import alm, balance, statistics


def reference_alm(student, teacher, pairs):
    mean, n = alm(student, teacher, pairs)
    # Tokenkit computes global_aligned_count = aligned_count @ merge_matrix
    # *after* aligned_count has already been compacted. Its n positive entries
    # occupy columns [0,n). The number of second-pass groups is the number
    # of cuts BEFORE n-1, plus the final group. No dense matrix is necessary.
    cut = teacher[1].detach()[pairs[:, 1]].exp() > 0.1
    idx = torch.arange(len(cut), device=cut.device)
    denominator = 1 + (cut & (idx < n - 1)).sum()
    return mean * n / denominator, n, denominator


def objective(e, rec):
    x, y, pairs = e.corpus.example(rec)
    x = ids(x)
    with amp():
        teacher = e.targets(ids(y))
        z = e.student.words.logits(e.student(x))
    student = statistics(z, x[1:], e.sm)
    ce = -student[0].mean()
    kd, n, denominator = reference_alm(student, teacher, ids(pairs))
    total, _, _, _ = balance(ce, kd, e.student.blocks[-1].parameters())
    return total, int(n), int(denominator)
