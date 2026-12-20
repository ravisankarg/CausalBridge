"""Tokenization metadata only. Span lengths are bytes of actual decoded text."""

import re
from collections import defaultdict


def decode(tok, seq):
    return tok.decode(seq, skip_special_tokens=False)


def pieces(tok, seq, student=False):
    out = []
    for pos, i in enumerate(seq):
        p = tok.id_to_token(i)
        if not student and re.fullmatch(r"<0x[0-9a-fA-F]{2}>", p):
            out.append(bytes([int(p[3:5], 16)]))
        else:
            p = p.replace("▁", " ")
            out.append((p.lstrip(" ") if student and pos == 0 else p).encode())
    if b"".join(out) != decode(tok, seq).encode():
        raise ValueError("nonadditive decoder path")
    return out


def combinations(a, targets):
    # Index all concatenations that could match a piece. No fixed length cap.
    cap = max(map(len, targets))
    lookup = set(targets)
    out = [defaultdict(list) for _ in range(len(a) + 1)]
    for i in range(len(a)):
        word = a[i]
        for j in range(i + 1, len(a)):
            word += a[j]
            if len(word) > cap:
                break
            if word in lookup:
                out[j + 1][word].append(i)
    return out


def dp(a, b):
    """X-Token Appendix B. Score units of 1.5. Return half-open matched intervals."""
    ac, bc = combinations(a, b), combinations(b, a)
    m, n = len(a), len(b)
    scores = [list(range(0, -n - 1, -1))]
    trace = [[(0, j - 1) for j in range(n + 1)]]
    for i, s in enumerate(a, 1):
        prev = scores[-1]
        row, back = [-i], [(i - 1, 0)]
        comb = ac[i]
        for j, t in enumerate(b, 1):
            best = prev[j - 1] + (2 if s == t else -2)
            u, v = i - 1, j - 1
            for start in bc[j].get(s, ()):
                score = prev[start] + j - start
                if score > best:
                    best, u, v = score, i - 1, start
            for start in comb.get(t, ()):
                score = scores[start][j - 1] + i - start
                if score > best:
                    best, u, v = score, start, j - 1
            if prev[j] - 1 > best:
                best, u, v = prev[j] - 1, i - 1, j
            if row[-1] - 1 > best:
                best, u, v = row[-1] - 1, i, j - 1
            row.append(best)
            back.append((u, v))
        scores.append(row)
        trace.append(back)
    i, j = m, n
    keep, rejected = [], 0
    while i or j:
        u, v = trace[i][j]
        if i > u and j > v:
            if b"".join(a[u:i]) == b"".join(b[v:j]) and b"".join(a[:u]) == b"".join(
                b[:v]
            ):
                keep.append((u, i, v, j))
            else:
                rejected += 1
        i, j = u, v
    return keep[::-1], rejected, scores[-1][-1]


def align(c, x, y, audit=False):
    spans, rejected, _ = dp(pieces(c.st, x, True), pieces(c.tt, y))
    if audit:
        for i, j, k, l in spans:
            assert decode(c.st, x[:i]) == decode(c.tt, y[:k])
            assert decode(c.st, x[:j]) == decode(c.tt, y[:l])
    if not spans:
        raise ValueError("no identical-prefix DP matches")
    return spans, rejected
