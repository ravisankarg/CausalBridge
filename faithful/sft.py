"""Multilingual warm start with eight teacher draws per training prompt."""

import time
from collections import Counter

import torch
from torch.nn import functional as F

from bridge.engine import amp, ids
from bridge.run import atomic, now

from .alignment import decode
from .common import guard, load
from .simct import LIMIT, draw, prompt

SIZE = 640
BATCH = 64


@torch.no_grad()
def generate(e, rec):
    c = e.corpus
    x, p, reference, lang = prompt(c, rec)
    start = c.tt.encode(p, add_special_tokens=False).ids
    assert decode(c.tt, start) == p
    batch = ids([[2] + start] * 8)
    cache = None
    with amp():
        tokens = []
        for _ in range(LIMIT):
            out = e.teacher(
                batch, past_key_values=cache, use_cache=True, logits_to_keep=1
            )
            cache = out.past_key_values
            batch = draw(out.logits[:, -1])
            tokens.append(batch)
    samples = torch.cat(tokens, 1).tolist()
    valid = []
    for seq in samples:
        if 1 in seq:
            seq = seq[: seq.index(1)]
        response = decode(c.tt, seq)
        if not response.strip() or "�" in response:
            continue
        encoded = c.st.encode(p + response, add_special_tokens=False).ids
        if (
            len(encoded) > 128
            or encoded[: len(x) - 1] != x[1:]
            or min(encoded) < 4
            or 250001 in encoded
        ):
            continue
        if decode(c.st, encoded) != p + response:
            continue
        valid.append((encoded[len(x) - 1 :], response))
    if not valid:
        return lang, None
    # Local continuation task has a reference suffix, not a math verifier.
    # Prefer longest exact prefix in UTF-8 bytes, break ties by sample order.
    width = min(len(reference.encode()), max(len(r.encode()) for _, r in valid))
    ref = ids(list(reference.encode()[:width]))
    rows = ids(
        [
            list(r.encode()[:width]) + [-1] * max(0, width - len(r.encode()))
            for _, r in valid
        ]
    )
    best = (rows == ref).long().cumprod(1).sum(1).argmax()
    y, _ = valid[int(best)]
    return lang, (x, y)


def dataset(e, meta, path):
    if path.exists():
        obj = load(path)
        assert obj["id"] == meta
        data, seen, clock = obj["pairs"], obj["seen"], obj["seconds"]
        torch.cuda.set_rng_state(torch.tensor(obj["rng"], dtype=torch.uint8))
    else:
        data, seen, clock = [], 0, 0.0
        torch.cuda.manual_seed(meta["seed"] + 19000)
    counts = Counter(row[0] for row in data)
    while len(data) < SIZE:
        guard(80, seen % 16 == 0)
        start = time.monotonic()
        rec = e.corpus.train[19540 + seen]
        lang = e.corpus.row(rec)[4]
        seen += 1
        if counts[lang] >= SIZE // 10:
            continue
        _, item = generate(e, rec)
        torch.cuda.synchronize()
        clock += time.monotonic() - start
        if item is not None:
            counts[lang] += 1
            data.append((lang, *item))
        if len(data) % 16 == 0 or len(data) == 1:
            print(
                now(),
                "warm prompts",
                len(data),
                "scanned",
                seen,
                "generation seconds",
                round(clock, 1),
                flush=True,
            )
            state = {
                "id": meta,
                "pairs": data,
                "seen": seen,
                "seconds": clock,
                "rng": torch.cuda.get_rng_state().tolist(),
            }
            atomic(path, lambda f, obj=state: torch.save(obj, f))
    assert len(counts) == 10 and set(counts.values()) == {SIZE // 10}
    return data, clock


def objective(e, x, y):
    seq = ids(x + y)
    with amp():
        z = e.student.words.logits(e.student(seq[:-1])[-len(y) :])
    ce = F.cross_entropy(z.float(), seq[-len(y) :])
    return ce, torch.stack([ce.detach(), seq.new_tensor(len(y))])
