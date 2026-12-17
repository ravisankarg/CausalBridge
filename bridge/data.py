"""Use the pinned discovery tranches only. No evaluation of the legacy test set."""

import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path("direct").resolve()))
from corpus import LANGS, ROOT, SOURCE, ST, SW, TE, endpoints, read, tok

from .objectives import boundaries

STAGES = (79, 391)
MILESTONES = tuple(n * 10 for n in STAGES)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 21), b""):
            h.update(b)
    return h.hexdigest()


def fingerprint():
    paths = [
        *Path("bridge").glob("*.py"),
        ROOT / "index.py",
        ROOT / "corpus.py",
        ROOT / "dev.json",
        *(ROOT / f"{n}.json" for n in STAGES),
        ST / "tokenizer.json",
        TE / "tokenizer.json",
        TE / "config.json",
    ]
    sums = {
        str(p) if not p.is_absolute() else str(p.parent.name + "/" + p.name): sha(p)
        for p in paths
    }
    for line in Path("evidence/inputs.sha256").read_text().splitlines():
        digest, p = line.split()
        if p in sums and sums[p] != digest:
            raise ValueError(f"index changed: {p}")
    for name, p, d in [
        (
            "table_source",
            SW,
            "2938cc1b72e77b5d2978cb6bc9f9778284f7ef47f50d1187a2c416ac5e54370d",
        ),
        (
            "teacher",
            TE / "model.safetensors",
            "abb58eb73aece5163624090d5383c59cbcdb9e9539ec84cb864f74386c4b21d5",
        ),
    ]:
        if sha(p) != d:
            raise ValueError(name + " changed")
        sums[name] = d
    return sums


class Corpus:
    def __init__(self, seed):
        self.st, self.tt = tok()
        self.file = SOURCE.open("rb")
        self.dev = json.loads((ROOT / "dev.json").read_bytes())
        self.train = []
        for n in STAGES:
            rng = random.Random((seed << 20) + n)
            groups = json.loads((ROOT / f"{n}.json").read_bytes())
            for rows in groups.values():
                rng.shuffle(rows)
            for k in range(len(groups[LANGS[0]])):
                for lang in rng.sample(LANGS, len(LANGS)):
                    self.train.append(groups[lang][k])
            assert len(self.train) == n * 10
        devkeys = {r[1] for group in self.dev.values() for r in group}
        trainkeys = {r[1] for r in self.train}
        assert (
            len(devkeys) == 480
            and len(trainkeys) == len(self.train)
            and not devkeys.intersection(trainkeys)
        )
        self.order = hashlib.sha256(json.dumps(self.train).encode()).hexdigest()

    def row(self, rec):
        return read(self.file, rec, self.st, self.tt)

    def example(self, rec, audit=None):
        x, y, _, text, lang, _ = self.row(rec)
        ends = []
        for which, tokenizer, ids in [(True, self.st, x), (False, self.tt, y)]:
            enc = tokenizer.encode(text, add_special_tokens=False)
            assert enc.ids == ids[1:]
            ends.append(endpoints(text, enc, tokenizer, which))
        pairs = boundaries(*ends)
        if audit is not None:
            for i, j in pairs:
                a = self.st.decode(x[1 : i + 1], skip_special_tokens=False)
                b = self.tt.decode(y[1 : j + 1], skip_special_tokens=False)
                assert a == b and text.startswith(a) and len(a.encode()) == ends[0][i]
            audit["chunks"] += len(pairs)
            audit["documents"] += 1
            audit[lang] += 1
            for a, b in zip(ends[0][:-1], ends[1][:-1]):
                k = (
                    "partial"
                    if a is None or b is None
                    else "same"
                    if a == b
                    else "teacher_ahead"
                    if a < b
                    else "teacher_behind"
                )
                audit[k] += 1
        return x, y, pairs


if __name__ == "__main__":
    corpus = Corpus(101)
    for group, recs in [
        ("dev", [r for rows in corpus.dev.values() for r in rows]),
        ("screen", corpus.train),
    ]:
        counts = Counter()
        for rec in recs:
            corpus.example(rec, counts)
        print(group, dict(counts), flush=True)
