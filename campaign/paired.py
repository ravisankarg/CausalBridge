"""Secondary development diagnostics on complete, paired checkpoints only."""

import time

import torch
from torch.nn import functional as F

from bridge.engine import amp, ids
from bridge.model import DEVICE

from .plan import FIRST, LANGS, METHODS, ROOT, SECOND, SEEDS, tag

RESAMPLES = 2000
BOOT_SEED = 12317
COLUMNS = ("top1_pp", "top5_pp", "nll", "context_top1_pp", "context_nll")


def ref_paths(seed, adapter, method, n):
    name = tag(seed, adapter, method)
    directory = ROOT
    if seed == 101 and adapter == "lora" and n == 500480:
        directory = SECOND if method == "uld_prefix" else FIRST
        name = method
    return tuple(directory / f"{name}-{n}.{ext}" for ext in ("pt", "dev.json"))


@torch.no_grad()
def documents(model, corpus, ref, abort):
    # Within each language, pair passage i with the labels from i+1, wrapping
    # around. Each true target and each prediction is used exactly once per arm.
    values = []
    for lang in LANGS:
        if abort():
            return None
        passages = [ids(corpus.row(r)[0]) for r in corpus.dev[lang]]
        assert len(passages) == 48
        docs = []
        for i, x in enumerate(passages):
            if i % 8 == 0 and abort():
                return None
            with amp():
                logits = model.words.logits(model(x[:-1]))
            z = logits.float()
            gold = x[2:]
            wrong = passages[(i + 1) % len(passages)][2:]
            true_nll = F.cross_entropy(z, x[1:], reduction="none")[1:].sum() / 127
            wrong_nll = F.cross_entropy(z[1:], wrong, reduction="none").sum() / 127
            pred = z[1:].argmax(-1)
            top1 = (pred == gold).sum().double() * (100 / 127)
            top5 = (z[1:].topk(5, dim=-1).indices == gold[:, None]).any(-1)
            shuffled = (pred == wrong).sum().double() * (100 / 127)
            docs.append(
                torch.stack(
                    (
                        top1,
                        top5.sum().double() * (100 / 127),
                        true_nll.double(),
                        top1 - shuffled,
                        (wrong_nll - true_nll).double(),
                    )
                )
            )
            del logits, z
        values.append(torch.stack(docs))
        # Reconstruct the original development results before accepting a replay.
        m = values[-1].mean(0)
        for j, key in enumerate(("top1", "top5", "nll")):
            assert abs(m[j].item() - ref["langs"][lang][key]) < 2e-6, (lang, key)
    result = torch.stack(values)
    assert result.is_cuda and torch.isfinite(result).all()
    return result


def describe(matrix):
    """Mean over fixed seeds, paired resampling of dev passages within language."""
    assert matrix.is_cuda and matrix.shape == (3, 10, 48, len(COLUMNS))
    gen = torch.Generator(device=DEVICE).manual_seed(BOOT_SEED)
    pick = torch.randint(48, (RESAMPLES, 10, 48), device=DEVICE, generator=gen)
    langs = torch.arange(10, device=DEVICE)[:, None]
    q = torch.tensor([0.025, 0.975], device=DEVICE, dtype=matrix.dtype)
    averaged = matrix.mean(0)
    out = {}
    for j, key in enumerate(COLUMNS):
        seed_scores = matrix[..., j].mean((1, 2))
        row = {"mean": seed_scores.mean().item(), "by_seed": seed_scores.tolist()}
        # The cyclic mismatch couples neighboring passages, so a simple
        # document bootstrap is reserved for the native metrics.
        if j < 3:
            bs = averaged[..., j][langs, pick].mean((1, 2))
            row["doc95"] = torch.quantile(bs, q).tolist()
        out[key] = row
    return out


def summarize(rows):
    result = {}
    for method in METHODS:
        result[method] = describe(rows[method])
        if method != "ce":
            result[method + "_minus_ce"] = describe(rows[method] - rows["ce"])
    return result


def analyze(n, adapter, meta, deadline, interrupt, engine, load, report, powered, temp):
    from bridge.data import Corpus

    path = ROOT / f"paired-{adapter}-{n}.json"
    if path.exists():
        assert load(path)["manifest"] == meta
        return

    def abort():
        return interrupt() or time.time() >= deadline or not powered()

    out = {}
    for method in METHODS:
        pieces = []
        for seed in SEEDS:
            if abort() or temp() >= 86:
                return
            ck, dev = ref_paths(seed, adapter, method, n)
            ref = load(dev)
            assert ref["targets"] == n and ref["method"] == method
            if dev.parent == ROOT:
                assert ref["id"] == {
                    "manifest": meta,
                    "name": tag(seed, adapter, method),
                }
            elif dev.parent == FIRST:
                assert ref["id"] == meta["baseline"]
            else:
                assert ref["id"]["reference"] == meta["baseline"]
                assert ref["id"]["ranked"] == meta["ranked"]
            corpus = Corpus(seed)
            try:
                model = engine(corpus, seed, adapter, "ce").student.eval()
                obj = torch.load(ck, weights_only=True, map_location=DEVICE)
                assert obj["id"] == ref["id"] and obj["cursor"] * 128 == n
                assert obj.get("method", method) == method
                model.load_state_dict(obj["model"], strict=True)
                del obj
                piece = documents(model, corpus, ref, abort)
                del model
                if piece is None:
                    return
                pieces.append(piece)
            finally:
                corpus.file.close()
        out[method] = torch.stack(pieces)
    if abort():
        return
    result = {
        "manifest": meta,
        "targets": n,
        "adapter": adapter,
        "seeds": SEEDS,
        "replicates": RESAMPLES,
        "resample_seed": BOOT_SEED,
        "scores": summarize(out),
    }
    # Local sufficient statistics only. No text, IDs, logits or examples go to Git.
    matrix = ROOT / f"passage-{adapter}-{n}.pt"
    from bridge.run import atomic

    atomic(matrix, lambda f: torch.save(out, f))
    if adapter == "fixed" and (ROOT / f"paired-lora-{n}.json").exists():
        peer = load(ROOT / f"paired-lora-{n}.json")
        assert peer["manifest"] == meta and peer["targets"] == n
        other = torch.load(
            ROOT / f"passage-lora-{n}.pt", weights_only=True, map_location=DEVICE
        )
        result["lora_minus_fixed"] = summarize({m: other[m] - out[m] for m in METHODS})
    report(path, result)
    print("Verified paired development replays", adapter, n, flush=True)
