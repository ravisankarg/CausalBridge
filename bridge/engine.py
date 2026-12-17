"""Local NVIDIA-only training kernel and development metrics."""

import fcntl
import math
from contextlib import contextmanager
from pathlib import Path

import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM

from .data import LANGS, SW, TE
from .model import DEVICE, Decoder, V, table
from .objectives import alm, balance, boundary_mask, statistics

ACCUM = 5
PEAK_LR = 0.0003
WARMUP = 32
SEED = 101


@contextmanager
def exclusive():
    with Path("direct/run.lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("Local BF16 CUDA is required")
        print(
            "CUDA",
            torch.cuda.get_device_name(0),
            torch.ones(1, device=DEVICE),
            flush=True,
        )
        yield


def amp():
    return torch.autocast("cuda", dtype=torch.bfloat16)


def ids(x):
    return torch.tensor(x, device=DEVICE, dtype=torch.long)


def optimizer(model):
    return torch.optim.AdamW(
        model.parameters(), lr=PEAK_LR, weight_decay=0.0, betas=(0.9, 0.999), fused=True
    )


def step(model, opt, update):
    lr = PEAK_LR * min(1.0, update / WARMUP)
    opt.param_groups[0]["lr"] = lr
    norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), 1.0, error_if_nonfinite=True
    )
    opt.step()
    opt.zero_grad(set_to_none=True)
    return norm


class Engine:
    def __init__(self, corpus, method, seed=SEED):
        assert method in ("alm", "ce")
        self.corpus = corpus
        self.method = method
        self.e = table(SW)
        self.student = Decoder(self.e, seed)
        self.opt = optimizer(self.student)
        if method == "alm":
            self.teacher = (
                AutoModelForCausalLM.from_pretrained(
                    TE, dtype=torch.bfloat16, local_files_only=True
                )
                .to(DEVICE)
                .eval()
                .requires_grad_(False)
            )
            assert all(
                p.is_cuda and not p.requires_grad for p in self.teacher.parameters()
            )
            self.sm = boundary_mask(corpus.st, V)
            self.tm = boundary_mask(corpus.tt, self.teacher.lm_head.weight.shape[0])
            print(
                "boundary mask counts",
                int(self.sm.sum()),
                int(self.tm.sum()),
                flush=True,
            )

    @torch.no_grad()
    def targets(self, y):
        h = self.teacher.model(y[None], use_cache=False).last_hidden_state[0]
        outputs = []
        for start in range(0, len(h), 64):
            z = self.teacher.lm_head(h[start : start + 64])
            outputs.append(statistics(z, y[start + 1 : start + 65], self.tm))
        return tuple(torch.cat(x) for x in zip(*outputs))

    def loss(self, record, zero_weight=False):
        x, y, pairs = self.corpus.example(record)
        x = ids(x)
        zero = x.new_zeros((), dtype=torch.float32)
        if self.method == "alm":
            with amp():
                teacher = self.targets(ids(y))
            with amp():
                h = self.student(x)
                z = self.student.words.logits(h)
            student = statistics(z, x[1:], self.sm)
            ce = -student[0].mean()
            kd, n = alm(student, teacher, ids(pairs))
            total, nc, nk, w = balance(ce, kd, self.student.blocks[-1].parameters())
            if zero_weight:
                total = ce + 0.0 * kd
        else:
            with amp():
                h = self.student(x)
                z = self.student.words.logits(h)
            logp = z.float()
            # Identical path and terminal state as ALM, only CE has gradients.
            ce = (
                (logp.logsumexp(-1)[:-1] - logp[:-1].gather(1, x[1:, None]).squeeze(1))
                .clamp_min(0.0)
                .mean()
            )
            total = ce
            kd = n = nc = nk = w = zero
        return total, torch.stack([ce, kd, n, nc, nk, w]).detach()

    def update(self, start):
        stats = []
        for rec in self.corpus.train[start : start + ACCUM]:
            loss, raw = self.loss(rec)
            (loss / ACCUM).backward()
            stats.append(raw)
        norm = step(self.student, self.opt, start // ACCUM + 1)
        return torch.cat((torch.stack(stats).mean(0), norm[None]))

    @torch.no_grad()
    def evaluate(self, limit=48):
        self.student.eval()
        langs = {}
        hist = torch.zeros(V, dtype=torch.long, device=DEVICE)
        try:
            for lang in LANGS:
                sums = torch.zeros(5, device=DEVICE, dtype=torch.float64)
                bytes_total = 0
                for rec in self.corpus.dev[lang][:limit]:
                    row = self.corpus.row(rec)
                    x = ids(row[0])
                    bytes_total += len(row[3].encode())
                    with amp():
                        z = self.student.words.logits(self.student(x[:-1]))
                    z = z.float()
                    nll = F.cross_entropy(z, x[1:], reduction="none")
                    pred = z[1:].argmax(-1)
                    gold = x[2:]
                    top = z[1:].topk(5, dim=-1).indices
                    hist.scatter_add_(0, pred, torch.ones_like(pred))
                    sums += torch.stack(
                        (
                            nll.sum(),
                            nll[1:].sum(),
                            (pred == gold).sum(),
                            (top == gold[:, None]).any(-1).sum(),
                            (pred == x[1:-1]).sum(),
                        )
                    )
                full, loss, hit, k, copy = sums.tolist()
                n = limit * 127
                langs[lang] = {
                    "nll": loss / n,
                    "top1": 100 * hit / n,
                    "top5": 100 * k / n,
                    "bpb": full / bytes_total / math.log(2),
                    "copy_pct": 100 * copy / n,
                }
        finally:
            self.student.train()
        out = {
            k: sum(row[k] for row in langs.values()) / len(langs)
            for k in langs[LANGS[0]]
        }
        assert all(math.isfinite(v) for v in out.values())
        out.update(
            positions=int(hist.sum()),
            distinct=int((hist > 0).sum()),
            modal_pct=100 * int(hist.max()) / int(hist.sum()),
        )
        return {"macro": out, "langs": langs}
