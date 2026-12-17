"""One immutable vocabulary, two uses of the same decoder-specific low-rank update."""

import math

import torch
from safetensors import safe_open
from torch import nn
from torch.nn import functional as F

DEVICE = "cuda:0"
V, D, R, HEADS, LAYERS = 250002, 384, 8, 12, 12
KEY = "roberta.embeddings.word_embeddings.weight"


def table(path):
    with safe_open(path, framework="pt", device=DEVICE) as f:
        e = f.get_tensor(KEY)
    assert e.is_cuda and e.shape == (V, D) and e.dtype == torch.float16
    return e


class Tied(nn.Module):
    def __init__(self, e, rank=R):
        super().__init__()
        self.register_buffer("base", e, persistent=False)
        v, d = e.shape
        self.a = nn.Parameter(torch.zeros(v, rank, device=e.device))
        self.b = nn.Parameter(torch.empty(rank, d, device=e.device))
        nn.init.normal_(self.b, std=1 / math.sqrt(d))

    def lookup(self, tokens):
        return (
            F.embedding(tokens, self.base).float()
            + F.embedding(tokens, self.a) @ self.b
        )

    def logits(self, h):
        # Do not reconstruct or merge a vocabulary-sized delta.
        w = self.base if torch.is_autocast_enabled("cuda") else self.base.to(h.dtype)
        return F.linear(h, w) + F.linear(F.linear(h, self.b), self.a)


def rotate(x, cos, sin):
    a, b = x.chunk(2, -1)
    return x * cos + torch.cat((-b, a), -1) * sin


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.RMSNorm(D, eps=1e-6)
        self.qkv = nn.Linear(D, 3 * D, bias=False)
        self.out = nn.Linear(D, D, bias=False)
        self.ff = nn.Sequential(
            nn.RMSNorm(D, eps=1e-6),
            nn.Linear(D, 4 * D, bias=False),
            nn.GELU(),
            nn.Linear(4 * D, D, bias=False),
        )

    def forward(self, x, c, s):
        n = len(x)
        q, k, v = (
            self.qkv(self.norm(x)).view(n, 3, HEADS, -1).permute(1, 2, 0, 3).unbind(0)
        )
        y = F.scaled_dot_product_attention(
            rotate(q, c, s)[None], rotate(k, c, s)[None], v[None], is_causal=True
        )
        x = x + self.out(y[0].transpose(0, 1).reshape(n, D))
        return x + self.ff(x)


class Decoder(nn.Module):
    def __init__(self, e, seed):
        super().__init__()
        assert e.is_cuda
        torch.cuda.manual_seed(seed)
        with torch.device(DEVICE):
            self.words = Tied(e)
            self.blocks = nn.ModuleList(Block() for _ in range(LAYERS))
            self.norm = nn.RMSNorm(D, eps=1e-6)
            dim = D // HEADS
            phase = torch.outer(
                torch.arange(129).float(), 10000.0 ** (-torch.arange(0, dim, 2) / dim)
            )
            phase = phase.repeat(1, 2)
            self.register_buffer("c", phase.cos(), persistent=False)
            self.register_buffer("s", phase.sin(), persistent=False)
        assert sum(p.numel() for p in self.parameters()) == 23246352
        assert self.words.base.data_ptr() == e.data_ptr() and not e.requires_grad
        assert all(
            p.is_cuda and p.data_ptr() != e.data_ptr() for p in self.parameters()
        )

    def forward(self, ids):
        x = self.words.lookup(ids)
        n = len(x)
        dtype = torch.bfloat16 if torch.is_autocast_enabled("cuda") else x.dtype
        c, s = self.c[:n].to(dtype), self.s[:n].to(dtype)
        for layer in self.blocks:
            x = layer(x, c, s)
        return self.norm(x)
