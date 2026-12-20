"""Load only the named reference kernels, without distributed training packages."""

import ast
import logging
from pathlib import Path

import torch

from bridge.data import sha

SOURCES = Path("local-runs/source-02")
NEMO = "RL-200dc86e48e6688fec3456ed964e4d2bc46c4915/nemo_rl/algorithms/x_token/loss_utils.py"
SIM = "SimCT-cf0f33a0e6c967d4b74ea32b2dba12be01b73b9e/kdflow/algorithms/span_ctkd.py"
HASH = {
    NEMO: "f0af9799bfbf56500957a69884ce3befb2b0157ff69baa845e6de022d95d731c",
    SIM: "a83bc75c4f297c7f13e9eac809647c8c9dc228b9a3fdf90eb413d30bfc94795a",
}


def kernels(source, names, cls=None):
    path = SOURCES / source
    if sha(path) != HASH[source]:
        raise ValueError("source pin mismatch")
    nodes = ast.parse(path.read_text()).body
    if cls:
        nodes = next(
            node.body
            for node in nodes
            if isinstance(node, ast.ClassDef) and node.name == cls
        )
    body = [
        node
        for node in nodes
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names
    ]
    assert len(body) == len(names)
    code = "from __future__ import annotations\n" + ast.unparse(
        ast.Module(body=body, type_ignores=[])
    )
    env = {
        "torch": torch,
        "F": torch.nn.functional,
        "logger": logging.getLogger("pinned"),
    }
    exec(compile(code, str(path), "exec"), env)  # noqa: S102 - exact hash-pinned upstream kernels
    return env
