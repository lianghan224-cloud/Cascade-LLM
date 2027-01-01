"""Detached row-major snapshots shared by the two diagnostic processes."""
from contextlib import contextmanager
import os
from unittest.mock import patch

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from tools.qualify_generic_decode import digest, dump


def require(condition, message):
    if not condition:
        raise ValueError(message)


def snapshot(x):
    return x.detach().to("cpu", copy=True).contiguous()


def tokens(x):
    # B,H,T,D -> T,H,D. Never flatten a head axis into the sequence.
    require(x.ndim == 4 and x.shape[0] == 1, "trace requires a single request")
    return x[0].transpose(0, 1)


def schedule(case, chunk):
    prompt = case["prompt_ids"]
    for start in range(0, len(prompt), chunk):
        yield start, "prefill", prompt[start:start + chunk]
    for i, token in enumerate(case["forced_ids"], len(prompt)):
        yield i, "decode", [token]


class Record:
    def __init__(self, request, provider, layer=None):
        self.layer = layer
        self.meta = dict(request=request, provider=provider, detail_layer=layer,
                         pid=os.getpid(), torch=str(torch.__version__), steps=[])
        self.rows = {}
        self.extra = {}

    def step(self, start, phase, ids):
        require(start == getattr(self, "end", 0), "non-contiguous trace step")
        self.start = start
        self.end = start + len(ids)
        self.current = dict(start=start, end=self.end, phase=phase, row_order=[self.meta["request"]])
        self.meta["steps"].append(self.current)

    def row(self, name, tensor, layer=None):
        key = name if layer is None else f"{layer}.{name}"
        require(len(tensor) == self.end - self.start, f"wrong row count {key}")
        self.rows.setdefault(key, []).append(snapshot(tensor))

    def save_extra(self, name, value):
        self.extra[f"step{self.start}.{name}"] = snapshot(value)

    def tensors(self):
        return {**{k: torch.cat(xs) for k, xs in self.rows.items()}, **self.extra}

    def save(self, path):
        tensors = self.tensors()
        require(all(len(tensors[k]) == self.end for k in self.rows), "missing trace rows")
        save_file(tensors, path.with_suffix(".safetensors"))
        self.meta["sha256"] = digest(path.with_suffix(".safetensors"))
        self.meta["tensors"] = {k: [str(t.dtype), list(t.shape)] for k, t in tensors.items()}
        dump(path.with_suffix(".json"), self.meta)


def load(path):
    import json
    meta = json.loads(path.with_suffix(".json").read_text())
    source = path.with_suffix(".safetensors")
    require(digest(source) == meta["sha256"], "trace checksum changed")
    return load_file(source), meta


@contextmanager
def observe_sdpa(record, active):
    """Process-local probe. Preserve actual operand layout and original dispatch."""
    sdpa = F.scaled_dot_product_attention

    def call(q, k, v, **kw):
        if not active():
            return sdpa(q, k, v, **kw)
        for name, x in zip("qkv", (q, k, v)):
            record.save_extra("sdpa_" + name, tokens(x))
        mask = kw.get("attn_mask")
        if mask is not None:
            record.save_extra("sdpa_mask", mask)
        record.current["sdpa"] = dict(is_causal=bool(kw.get("is_causal")),
                                      mask=mask is not None, scale=kw.get("scale"),
                                      strides=[list(x.stride()) for x in (q, k, v)])
        out = sdpa(q, k, v, **kw)
        record.save_extra("sdpa_out", tokens(out))
        return out

    with patch.object(F, "scaled_dot_product_attention", call):
        yield
