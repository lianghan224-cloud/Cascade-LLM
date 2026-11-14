"""Tiny CPU text reference for DeepSeek V3 block FP8 layers."""

from .deepseek_mla import mla_v3_cpu
from .deepseek_v2_cpu import _run_deepseek_cpu
from .deepseek_v3_weights import deepseek_v3_layer_weights


def run_deepseek_v3_cpu(hidden, config, tensors, states=None):
    """Return text output and immutable per-layer compressed KV snapshots."""
    return _run_deepseek_cpu(hidden, config, tensors, states,
                             deepseek_v3_layer_weights, mla_v3_cpu,
                             "DeepSeek V3")
