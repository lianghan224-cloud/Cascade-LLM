"""Explicit Dense candidate. The JSON envelope is shared by CLI, G5 and replay.

This module must stay importable without loading Torch. The policy digest is
also checked against the installed worker contract at execution admission.
"""
from copy import deepcopy
from hashlib import sha256
import json

ARMS = {"A": ("requestwise","requestwise"), "B": ("packed_live_rows","requestwise"),
        "C": ("requestwise","bucketed_sdpa"), "D": ("packed_live_rows","bucketed_sdpa")}
FUSIONS = ("qkv","gate_up","residual_rms","silu_mul","rope_kv","final_head")
POLICY = "8a8838ff6e50c26052658f62879838ea894899be667a584357e69a029908c4da"
KEYS = frozenset(("dense_compute_mode","fusions","precision_sha256"))


def digest(value):
    return sha256(json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def selection(entry):
    native, limits = entry["native"],entry["limits"]
    depth = limits["prefetch_depth"]
    if type(depth) is not int or depth not in (0,2):
        raise ValueError("unsupported Dense prefetch depth")
    attention = native.get("attention_mode","requestwise")
    if "attention_mode" in native and attention!="bucketed_sdpa":
        raise ValueError("unknown explicit physical attention")
    if not KEYS.intersection(native):
        return "requestwise",attention,(),depth
    if (not KEYS.issubset(native) or native["precision_sha256"]!=POLICY or
            entry["profile"]!="native_practical_sdpa" or native.get("sm")!="sm89" or
            type(native.get("prefill_batch_tokens")) is not int or native["prefill_batch_tokens"]<=0 or
            type(limits.get("resident_prefix_layers",0)) is not int or limits.get("resident_prefix_layers",0)!=0):
        raise ValueError("incomplete or unsupported frozen Dense execution")
    mode,names = native["dense_compute_mode"],native["fusions"]
    if ((mode,attention) not in ARMS.values() or type(names) not in (tuple,list)
            or tuple(names)!=tuple(x for x in FUSIONS if x in names)
            or (names and (mode,attention)!=ARMS["D"])):
        raise ValueError("unbound Linear, Attention or fusion combination")
    return mode,attention,tuple(names),depth


def select(entry, arm, fusions=(), prefetch_depth=2):
    if (type(arm) is not str or arm not in ARMS or type(fusions) not in (list,tuple)
            or (KEYS|{"attention_mode"}).intersection(entry["native"])):
        raise ValueError("selection requires a pristine Native entry and a named arm")
    result=deepcopy(entry)
    result["limits"]["prefetch_depth"]=prefetch_depth
    mode,attention=ARMS[arm]
    result["native"].update(dense_compute_mode=mode,fusions=list(fusions),precision_sha256=POLICY)
    if attention!="requestwise":
        result["native"]["attention_mode"]=attention
    selection(result)
    return result


def runtime_selection(profile,native,limits):
    from layer_streaming.execution_precision import contract
    from layer_streaming.dense_fusion import NAMES
    if digest(contract())!=POLICY or NAMES!=FUSIONS:
        raise ValueError("installed Dense worker policy changed")
    return selection(dict(profile=profile,native=dict(native),limits=dict(limits)))
