"""Bounded experimental CPU Qwen4-MoE text runner (no CUDA or fallback).
Unpadded text only. Mathematical reference: HF Transformers 5.27.0, Qwen4Moe.
No registration as a production model, no vision, MTP or mixed-length packing.
"""
from copy import deepcopy
import math
from threading import RLock

import torch
import torch.nn.functional as F

from .qwen35_delta import causal_depthwise_conv_cpu, gated_delta_recurrent_cpu

_PREFIX = "model.language_model."


def _norm(x, w, eps, group=None):
    shape = x.shape
    y = x.float() if group is None else x.float().unflatten(-1, (-1, group))
    return ((y * (y.square().mean(-1, keepdim=True) + eps).rsqrt()).reshape(shape)
            * (1 + w.float())).to(x.dtype)


def _hc(x, w, c, *, final=False):
    h, n = c["hidden_size"], c["hc_count"]
    norm = _norm(x, w("hc_norm.weight"), c["rms_norm_eps"], h)
    down = F.linear(norm, w("input_mix_weight_down.weight")) / n
    mix = F.linear(F.silu(down), w("input_mix_weight_up.weight")).sigmoid()
    block = (mix.unflatten(-1, (n, h)) * norm.unflatten(-1, (n, h))).mean(-2)
    if final:
        return block
    inject = 2 * (F.linear(norm, w("block_inject_weight.weight")) / n).sigmoid()
    return block, inject.unsqueeze(-1)


def _chunk_delta(q, k, v, decay, beta, initial):
    """FP32 block triangular solve for Qwen4 unpadded prefill (64-token chunks).

    Follow the operation boundaries of the Transformers 5.27 Torch eager
    Qwen4Moe chunk rule; sequential and blocked FP32 expressions need not
    round to the same BF16 values. Returns the carry, not a mutable cache.
    """
    t, value_heads = v.size(1), v.size(2)
    def heads(x):
        return x.transpose(1, 2).to(torch.float32).contiguous()
    def unit(x):
        return x * (x.square().sum(-1, keepdim=True) + 1e-6).rsqrt()
    repeat = value_heads // q.size(2)
    q = unit(heads(q.repeat_interleave(repeat, 2))) * (q.shape[-1] ** -.5)
    k = unit(heads(k.repeat_interleave(repeat, 2)))
    v, beta, decay = heads(v), heads(beta), heads(decay)
    width = 64
    pad = (-t) % width
    q, k, v = (F.pad(z, (0, 0, 0, pad)).unflatten(2, (-1, width)) for z in (q, k, v))
    beta, decay = (F.pad(z, (0, pad)).unflatten(2, (-1, width)) for z in (beta, decay))
    b = beta[..., None]
    kb = k*b
    cumulative = decay.cumsum(3)
    pair = cumulative[..., :, None] - cumulative[..., None, :]
    future = torch.ones(width,width,dtype=torch.bool,device=q.device).triu(1)
    pair = pair.masked_fill(future, -torch.inf).exp()
    kt = k.transpose(-2,-1)
    system = (kb @ kt) * pair
    local = (q @ kt) * pair
    exp = cumulative.exp()[..., None]
    vb = torch.linalg.solve_triangular(system, v*b, upper=False, unitriangular=True)
    kb = torch.linalg.solve_triangular(system, kb*exp, upper=False, unitriangular=True)
    carry = (k.new_zeros(k.size(0), value_heads, k.size(-1), v.size(-1))
             if initial is None else initial)
    q = q*exp
    k = k * (cumulative[..., -1:] - cumulative).exp()[..., None]
    decay = cumulative[..., -1].exp()[...,None,None]
    out = []
    for i in range(q.size(2)):
        diff = vb[:,:,i] - kb[:,:,i] @ carry
        out.append(q[:,:,i] @ carry + local[:,:,i] @ diff)
        carry = carry*decay[:,:,i] + k[:,:,i].transpose(-2,-1) @ diff
    return torch.cat(out,2)[:, :, :t].transpose(1,2).contiguous(), carry


def _delta(x, w, c, old):
    kh, kw = c["linear_num_key_heads"], c["linear_key_head_dim"]
    vh, vw = c["linear_num_value_heads"], c["linear_value_head_dim"]
    def proj(key):
        return F.linear(x, w(key + ".weight"))
    u, tail = causal_depthwise_conv_cpu(proj("in_proj_qkv"), w("conv1d.weight")[:, 0],
                                         None if old is None else old[0])
    q, k, v = [z.unflatten(-1, (heads, width)) for z, heads, width in
               zip(u.split((kh*kw, kh*kw, vh*vw), dim=-1), (kh, kh, vh), (kw, kw, vw))]
    def unit(z):
        z = z.float()
        return z * (z.square().sum(-1, keepdim=True) + 1e-6).rsqrt()
    decay = -w("A_log").float().exp() * F.softplus(proj("in_proj_a").float() + w("dt_bias").float())
    beta = proj("in_proj_b").sigmoid()
    if old is not None and x.shape[1] == 1:
        out, rec = gated_delta_recurrent_cpu(unit(q), unit(k), v, decay, beta, old[1], normalize_qk=False)
    else:
        out, rec = _chunk_delta(q, k, v, decay, beta, None if old is None else old[1])
    out = out.to(x.dtype).float()
    y = (out * (out.square().mean(-1, keepdim=True) + c["rms_norm_eps"]).rsqrt()).to(x.dtype)
    gate = proj("in_proj_z").unflatten(-1, (vh, vw)).float().sigmoid()
    y = (w("norm.weight") * y * gate).to(x.dtype)
    return F.linear(y.flatten(-2), w("out_proj.weight")), (tail, rec)


def _rope(x, pos, c):
    rp = c["rope_parameters"]
    d = int(c["head_dim"] * rp.get("partial_rotary_factor", 1.0))
    if not 0 < d <= x.shape[-1] or d % 2 or rp["rope_type"] != "default":
        raise ValueError("unsupported rotary geometry")
    inv = 1. / (rp["rope_theta"] ** (torch.arange(0, d, 2, dtype=torch.float32, device=x.device) / d))
    ang = (pos[:, None].float() * inv).repeat(1, 2)[None, :, None, :]
    a, b = x[..., :d].chunk(2, dim=-1)
    rot = x[..., :d] * ang.cos().to(x.dtype) + torch.cat((-b, a), -1) * ang.sin().to(x.dtype)
    return torch.cat((rot, x[..., d:]), -1)


def _qsa(x, w, c, old, start, *, pages=None, layer=None, trace=None):
    B, T, _ = x.shape
    d, nq, nk = c["head_dim"], c["num_attention_heads"], c["num_key_value_heads"]
    di, ni, g = c["indexer_head_dim"], c["indexer_n_heads"], c["indexer_compress_ratio"]
    eps, budget = c["rms_norm_eps"], c["indexer_budget"]
    pos = torch.arange(start, start + T,device=x.device)
    q, gate = F.linear(x, w("q_proj.weight")).unflatten(-1, (nq, 2*d)).chunk(2, -1)
    q = _rope(_norm(q, w("q_norm.weight"), eps), pos, c)
    k = _rope(_norm(F.linear(x, w("k_proj.weight")).unflatten(-1, (nk, d)), w("k_norm.weight"), eps), pos, c)
    v = F.linear(x, w("v_proj.weight")).unflatten(-1, (nk, d))
    # The paged path stages only new positions, then explicitly gathers the
    # validated logical prefix. The indexer/mask below is shared with CPU.
    if pages is not None:
        pages.append(layer,k,v)
        k,v=pages.read(layer)
    elif old is not None:
        k, v = torch.cat((old[0], k), 1), torch.cat((old[1], v), 1)
    iq, ik = F.linear(x, w("indexer.index_qk_proj.weight")).split((ni*di, di), -1)
    iq = _rope(_norm(iq.unflatten(-1, (ni, di)), w("indexer.q_layernorm.weight"), eps), pos, c)
    pool = ik if old is None else torch.cat((old[3], ik), 1)
    n = pool.shape[1] // g
    ending = pool[:, n*g:].clone()
    keys = pool[:, :n*g].reshape(B, n, g, di).float().mean(2).to(x.dtype)
    keys = _norm(keys, w("indexer.k_layernorm.weight"), eps)
    gp = (start // g + torch.arange(n,device=x.device)) * g
    keys = _rope(keys.unsqueeze(2), gp, c).squeeze(2)
    if old is not None:
        keys = torch.cat((old[2], keys), 1)
    padded = keys if (start + T) % g == 0 else F.pad(keys, (0, 0, 0, 1))
    scores = (iq.float() @ padded.transpose(1, 2)[:, None].float()).relu().sum(-2) / math.sqrt(di)
    count = (pos + 1) // g
    scores = scores.masked_fill(torch.arange(padded.shape[1],device=x.device)[None, :] >= count[:, None], float("-inf"))
    limit = budget // g
    # HF topk does not guarantee a stable tie ordering. At a finite cutoff tie,
    # the masked candidate width (hence prefill vs decode chunking) can change
    # which *visible* group is attended. Never substitute a guessed tie rule.
    if scores.shape[-1] > limit:
        top = scores.topk(limit + 1, dim=-1).values
        if ((top[..., limit-1] == top[..., limit]) & top[..., limit].isfinite()).any():
            raise ValueError("ambiguous sparse indexer tie at top-k boundary")
    best, groups = scores.topk(min(limit, padded.shape[1]), dim=-1)
    kvpos = torch.arange(start + T,device=x.device)
    permitted = ((kvpos[None, :] >= (count * g)[:, None])
                 & (kvpos[None, :] <= pos[:, None])).expand(B, T, -1).clone()
    for off in range(g):
        idx = groups*g + off
        bi, ti, si = torch.where(torch.isfinite(best) & (idx < start + T))
        permitted[bi, ti, idx[bi, ti, si]] = True
    if trace is not None: trace(f"layer.{layer}.qsa_visible",permitted)
    kh = k.repeat_interleave(nq // nk, 2).transpose(1, 2)
    vh = v.repeat_interleave(nq // nk, 2).transpose(1, 2)
    att = (q.transpose(1, 2) @ kh.transpose(2, 3)) * (d ** -0.5)
    att = att.masked_fill(~permitted[:, None], float("-inf")).softmax(-1, dtype=torch.float32).to(x.dtype)
    y = (att @ vh).transpose(1, 2).flatten(-2) * gate.flatten(-2).sigmoid()
    return F.linear(y, w("o_proj.weight")), (k if pages is None else None, v if pages is None else None, keys, ending)


def _moe(x, w, c, raw):
    src = x.flatten(0, 1)
    prob, idx = F.linear(src, w("gate.weight")).softmax(-1, dtype=torch.float32).topk(
        c["num_experts_per_tok"], dim=-1)
    if c.get("norm_topk_prob", True):
        prob = prob / prob.sum(-1, keepdim=True)
    prob = prob.to(x.dtype)
    total = torch.zeros_like(src)
    gates, downs = raw("experts.gate_up_proj"), raw("experts.down_proj")
    for eid in idx.unique(sorted=True).tolist():
        slot, token = torch.where(idx.T == eid)
        a, b = F.linear(src[token], gates[eid].to(x.dtype)).chunk(2, -1)
        y = F.linear(F.silu(a) * b, downs[eid].to(x.dtype))
        total.index_add_(0, token, y * prob[token, slot, None])
    gate = F.silu(F.linear(src, w("shared_expert.gate_proj.weight")))
    up = F.linear(src, w("shared_expert.up_proj.weight"))
    shared = F.linear(gate * up, w("shared_expert.down_proj.weight"))
    return (total + shared * F.linear(src, w("shared_expert_gate.weight")).sigmoid()).reshape_as(x)


def _ple_rows(ids, raw, c, old, dtype):
    # The checkpoint stores the integer hash tables. The large embedding uses
    # contiguous numbered row partitions; gather before casting, never merge.
    B, T = ids.shape
    n, heads, hidden, hc = c["ngram_size"], c["heads_per_ngram"], c["hidden_size"], c["hc_count"]
    eos = c["eos_token_id"]
    eos = eos[0] if isinstance(eos, list) else eos
    prev = ids.new_full((B, n-1), eos) if old is None else old
    history = torch.cat((prev, ids), 1)
    mult, sizes, offsets = (raw("ple_embedding." + s) for s in
                            ("layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets"))
    if any(t.dtype != torch.long for t in (mult, sizes, offsets)) or any(
        tuple(t.shape) != (sz,) for t, sz in ((mult, n), (sizes, (n-1)*heads), (offsets, (n-1)*heads))
    ) or (sizes <= 0).any() or offsets[0] != 0 or not torch.equal(offsets[1:], sizes.cumsum(0)[:-1]):
        raise ValueError("invalid saved n-gram hash metadata")
    mixed = ids * mult[0]
    valid = torch.ones_like(ids, dtype=torch.bool)
    indices = []
    for shift in range(1, n):
        back = history[:, n-1-shift:n-1-shift+T]
        valid = valid & (back != eos)
        mixed = mixed.bitwise_xor(torch.where(valid, back, eos) * mult[shift])
        sl = slice((shift-1)*heads, shift*heads)
        indices.append(mixed[..., None] % sizes[sl] + offsets[sl])
    ix = torch.cat(indices, -1)
    table = "ple_embedding.ngram_embedding."
    try:
        single = raw(table + "weight")
    except KeyError:
        single = None
    if single is not None:
        emb = single[ix].to(dtype).flatten(-2)
    else:
        parts = c["split_ngram_parts"]
        rows_per = raw(table + "shard_0.weight").shape[0]
        part = ix // rows_per
        if part.max() >= parts:
            raise ValueError("ngram index outside serialized shards")
        chunks = torch.empty((*ix.shape, c["ple_embed_dim"] // ix.shape[-1]), dtype=dtype,device=ids.device)
        for shard_id in part.unique().tolist():
            sel = part == shard_id
            shard = raw(table + "shard_" + str(shard_id) + ".weight")
            chunks[sel] = shard[ix[sel] - shard_id*rows_per].to(dtype)
        emb = chunks.flatten(-2)
    return emb, history[:, -(n-1):].clone()


def _ple(x, ids, w, raw, c, old, *, prepared=None):
    n, hidden, hc = c["ngram_size"], c["hidden_size"], c["hc_count"]
    emb, history = (_ple_rows(ids,raw,c,None if old is None else old[0],x.dtype)
                    if prepared is None else prepared)
    eps = c["rms_norm_eps"]
    key = _norm(F.linear(emb, w("key_proj.weight")), w("norm_key.weight"), eps, hidden)
    query = _norm(x, w("norm_query.weight"), eps, hidden)
    u = (key * query).unflatten(-1, (hc, hidden)).sum(-1) / math.sqrt(hidden)
    gate = (u.abs().clamp_min(1e-6).sqrt()*u.sign()).sigmoid()
    val = (gate.unsqueeze(-1) * F.linear(emb, w("value_proj.weight")).unsqueeze(-2)).flatten(-2)
    src = _norm(val, w("norm_conv.weight"), eps, hidden).transpose(1, 2)
    weight = w("conv1d.weight")
    tail = (weight.size(-1)-1)*n
    src = F.pad(src, (tail, 0)) if old is None else torch.cat((old[1], src), -1)
    out = F.conv1d(src, weight, dilation=n, groups=src.shape[1]).transpose(1, 2)
    return val + F.silu(out), (history, src[:, :, -tail:].clone() if tail else src[:, :, :0].clone())


def _config(config):
    if not isinstance(config, dict) or config.get("model_type") != "qwen4_moe":
        raise ValueError("expected Qwen4 MoE conditional checkpoint config")
    # Shape metadata alone does not authorize a different wrapper or quantized variant.
    if (config.get("architectures") != ["Qwen4MoeForConditionalGeneration"] or
            not isinstance(config.get("text_config"),dict) or
            any(t.get("quantization_config") is not None for t in (config,config["text_config"]))):
        raise ValueError("unsupported Qwen4 checkpoint architecture or quantization")
    c = deepcopy(config["text_config"])
    types = c["layer_types"]
    if (c.get("model_type") != "qwen4_moe_text" or not types or len(types) != c["num_hidden_layers"]
            or set(types) - {"linear_attention", "indexed_attention", "full_attention"}
            or c["num_attention_heads"] % c["num_key_value_heads"] or c["indexer_kv_heads"] != 1
            or c["indexer_budget"] < 1 or c["indexer_compress_ratio"] < 1
            or c["indexer_budget"] % c["indexer_compress_ratio"]
            or c["hidden_act"] != "silu" or c["output_gate_type"] != "sigmoid"
            or c["mamba_ssm_dtype"] != "float32" or c.get("attention_bias", False)
            or c["ngram_size"] < 2 or c["rope_parameters"]["rope_type"] != "default"
            or c.get("tie_word_embeddings") or config.get("tie_word_embeddings")):
        raise ValueError("unsupported Qwen4 CPU experimental geometry or semantics")
    c["forbidden_ids"] = tuple(config[k] for k in ("image_token_id", "video_token_id", "vision_start_token_id",
                                                    "vision_end_token_id") if config.get(k) is not None)
    # There is no mask argument: PAD cannot silently be interpreted as ordinary text.
    c["forbidden_ids"] += tuple(t["pad_token_id"] for t in (config,c) if t.get("pad_token_id") is not None)
    return c


def _compute(ids, c, weights, states, pos, dtype):
    if (not isinstance(ids, torch.Tensor) or ids.device.type != "cpu" or ids.dtype != torch.long
            or ids.ndim != 2 or not 1 <= ids.shape[0] <= 4 or ids.shape[1] < 1
            or pos + ids.shape[1] > min(128, c["max_position_embeddings"])
            or int(ids.min()) < 0 or int(ids.max()) >= c["vocab_size"]
            or any((ids == k).any() for k in c["forbidden_ids"])):
        raise ValueError("CPU diagnostic requires valid unpadded text IDs, B<=4, total context<=128")
    if dtype not in (torch.float32, torch.bfloat16):
        raise ValueError("CPU diagnostic compute dtype must be float32 or bfloat16")

    def get(key):
        val = weights[key]
        if not torch.is_tensor(val) or val.device.type != "cpu":
            raise ValueError("Qwen4 CPU reference requires CPU tensors")
        is_lookup = key.rsplit(".",1)[-1] in ("ngram_heads_offsets","ngram_heads_vocab_sizes","layer_multipliers")
        if (is_lookup and val.dtype != torch.long) or (not is_lookup and val.dtype not in (torch.float32,torch.bfloat16)):
            raise ValueError("unsupported source weight dtype: "+key)
        return val

    def view(prefix, cast=True):
        def load(key):
            t = get(prefix + key)
            return t.to(dtype) if cast else t
        return load

    h = get(_PREFIX + "embed_tokens.weight")[ids].to(dtype).repeat(1, 1, c["hc_count"])
    updated = {}
    for i, kind in enumerate(c["layer_types"]):
        base = _PREFIX + f"layers.{i}."
        if i+1 in c["ple_layer_ids"]:
            key = (i, "ple")
            mix, updated[key] = _ple(h, ids, view(base+"ple."), view(base+"ple.", False), c, states.get(key))
            h = h + mix
        x, gain = _hc(h, view(base+"attn_hyper_connection."), c)
        key = (i, "attention")
        if kind == "linear_attention":
            y, updated[key] = _delta(x, view(base+"linear_attn."), c, states.get(key))
        else:
            y, updated[key] = _qsa(x, view(base+"self_attn."), c, states.get(key), pos)
        h = h + (y.unsqueeze(-2) * gain).flatten(-2)
        x, gain = _hc(h, view(base+"mlp_hyper_connection."), c)
        y = _moe(x, view(base+"mlp."), c, view(base+"mlp.", False))
        h = h + (y.unsqueeze(-2) * gain).flatten(-2)
    x = _hc(h, view(_PREFIX+"hyper_connection_mixer."), c, final=True)
    head = get("lm_head.weight")
    if tuple(head.shape) != (c["vocab_size"], c["hidden_size"]):
        raise ValueError("invalid lm_head")
    # Slice before cast: never expand a 1 GB BF16 lm_head to FP32 in one go.
    logits = torch.cat([F.linear(x, tile.to(dtype)) for tile in head.split(4096)], -1)
    return logits, updated


@torch.inference_mode()
def qwen4_text_logits_cpu(input_ids, config_dict, weights, *, dtype=torch.float32):
    """No-cache text forward; rows are independent, equal length, and unpadded."""
    logits, _ = _compute(input_ids, _config(config_dict), weights, {}, 0, dtype)
    return logits


class Qwen4TextCPUSession:
    """One text request. Each append either publishes every layer or retains all old state."""
    def __init__(self, config_dict, weights, *, dtype=torch.float32):
        self._cfg = _config(config_dict)
        self._weights = weights
        self._dtype = dtype
        self._lock = RLock()
        self._state = (0, {})
        self._closed = False

    @property
    def position(self):
        with self._lock:
            return self._state[0]

    @torch.inference_mode()
    def append(self, ids, *, expected_position):
        with self._lock:
            if self._closed or type(expected_position) is not int or expected_position != self._state[0]:
                raise ValueError("closed or stale Qwen4 CPU request")
            if not isinstance(ids, torch.Tensor) or ids.ndim != 2 or ids.size(0) != 1:
                raise ValueError("one unpadded row per request")
            pos, old = self._state
            logits, updated = _compute(ids, self._cfg, self._weights, old, pos, self._dtype)
            self._state = (pos + ids.shape[1], updated)
            return logits

    def close(self):
        with self._lock:
            self._closed = True
            self._state = (0, {})
            self._weights = None
