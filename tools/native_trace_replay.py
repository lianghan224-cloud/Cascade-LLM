"""Replay detached HF operands, without a checkpoint or model invocation."""
import json

import torch
import torch.nn.functional as F

from tools.native_trace_io import Record, digest, dump, load, require, schedule, tokens
from tools.native_trace_paged import EXACT, GATHER, bind, equal, observe_cache, routes, runtime


def differences(x, ref):
    require(x.shape == ref.shape and x.dtype == ref.dtype, "incompatible rows")
    a, b = x.float(), ref.float()
    require(torch.isfinite(a).all() and torch.isfinite(b).all(), "non-finite trace")
    diff = (a - b).abs()

    def first(mask):
        if mask.any():
            idx = tuple(mask.nonzero()[0].tolist())
            return dict(index=idx, observed=float(a[idx]), reference=float(b[idx]))

    outside = diff > 0.05 + 0.05 * b.abs()
    return dict(first=first(x != ref), first_outside=first(outside), max_abs=float(diff.max()),
                unequal=int((x != ref).sum()), outside=int(outside.sum()))


def dense(q, k, v, start):
    h, hk = q.shape[1], k.shape[1]
    query = q.transpose(0, 1)[None].contiguous()
    key, value = [x.repeat_interleave(h // hk, 1).transpose(0, 1)[None].contiguous()
                  for x in (k, v)]
    visible = torch.arange(len(k))[None, :] <= torch.arange(start, start + len(q))[:, None]
    mask = visible if start and len(q) > 1 else None
    sdpa = F.scaled_dot_product_attention(
        query, key, value, attn_mask=mask, is_causal=not start and len(q) > 1,
        scale=q.shape[-1] ** -0.5,
    )
    # Explicit mathematical control. No paged backend, SDPA or Flash dispatch.
    scores = query.double() @ key.double().transpose(-1, -2) / q.shape[-1] ** 0.5
    weights = scores.masked_fill(~visible, -torch.inf).softmax(-1)
    high = weights @ value.double()
    return tokens(sdpa), tokens(high).to(q.dtype)


@torch.inference_mode()
def feed(case, geometry, q, k, v, provider):
    """Replay Prefill and the very first Decode from the same verified KV prefix."""
    h, hk, _ = geometry
    record = Record(case["id"], provider, 0)
    history = {}
    with runtime(case, geometry, provider, 1) as kv:
        request = kv.create_request(len(q) + 1, 1)
        for start, phase, ids in schedule(case, case["chunk"]):
            end = start + len(ids)
            record.step(start, phase, ids)
            cache = bind(kv, request, phase, len(ids))
            pos = cache.create_work_positions("cpu")
            queries = q[start:end]
            with observe_cache(cache, record, history, provider):
                cache.append_only(0, k[start:end].transpose(0, 1)[None],
                                  v[start:end].transpose(0, 1)[None])
                out = cache.attend(0, queries.transpose(0, 1)[None],
                                   kv_groups=h // hk, position_ids=pos)
            equal(record.extra[f"step{start}.query"], queries, "replay Q")
            sdpa, high = dense(queries, k[:end], v[:end], start)
            record.row("observed", tokens(out))
            record.row("contiguous_sdpa", sdpa)
            record.row("fp64_to_bf16", high)
            if phase == "decode":
                break
        kv.release(request)
        record.meta["routes"] = routes(kv, provider)
    return record


def replay(root, output):
    report = json.loads((root / "report.json").read_text())
    for name in ("input.json", "hf_detail.json", "hf_detail.safetensors"):
        require(digest(root / name) == report["files"].get(name), "changed capture " + name)
    case = json.loads((root / "input.json").read_text())
    hf, meta = load(root / "hf_detail")
    h, hk, d = report["geometry"]
    layer = meta["detail_layer"]
    prefix = f"{layer}."
    q, k = hf[prefix + "rope_q"], hf[prefix + "rope_k"]
    v = hf[prefix + "v_proj"].view(-1, hk, d)
    n = len(case["prompt_ids"])
    require(q.shape == (n + len(case["forced_ids"]), h, d)
            and k.shape == v.shape == (len(q), hk, d), "corrupt replay shapes")
    require(case["id"] == meta["request"] and meta["hook_parity"], "unverified HF capture")
    equal(hf["positions"], torch.arange(len(q)), "replay positions")
    for start, phase, ids in schedule(case, n):
        end = start + len(ids)
        step = f"step{start}.sdpa_"
        equal(q[start:end], hf[step + "q"], "HF Q")
        for name, x in zip("kv", (k, v)):
            equal(x[:end].repeat_interleave(h // hk, 1), hf[step + name], "HF " + name)
    expected = hf[prefix + "pre_o"].view(-1, h, d)
    results = dict(source="HF full Prefill and first Decode", source_layer=layer,
                   input_sha256=meta["sha256"], scope="CPU BF16, shadow pack, GPU_NOT_RUN")
    output.mkdir()
    for provider in (EXACT, GATHER):
        record = feed(case, (h, hk, d), q, k, v, provider)
        record.save(output / provider)
        rows = record.tensors()
        arm = results[provider] = {}
        for name, selection in (("prefill", slice(0, n)), ("decode_1", slice(n, n + 1))):
            x = rows["observed"][selection]
            arm[name] = {ref: differences(x, tensor[selection]) for ref, tensor in
                         (("hf", expected), ("sdpa", rows["contiguous_sdpa"]),
                          ("fp64", rows["fp64_to_bf16"]))}
        arm["position_zero_gqa"] = "equal"
    if n >= 2:
        # Smallest causal prefix retaining the first nontrivial normalization.
        mini = dict(case, prompt_ids=case["prompt_ids"][:2], forced_ids=[], chunk=2)
        two = feed(mini, (h, hk, d), q[:2], k[:2], v[:2], EXACT)
        two.save(output / "two_keys")
        values = two.tensors()
        results["two_keys"] = {
            "vs_sdpa": differences(values["observed"], values["contiguous_sdpa"]),
            "vs_fp64": differences(values["observed"], values["fp64_to_bf16"]),
        }
    dump(output / "replay.json", results)
    return results
