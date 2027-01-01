"""Pure metadata examples. They are not model execution receipts."""
import copy
from math import sqrt
import unittest

from tools.t08_archive_cpu import checked_cpu_entries
from tools.t08_model import _required


def fixture(*, last, tied, packed):
    g = dict(layers=2, vocab=13, heads=2, kv_heads=1, hidden=4, head_dim=2, intermediate=7,
             tied=tied, qk_norm=last)
    alias = {"lm_head.weight": "model.embed_tokens.weight"} if tied else {}
    spec = dict(device="cpu", page_size=16, options=dict(fusions=[], attention_mode="bucketed_sdpa" if packed else "requestwise",
                                         dense_compute_mode="packed_live_rows" if packed else None))
    tensors, cursor = {}, 0
    for name, shape in _required(g):
        size = 2 * shape[0] * (shape[-1] if len(shape) > 1 else 1)
        tensors[name] = dict(shape=shape, offsets=[cursor, cursor+size], dtype="BF16", shard="part.safetensors")
        cursor += size
    layer = int(last)
    prefix = f"model.layers.{layer}."
    owned = {name for name in tensors if name.startswith(prefix)}
    if last:
        owned.update(("lm_head.weight", "model.norm.weight"))
    if not last or tied:
        owned.add("model.embed_tokens.weight")
    aliases = alias if last else {}
    keys = sorted(owned - aliases.keys())
    opened = dict(event="rank_open", layer_start=layer, layer_stop=layer+1, local_weights=sorted(owned))
    group = [("qkv", "self_attn", ("q_proj", "k_proj", "v_proj")),
             ("o_proj", "self_attn", ("o_proj",)),
             ("gate_up", "mlp", ("gate_proj", "up_proj")),
             ("down_proj", "mlp", ("down_proj",))]
    taps, names = [], []
    consumers = [([11, 5], 4)] if packed else [([11], 3), ([5], 1)]
    for op, bank, members in group:
        labels = [prefix + bank + "." + n + ".weight" for n in members]
        names.extend(labels)
        taps.append(dict(event="tap", point="rank_cpu_unit", layer=layer,
                         unit=f"layer_{layer:04d}.{op}", operation=op, resident=True,
                         h2d_bytes=0, consumers={n: consumers for n in labels}))
    cursor, headers = 0, {}
    for name in names + sorted(set(keys) - set(names)):
        header = tensors[name]
        start, end = header["offsets"]
        headers[name] = dict(name=name, source=name, shape=header["shape"], arena_offset=cursor,
                             nbytes=end-start, data_offsets=[start, end], dtype="torch.bfloat16", shard=header["shard"])
        cursor += end-start
    opened["host_weight_bytes"] = cursor
    loaded = dict(event="rank_load", mode="cpu_resident", aliases=aliases.copy(), weights=[headers[n] for n in keys],
                  live_allocations=None, resident_load=None, placement=None)
    start = dict(event="stage_start", phase="prefill", ids=[11, 5], lengths=[3, 1], starts=[0, 4], epochs=[1, 2],
                 head_rows=[2, 3], input_end_rows=[2, 3])
    rows = [opened, loaded,
            dict(event="admitted", request_id=11, epoch=1, prompt_length=3),
            dict(event="admitted", request_id=5, epoch=2, prompt_length=5), start]

    def project(operation, shape):
        head = operation == "lm_head"
        n, k = shape
        lengths = [1, 1] if head else [3, 1]
        owners = start["ids"]
        groups = [(owners, lengths)] if packed else [([i], [q]) for i, q in zip(owners, lengths)]
        for ids, counts in groups:
            m = sum(counts)
            dims = [m] if head else [1, m]
            rows.append(dict(event="gemm", operation=operation, layer=None if head else layer,
                             phase="prefill", mode="packed_live_rows" if packed else "requestwise",
                             logical_width=2, owner_ids=ids, rows_per_owner=counts,
                             b=None if head else 1, t=None if head else m, m=m, n=n, k=k,
                             input_shape=dims+[k], weight_shape=[n, k], output_shape=dims+[n],
                             device="cpu", dtype="torch.bfloat16", storage="resident" if head else None,
                             vocab_start=0 if head else None))

    provider = "legacy_gather_sdpa_reference"
    route = dict(layer=0, request_ids=[11, 5], engine=provider, configured_provider=provider,
                 dispatcher_backend=provider, dispatcher_selected=provider, engine_invoked=True,
                 execution_path="paged_dispatcher", fallback=False, fallback_reason="unavailable",
                 route_result="engine_returned", status="completed", unresolved_error=False,
                 error="unavailable", fence_pending=False, completion_fence_id="unavailable",
                 workload="short_suffix", request_id="unavailable", kv_length="unavailable",
                 host_execute_ms=0.125, session_id="unavailable", token_step="unavailable",
                 attention_call_id="unavailable", residency_path="unavailable", cold_page_migration="unavailable")
    for (_, bank, members), tap in zip(group, taps):
        for op in members:
            project(op, tensors[prefix+bank+"."+op+".weight"]["shape"])
        if tap["operation"] == "qkv":
            if packed:
                for j, rid, p, q, valid, kind in ((1, 5, 4, 1, 10, "none"), (0, 11, 0, 3, 12, "causal")):
                    k = p + q
                    query, key = [1, 2, q, 2], [1, 2, k, 2]
                    rows.append(dict(event="attention_group", layer=layer, backend="cpu", indices=[j],
                                batch_size=1, phase="prefill", owner_ids=[rid], positions=[p], q_lengths=[q],
                                kv_lengths=[k], groups=2, q_shape=query, output_shape=query, k_shape=key,
                                v_shape=key, mask_kind=kind, is_causal=not p, mask_shape=None,
                                kv_alignment_columns=0, mask_bytes=0, q_padding_tokens=0, kv_padding_tokens=0,
                                logical_score_elements=2*q*k, physical_score_elements=2*q*k,
                                valid_score_elements=valid, extra_score_elements=0, scale=1/sqrt(2),
                                kv_gather_bytes=8*k, gqa_expansion_bytes=16*k, workspace_bytes=267218))
            else:
                for i, p, q in ((11, 0, 3), (5, 4, 1)):
                    shape = [1, 2, p+q, 2]
                    rows.append(dict(event="tap", point="rank_sdpa", layer=layer, owner_id=i, start=p,
                                     length=q, visible=p+q, dtype="torch.bfloat16", provider=provider,
                                     phase="prefill", shape=shape, q_shape=shape, k_shape=shape, v_shape=shape,
                                     masked=bool(p), is_causal=not p, padding=[p, 0, 0]))
            rows.append(dict(event="attention_route", layer_global=layer, route=route, route_id=1))
        rows.append(tap)
    if last:
        project("lm_head", [13, 4])
    rows.append(dict(event="stage_done"))
    return rows, spec, dict(geometry=g, tensors=tensors, aliases=alias)


def find(rows, name):
    return next(r for r in rows if r.get("point", r["event"]) == name)


class CPUArchive(unittest.TestCase):
    def test_load_and_consume(self):
        for last in (False, True):
            for tied in (False, True):
                for packed in (False, True):
                    rows, spec, manifest = fixture(last=last, tied=tied, packed=packed)
                    with self.subTest(last=last, tied=tied, packed=packed):
                        self.assertEqual(list(checked_cpu_entries(iter(rows), spec, manifest)), rows)

    def test_nested_rejections(self):
        original, spec, manifest = fixture(last=True, tied=True, packed=True)
        for name, change in (
            ("foreign alias", lambda x: x[1]["aliases"].update(prior_policy="unknown")),
            ("missed alias", lambda x: x[1]["aliases"].clear()),
            ("extra consumer", lambda x: find(x, "rank_cpu_unit")["consumers"].update(prior_policy="unknown")),
            ("changed owner", lambda x: find(x, "stage_start").update(ids=[5, 11], epochs=[2, 1])),
            ("changed logical M", lambda x: find(x, "stage_start").update(lengths=[4, 1])),
            ("header", lambda x: x[1]["weights"][0].update(data_offsets=[0, 1])),
            ("offset", lambda x: x[1]["weights"][0].update(arena_offset=True)),
            ("foreign rank", lambda x: x[0]["local_weights"].append("other")),
            ("order", lambda x: x[1]["weights"].reverse()),
            ("device", lambda x: find(x, "rank_cpu_unit").update(resident=1)),
            ("extra unit", lambda x: x.insert(-1, find(x, "rank_cpu_unit"))),
            ("missing unit", lambda x: x.remove(find(x, "rank_cpu_unit"))),
            ("transfer", lambda x: find(x, "rank_cpu_unit").update(point="rank_transfer")),
        ):
            with self.subTest(name=name), self.assertRaises(ValueError):
                rows = copy.deepcopy(original)
                change(rows)
                list(checked_cpu_entries(iter(rows), spec, manifest))

    def test_route_order_and_scalar_owner(self):
        from tools.t08_event_fields import validate_route
        rows, spec, manifest = fixture(last=True, tied=True, packed=True)
        record = find(rows, "attention_route")
        for seq in (True, 1.0, 0, 2):
            record["route_id"] = seq
            with self.subTest(seq=seq), self.assertRaises(ValueError):
                list(checked_cpu_entries(iter(rows), spec, manifest))
        record["route_id"] = 1
        r = record["route"]
        provider = r["engine"]
        for phase, start, length, workload in (("prefill", 0, 1, "full_prefill"),
                                                 ("prefill", 2, 1, "short_suffix"),
                                                 ("prefill", 3, 4, "short_suffix"),
                                                 ("prefill", 1, 5, "chunked_prefill"),
                                                 ("decode", 7, 1, "decode")):
            ticket = dict(ids=[1], phase=phase, starts=[start], lengths=[length])
            sample = dict(r, request_ids=[1], request_id=1, kv_length=start+length, workload=workload)

            def check(**updates):
                validate_route(dict(sample, **updates), ticket, 0, provider, provider, cpu=True)

            check()
            check(host_execute_ms=0)
            for key, value in (("request_id", True), ("request_ids", [True]), ("request_id", "unavailable"),
                               ("kv_length", "unavailable"), ("kv_length", True), ("kv_length", start+length+1),
                               ("kv_length", float(start+length)), ("host_execute_ms", float("nan")),
                               ("host_execute_ms", float("inf"))):
                with self.subTest(key=key, value=value, length=length), self.assertRaises(ValueError):
                    check(**{key:value})

    def test_operator_receipts(self):
        original, spec, manifest = fixture(last=False, tied=False, packed=True)
        for event, key, value in (
            ("attention_route", "fallback", True),
            ("attention_route", "fallback_reason", "unsupported"),
            ("attention_route", "unresolved_error", True),
            ("attention_route", "error", "unexpected"),
            ("attention_route", "workload", "chunked_prefill"),
            ("attention_route", "request_ids", [5, 11]),
            ("attention_route", "request_id", 11),
            ("attention_route", "kv_length", 3),
            ("attention_route", "token_step", 1),
            ("attention_route", "session_id", "other"),
            ("attention_route", "attention_call_id", "op"),
            ("attention_route", "residency_path", "local"),
            ("attention_route", "cold_page_migration", False),
            ("attention_route", "completion_fence_id", "gpu"),
            ("attention_route", "host_execute_ms", False),
            ("attention_route", "host_execute_ms", -1),
            ("attention_group", "backend", "flash"),
            ("attention_group", "positions", [0, 0]),
            ("attention_group", "kv_lengths", [3, 4]),
            ("attention_group", "q_shape", [1, 2, 5, 2]),
            ("attention_group", "scale", 0.5),
            ("attention_group", "workspace_bytes", 267217),
            ("attention_group", "kv_alignment_columns", 1),
            ("attention_group", "is_causal", True),
            ("attention_group", "valid_score_elements", 9),
            ("attention_group", "gqa_expansion_bytes", 0),
            ("gemm", "device", "cuda:0"),
            ("gemm", "dtype", "torch.float16"),
            ("gemm", "m", True),
            ("gemm", "owner_ids", [5, 11]),
        ):
            with self.subTest(event=event, key=key), self.assertRaises(ValueError):
                rows = copy.deepcopy(original)
                row = find(rows, event)
                (row["route"] if event == "attention_route" else row)[key] = value
                list(checked_cpu_entries(iter(rows), spec, manifest))

    def test_requestwise_receipts(self):
        original, spec, manifest = fixture(last=True, tied=False, packed=False)
        for key, value in (("visible", 1), ("masked", False), ("is_causal", True),
                           ("padding", [0, 0, 0]), ("q_shape", [1, 2, 1, 2]),
                           ("phase", "decode"), ("provider", "fallback")):
            with self.subTest(key=key), self.assertRaises(ValueError):
                rows = copy.deepcopy(original)
                next(row for row in rows if row.get("owner_id") == 5)[key] = value
                list(checked_cpu_entries(iter(rows), spec, manifest))
