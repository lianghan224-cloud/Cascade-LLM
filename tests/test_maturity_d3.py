"""In-memory parser fixtures only. No hardware, measurements or persisted qualifications."""
from collections import Counter
from contextlib import ExitStack
from copy import deepcopy
from itertools import accumulate
from types import SimpleNamespace
import unittest

from layer_streaming.attention.paged.native_varlen_research import SDPA, SDPA_OP, SDPA_TICK
from layer_streaming.kv.cuda_writer import writer_identity
from tools.d3_observe import digest
from tools.d3_operand_proof import attach, event_witness
from tools.d3_score import card_source_identity, route_ok, score
from tools.native_varlen_evidence import NAME, PREFILL, TICK, VARLEN_OP


GEOMETRY = [4, 2, 16]
LEAF = "aten::_scaled_dot_product_attention_math"
REQUESTS = [dict(id=str(i), input_ids=list(range(2+i)), max_new_tokens=2) for i in range(1, 4)]


def synthetic_identity():
    sha = digest("synthetic only")
    limits = dict(max_queued=4, max_active=3, max_batch_size=3, prefill_chunk_tokens=3,
                  max_context_tokens=32, max_work_item_tokens=9, max_work_item_requests=3)
    entry = dict(schema="cascade.entry.v1", profile=SDPA, production_admitted=False,
                 dtype="torch.bfloat16", device="cuda:0", native=dict(sm="sm86"),
                 writer=writer_identity("sm86"), phase_providers=dict(prefill=PREFILL, decode=SDPA),
                 checkpoint_sha256=digest(dict(weights=sha, config=sha, tokenizer=sha)),
                 weights_sha256=sha, model_config_sha256=sha, tokenizer_sha256=sha,
                 logical_weight_layout_sha256=sha, weight_plan_sha256=sha, effective_limits=limits,
                 model_type="llama", executor="layer_streaming.llama31.Llama31DecodeExecutor",
                 runtime="layer_streaming.mixed_runtime.MixedDtypeRuntime")
    entry["plan_sha256"] = digest(entry)
    uid = "GPU-11111111-1111-1111-1111-111111111111"
    card = dict(uuid=uid, name="synthetic", sm=[8, 6], driver="synthetic", physical_vram_bytes=1 << 30,
                nvidia_smi_mib=1024, cuda_visible_bytes=1 << 30,
                physical_source="NVML whole device total bytes; UUID cross-checked with nvidia-smi")
    auth = dict(scope="SHARED", mode="direct", session_id="b"*32, policy_sha256=sha, node="test",
                uuid=uid, name="synthetic", sm="sm86", visible_count=1, pci="00000000:17:00.0",
                driver=dict(driver_version=12100, pci="0000:17:00.0", gpu_uuid="1"*32))
    weights = dict(unique_weight_bytes=128, method="actual_loaded_cpu_tensors_sha256",
                   binding_content_sha256=sha, logical_content_sha256=sha,
                   unique_payload_multiset_sha256=sha, dtype_bytes={"torch.bfloat16": 128},
                   unique_tensors=2, logical_tensors=2)
    inv = dict(frozen_files_sha256=sha, payload_bytes=128, tensors=2, roles=2,
               named_bindings_sha256=sha, role_payload_sha256=sha, payload_multiset_sha256=sha)
    return dict(device_type="cuda", card=card, device_authorization=auth, entry_identity=entry,
                torch="synthetic", cuda_build="synthetic", layer_count=2, attention_geometry=GEOMETRY,
                source_sha256=sha, manifest_sha256=sha, host_machine_fingerprint=sha, torch_build_sha256=sha,
                weights=weights, weight_inventory=inv, config_sha256=sha, runtime="MixedDtypeRuntime",
                executor="Llama31DecodeExecutor", linear_geometry=[64, 128],
                actual_scheduler_controls=list(limits.values()))


def binding(phase, n):
    p = SDPA if phase == "decode" else PREFILL
    return [SDPA, p, "native_decode" if phase == "decode" else "configured_prefill", False, "cuda_event",
            p, p, phase, n, SDPA_TICK, SDPA_OP, 1, n]


def trial(batch, diagnostic):
    rows = []
    owners = []
    ticks, routes, schedule = [], [], []
    widths, calls = Counter(), Counter()
    for rid, request in enumerate(REQUESTS, 1):
        first = rid if batch else 2*rid-1
        start = 0 if batch else 4*(rid-1)
        rows.append(dict(request_id=rid, server_request_id=rid, sample_id=request["id"], status="finished",
                         error=None, handler_interval=[first, first+(3 if batch else 1)],
                         token_ids=[rid, 0], token_delivered=[start+1, start+2], start=start, end=start+3,
                         ttft=1, tpot=1, queue_seconds=0.5))
        owners.append(dict(request_id=rid, prefill=request["input_ids"], decode=[rid],
                           prefill_chunks=1 if rid==1 else 2))

    def step(phase, ids, qs, ss):
        index, n = len(schedule), len(ids)
        step_data = dict(phase=phase, request_ids=ids, input_lengths=qs, sequence_lengths=ss)
        schedule.append(dict(**deepcopy(step_data), layers=[0, 1]))
        b = binding(phase, n)
        widths[phase, n] += 1
        calls[tuple(b)] += 2
        if not diagnostic:
            return
        operands, leaves = [], []
        workload = "decode" if phase == "decode" else "full_prefill" if qs == ss else "short_suffix"
        for layer in range(2):
            routes.append(dict(tick=index, layer=layer, request_ids=list(ids), path="paged_dispatcher",
                               engine_invoked=True, status="submitted", fallback=None, binding=list(b),
                               engine=b[1], dispatcher_backend=b[1], dispatcher_selected=b[1], workload=workload))
            for rid, q, s in zip(ids, qs, ss):
                shapes = [[1, 4, i, 16] for i in (q, s, s)]
                operands.append(dict(layer=layer, owners=[rid], leaf="gather", qkv=shapes))
                leaves.append(dict(layer=layer, op=LEAF, shapes=deepcopy(shapes), sdpa_input=deepcopy(shapes)))
        aten = [dict(op="aten::mm", lhs=[sum(qs), 64], calls=2),
                dict(op=SDPA_OP, lhs=[], calls=n*2), dict(op=LEAF, lhs=[], calls=n*2)]
        ticks.append(dict(**step_data, selected_width=n, operands=operands, leaf_events=leaves, aten=aten,
                          host_dispatch_collector="torch.autograd.profiler_legacy.profile.cpu"))

    for ids in ([[2, 3, 1]] if batch else [[1], [2], [3]]):
        step("prefill", ids, [3]*len(ids), [3]*len(ids))
        suffix = [i for i in ids if i > 1]
        if suffix:
            step("prefill", suffix, [i-1 for i in suffix], [i+2 for i in suffix])
        step("decode", ids, [1]*len(ids), [i+3 for i in ids])
    return dict(requests=rows, wall_seconds=rows[-1]["end"], offered_concurrency=3,
                observed_http_concurrency=3 if batch else 1, work_owners=owners, executed_schedule=schedule,
                route_counter=dict(rows=[[*b, c] for b, c in calls.items()], work_items=len(schedule),
                                   phase_widths=[[*key, n] for key, n in widths.items()], invalid=0),
                ticks=ticks, routes=routes, cuda_events_completed=2*len(schedule),
                resources=dict(whole_card_sampled_peak_bytes=256, torch_process_allocated_peak_bytes=128,
                               torch_process_reserved_peak_bytes=192, host_rss_sampled_peak_bytes=1024,
                               whole_card_samples=2, host_rss_samples=2, whole_card_sampling_errors=[]),
                ledger=dict(physical_pcie_bytes=None, software_weight_h2d_bytes_per_output_token=128,
                            software_transformer_payload_bytes=512, software_vocab_payload_bytes={"head":256},
                            software_weight_h2d_bytes_per_step=768/len(schedule), software_weight_h2d_bytes=768))


def suite():
    return [dict(schema="cascade.d3.receipt.v1", status="ok", identity=synthetic_identity(),
                 process_run_id=f"synthetic-{batch}-{i}", repeat_id=str(i),
                 arm="batch" if batch else "sequential", mode="diagnostic" if i == 0 else "timing",
                 workload=dict(schema="cascade.d3.workload.v1", requests=REQUESTS),
                 workload_file_sha256=digest(REQUESTS), warmups=[trial(batch, False) for _ in range(2)],
                 after_load=dict(host_process_lifetime_peak_bytes=1024, cuda_process_allocated_peak_bytes=128,
                                 cuda_process_reserved_peak_bytes=192),
                 trial=trial(batch, i == 0)) for i in range(4) for batch in (False, True)]


class TestMaturityD3(unittest.TestCase):
    def test_complete_parser_no_packed_or_exclusive_claim(self):
        report = score(suite())
        diag = report["diagnostic"]["batch"]
        self.assertEqual(diag["selected_decode_widths"], [3])
        self.assertEqual(diag["physical_decode_widths"], [1]*6)
        self.assertEqual(diag["physical_prefill_widths"], [1]*10)
        self.assertEqual(diag["operator_calls"], dict(prefill=10, decode=6))
        self.assertTrue(report["scheduled_multi_request_decode"])
        self.assertEqual(report["observation_scope"], "SHARED")
        self.assertFalse(report["physical_multi_request_decode"])
        self.assertFalse(report["hardware_speedup_claim"])
        self.assertFalse(report["exclusive_claim"])

    def test_legacy_packed_decode_stays_separate_and_shared(self):
        records = suite()
        def legacy(b):
            n = b[8]
            b[0] = NAME
            if b[7] == "decode":
                b[1] = b[5] = b[6] = NAME
                b[9:13] = [TICK, VARLEN_OP, n, 1]
            else:
                b[9:13] = [None]*4
        for raw in records:
            raw["scope"] = "SHARED"
            identity = raw["identity"]
            identity.pop("device_authorization")
            entry = identity["entry_identity"]
            entry.update(profile="native_varlen_research", phase_providers=dict(prefill=PREFILL, decode=NAME))
            entry["plan_sha256"] = digest({k:v for k,v in entry.items() if k != "plan_sha256"})
            for t in [*raw["warmups"], raw["trial"]]:
                t.pop("executed_schedule")
                for b in t["route_counter"]["rows"]:
                    legacy(b)
                for route in t["routes"]:
                    legacy(route["binding"])
                    p = route["binding"][1]
                    route.update(dispatcher_selected=p, dispatcher_backend=p, engine=p)
                for tick in t["ticks"]:
                    if tick["phase"] == "prefill":
                        continue
                    ids, ss = tick["request_ids"], tick["sequence_lengths"]
                    n = len(ids)
                    operands = [[n, 4, 16], [sum(ss), 4, 16], [sum(ss), 4, 16]]
                    offsets = [[n+1], [n+1]]
                    tick.update(aten=[tick["aten"][0], dict(op=VARLEN_OP, lhs=[], calls=2)],
                                operands=[dict(layer=i, owners=ids, leaf=VARLEN_OP, qkv=operands,
                                               offsets=offsets, cuq=list(range(n+1)),
                                               cuk=list(accumulate([0, *ss]))) for i in range(2)],
                                leaf_events=[dict(layer=i, op=VARLEN_OP, shapes=operands+offsets) for i in range(2)])
        report = score(records)
        self.assertEqual(report["diagnostic"]["batch"]["physical_decode_widths"], [3, 3])
        self.assertTrue(report["physical_multi_request_decode"])
        self.assertFalse(report["hardware_speedup_claim"])
        records[1]["trial"]["ticks"][-1]["operands"][1]["cuk"][-1] += 1
        with self.assertRaisesRegex(ValueError, "offsets"):
            score(records)

    def test_provider_contracts_do_not_cross(self):
        varlen = [NAME, NAME, "native_decode", False, "cuda_event", NAME, NAME, "decode", 3, TICK, VARLEN_OP, 3, 1]
        practical = binding("decode", 3)
        for provider, good, bad in ((NAME, varlen, practical), (SDPA, practical, varlen)):
            pair = dict(prefill=PREFILL, decode=provider)
            self.assertEqual(route_ok(good, pair), "decode")
            for b in (bad, good[:9]+bad[9:], good[:9]+[None]*4):
                with self.assertRaises(ValueError):
                    route_ok(b, pair)
        for phase in ("prefill", "decode"):
            for k, value in ((11, 3), (12, 1), (11, True), (9, TICK)):
                row = binding(phase, 3)
                row[k] = value
                with self.assertRaises(ValueError):
                    route_ok(row, dict(prefill=PREFILL, decode=SDPA))

    def test_identity_rejects_drift_with_recomputed_plan(self):
        for key, field, value in (("device_authorization", "visible_count", 2), ("device_authorization", "scope", "EXCLUSIVE"),
                                  ("device_authorization", "pci", "0000:18:00.0"), ("card", "sm", [8, 9]),
                                  ("entry_identity", "profile", "native_varlen_research"), ("entry_identity", "writer", {}),
                                  ("entry_identity", "weights_sha256", "0"*64), ("entry_identity", "runtime", "test.Other"),
                                  ("weight_inventory", "role_payload_sha256", "0"*64),
                                  ("weights", "unique_payload_multiset_sha256", "0"*64)):
            ident = synthetic_identity()
            ident[key][field] = value
            entry = ident["entry_identity"]
            entry["plan_sha256"] = digest({k:v for k,v in entry.items() if k != "plan_sha256"})
            with self.subTest(key=key, field=field), self.assertRaises(ValueError):
                card_source_identity(ident)
        records = suite()
        for raw in records:
            ident = raw["identity"]
            entry = ident["entry_identity"]
            entry["effective_limits"]["max_batch_size"] = ident["actual_scheduler_controls"][2] = 2
            entry["plan_sha256"] = digest({k:v for k,v in entry.items() if k != "plan_sha256"})
        with self.assertRaisesRegex(ValueError, "scheduler limits"):
            score(records)

    def test_bad_diagnostic_or_timing_never_votes(self):
        for change in (
                lambda t: t["ticks"][0]["operands"].reverse(),
                lambda t: t["ticks"][1]["leaf_events"][0]["shapes"][2].__setitem__(2, 77),
                lambda t: t["ticks"][-1]["leaf_events"][0].pop("sdpa_input"),
                lambda t: t["ticks"][-1]["operands"][0].update(owners=[1]),
                lambda t: t["ticks"][-1]["leaf_events"].pop(),
                lambda t: t["ticks"][-1]["aten"][1].update(calls=2),
                lambda t: t["ticks"][0]["aten"][2].update(calls=4),
                lambda t: t["routes"][0].update(workload="decode"),
                lambda t: t["routes"][0].update(dispatcher_backend=NAME),
                lambda t: t["routes"][0].update(fallback="fallback"),
                lambda t: t["routes"].reverse(),
                lambda t: t["executed_schedule"][-1]["layers"].reverse(),
                lambda t: t["executed_schedule"][-1]["sequence_lengths"].reverse(),
                lambda t: t["executed_schedule"][1]["request_ids"].reverse(),
                lambda t: t["route_counter"]["rows"][-1].__setitem__(12, 1),
                lambda t: t.update(cuda_events_completed=1)):
            records = suite()
            change(records[1]["trial"])
            with self.subTest(line=change.__code__.co_firstlineno), self.assertRaises(ValueError):
                score(records)
        for item in ("warmups", "trial"):
            records = suite()
            t = records[-1][item]
            if item == "warmups":
                t = t[0]
            t["executed_schedule"][0]["request_ids"][0] = 1234
            with self.assertRaises(ValueError):
                score(records)

    def test_sdpa_parent_and_nested_flash(self):
        marker = SimpleNamespace(name="cascade.d3.layer.2")
        shapes = [[1, 4, 1, 16], [1, 4, 4, 16], [1, 4, 4, 16]]
        root = SimpleNamespace(name=SDPA_OP, cpu_parent=marker, input_shapes=shapes)
        leaf = SimpleNamespace(name="aten::_scaled_dot_product_flash_attention", cpu_parent=root, input_shapes=shapes)
        child = SimpleNamespace(name=VARLEN_OP, cpu_parent=leaf, input_shapes=[])
        self.assertEqual(event_witness(leaf)["sdpa_input"], shapes)
        self.assertTrue(event_witness(child)["flash_parent"])
        records = suite()
        tick = records[1]["trial"]["ticks"][-1]
        root.input_shapes = leaf.input_shapes = tick["operands"][0]["qkv"]
        marker.name = "cascade.d3.layer.0"
        tick["leaf_events"][:1] = [event_witness(leaf), event_witness(child)]
        tick["aten"][-1]["calls"] -= 1
        for op in (leaf.name, VARLEN_OP):
            tick["aten"].append(dict(op=op, lhs=[], calls=1))
        self.assertEqual(score(records)["diagnostic"]["batch"]["operator_calls"]["decode"], 6)
        tick["leaf_events"][1].pop("flash_parent")
        with self.assertRaisesRegex(ValueError, "outside Gather"):
            score(records)

    def test_cpu_hook_binds_true_owner_views_in_both_phases(self):
        import torch
        import torch.nn.functional as F
        def attend(states, idx, q, ql, *, phase):
            for i, v in enumerate(q.split(ql)):
                key = torch.ones(1, 4, 4+i, 16, dtype=q.dtype)
                query = v.transpose(0, 1).unsqueeze(0)
                F.scaled_dot_product_attention(query.clone() if bad else query, key, key)
        kv = SimpleNamespace(dispatcher=SimpleNamespace(provider_name=SDPA), attend=attend)
        states = [SimpleNamespace(request_id=i) for i in (2, 1)]
        with ExitStack() as stack:
            attach(stack, kv, lambda: row, torch.device("cpu"))
            for phase, qs in (("prefill", [2, 3]), ("decode", [1, 1])):
                row = dict(request_ids=[2, 1], phase=phase, input_lengths=qs, operands=[])
                q = torch.ones(sum(qs), 4, 16, dtype=torch.bfloat16)
                bad = False
                kv.attend(states, 0, q, qs, phase=phase)
                self.assertEqual([v["owners"] for v in row["operands"]], [[2], [1]])
                self.assertEqual([v["qkv"][0] for v in row["operands"]], [[1, 4, n, 16] for n in qs])
                bad = True
                with self.assertRaisesRegex(ValueError, "exact view"):
                    kv.attend(states, 0, q, qs, phase=phase)
