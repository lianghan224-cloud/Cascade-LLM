"""Physical evidence parser controls only. Synthetic metadata cannot issue live receipts."""
from copy import deepcopy
import unittest

from layer_streaming.resource_accounting import OWNERS, validate_soak
from tests import test_maturity_d3 as d3, test_maturity_soak as d1, test_native_evidence as d2
from tools.d3_observe import digest, h2d
from tools.d3_score import score
from tools.native_d2_identity import validate_work


class SoakCounters(unittest.TestCase):
    def test_invalid_fence_and_refill_counts(self):
        row = d1.diagnostic(d1.SDPA, "decode")
        self.assertEqual(d1.check(row, d1.SDPA)[-2:], (1, 3))
        for bad in (None, "", "  ", 1, row["routes"][1]["fence"]):
            row["routes"][0]["fence"] = bad
            with self.subTest(fence=bad), self.assertRaisesRegex(ValueError, "fence"):
                d1.check(row, d1.SDPA)
        snapshot = dict(schema="cascade.d1.snapshot.v1", scheduler="open", device="cpu",
                        allocator=None, card=None, rss=1000, ownership=dict.fromkeys(OWNERS, 0),
                        kv=dict(reserved_request_pages=0, live_bytes=0))
        samples = [dict(snapshot, time=t) for t in (1., 2.)]
        counts = dict(submitted=7, finished=6, cancelled=1, replacements=1,
                      failed=0, cross_page=1, mixed_lengths=1)
        self.assertEqual(validate_soak(samples, counts, gpu=False), "CPU_LIFECYCLE_ONLY")
        for n in (2, 8):
            with self.subTest(replacements=n), self.assertRaisesRegex(ValueError, "replacement"):
                validate_soak(samples, dict(counts, replacements=n), gpu=False)


class PhysicalTransfers(unittest.TestCase):
    def test_frozen_weight_plan_and_completed_copy_witnesses(self):
        from layer_streaming import ExecutionPolicy, LlamaModelAdapter
        from layer_streaming.parallel_topology import plan_pipeline_ranks, slice_pipeline_execution_plan
        from tests.test_plan import tiny_config

        cfg = tiny_config(num_hidden_layers=1, hidden_size=96, intermediate_size=130, num_attention_heads=6)
        plan = LlamaModelAdapter().build_execution_plan(cfg, ExecutionPolicy())
        rank = plan_pipeline_ranks(plan, ("cuda:0",))[0]
        local = slice_pipeline_execution_plan(plan, rank)
        original, actual = plan.as_dict(), local.as_dict()
        for layout in (original,actual):
            layout["geometry"].pop("model_id",None)
        self.assertEqual(digest(original), digest(actual))
        for mode in ("full_pinned", "pinned_staging"):
            cap, writer = d2.NativeProvenance().specimen()
            cap["entry_identity"] = dict(device="cuda:0", dtype="torch.bfloat16",
                configured_limits={"slots":1}, weight_plan_sha256=digest(original))
            cap["placement"] = dict(execution_plan=actual, slot_count=1, store_mode=mode,
                store_generation=1, runtime_instance="offline", resident={},
                streamed={u.unit_id:[t.weight_name for t in u.tensors] for u in local.units})
            tx = cap["physical_work"][0]["transfers"]
            prototype, = tx["entries"]
            tx.update(runtime_instance="offline", store_mode=mode, scope="streamed_transformer_units_only",
                      checked_physical_pcie=False, resident_units=[], actual_units=len(local.units),
                      expected_units=len(local.units), entries=[], commands=0, payload_bytes=0)
            for i, unit in enumerate(local.units):
                shards = [[t.weight_name,t.storage_region,t.host_offset,t.storage_bytes,t.device_offset]
                          for t in unit.tensors]
                commands = len(shards) if mode == "full_pinned" else 1
                size = sum(s[3] for s in shards) if mode=="full_pinned" else unit.transfer_bytes
                seq = 4*i
                source = dict(kind=mode,source_device="cpu",source_pinned=True,storage_identity_matched=True,
                              piece_count=commands,destination_device="cuda:0")
                proof = dict(copy_record=seq+1,compute_wait=seq+2,compute_record=seq+3,
                             reuse_wait=seq if i else None,ready_complete=True,free_complete=True,device="cuda:0")
                tx["entries"].append(dict(prototype,unit=unit.unit_id,shards=shards,proof=proof,source=source,
                    commands=commands,payload_bytes=size,consumers={s[0]:[((3,),2),((1,),1)] for s in shards}))
                tx["commands"] += commands
                tx["payload_bytes"] += size
            tx["counter_delta"] = [1,tx["commands"],tx["payload_bytes"]]
            tx["drain"] = dict(wait=seq+4,sync=seq+5,waited_last_free=True)
            def verify(capture):
                validate_work(capture,1,writer,13,"resident",hidden_size=96)
            verify(cap)
            for mutation, reason in (
                    (lambda t: t["entries"][0]["shards"][0].__setitem__(2,2), "shard"),
                    (lambda t: t["entries"][0]["source"].update(source_pinned=False), "source"),
                    (lambda t: t["entries"][-1]["proof"].update(reuse_wait=None), "reuse"),
                    (lambda t: t["entries"][0]["proof"].update(ready_complete=False), "completion"),
                    (lambda t: t["entries"][0]["proof"].update(compute_wait=1), "completion"),
                    (lambda t: t["counter_delta"].__setitem__(2,1), "counter"),
                    (lambda t: t["drain"].update(waited_last_free=False), "drain")):
                altered = deepcopy(cap)
                mutation(altered["physical_work"][0]["transfers"])
                with self.subTest(mode=mode, reason=reason), self.assertRaisesRegex(ValueError, reason):
                    verify(altered)

    def test_bf16_shard_and_counter_reconciliation(self):
        cap, writer = d2.NativeProvenance().specimen()
        tx = cap["physical_work"][0]["transfers"]
        tx.update(device="cuda:0", store_generation=1, payload_bytes=18432)
        copy = tx["entries"][0]
        copy.update(slot=0, payload_bytes=18432)
        copy["shards"][0][1:4] = ["bfloat16", 0, 18432]
        cap["events"][0]["operands"] = [dict(qkv=[[1,6,2,16]])]
        def verify(capture):
            validate_work(capture, 1, writer, 13, "resident", hidden_size=96)
        verify(cap)
        for field, value, reason in (("device","cpu","device"), ("slot",-1,"slot"),
                                     ("payload_bytes",1,"payload"), ("commands",1.5,"commands"),
                                     (1,"float32","shard"), (2,-2,"shard"), (3,-16,"shard"),
                                     (4,-16,"shard"), (3,2,"shard"), (3,192,"shard")):
            bad = deepcopy(cap)
            ledger = bad["physical_work"][0]["transfers"]
            entry = ledger["entries"][0]
            if type(field) is int:
                entry["shards"][0][field] = value
                if value in (2,192):
                    entry["payload_bytes"] = ledger["payload_bytes"] = value
            elif field == "slot":
                entry[field] = value
            elif field == "device":
                ledger[field] = value
            else:
                entry[field] = ledger[field] = value
            with self.subTest(field=field, value=value), self.assertRaisesRegex(ValueError, reason):
                verify(bad)


def receipts():
    runs = d3.suite()
    for run in runs:
        identity = run["identity"]
        entry = identity["entry_identity"]
        identity["executor"] = "Llama31DecodeExecutor"
        entry.update(model_type="llama", executor="layer_streaming.llama31.Llama31DecodeExecutor")
        entry["plan_sha256"] = digest({k:v for k,v in entry.items() if k != "plan_sha256"})
        for trial in [*run["warmups"], run["trial"]]:
            steps = trial["route_counter"]["work_items"]
            start = dict(cumulative_completed_copy_payload_bytes=0, failed_or_quarantined=False)
            trial["ledger"] = h2d(start, dict(start, cumulative_completed_copy_payload_bytes=steps*80),
                                  dict(embedding=steps*16, head=steps*32), 6, steps=steps)
    return runs


class DiagnosticGeometry(unittest.TestCase):
    def test_logical_three_requestwise_and_positive_gemm_extents(self):
        runs = receipts()
        diag = score(runs)["diagnostic"]["batch"]
        self.assertEqual(diag["selected_decode_widths"], [3])
        self.assertEqual(diag["physical_decode_widths"], [1]*6)
        self.assertEqual(diag["operator_calls"], dict(prefill=10, decode=6))
        for shape in ([-7,64], [0,64], [1000001,64], [3,64,256], [], [3,-3], [3,65], [3,128], [True,64]):
            bad = deepcopy(runs)
            bad[1]["trial"]["ticks"][-1]["aten"][0]["lhs"] = shape
            with self.subTest(shape=shape), self.assertRaisesRegex(ValueError, "GEMM"):
                score(bad)

    def test_consistent_but_unregistered_executor(self):
        for executor in ("independent.invalid.IncompatibleExecutor", "layer_streaming.qwen3.Qwen3DecodeExecutor"):
            runs = receipts()
            for run in runs:
                identity = run["identity"]
                entry = identity["entry_identity"]
                identity["executor"] = executor.rsplit(".",1)[-1]
                entry["executor"] = executor
                entry["plan_sha256"] = digest({k:v for k,v in entry.items() if k != "plan_sha256"})
            with self.subTest(executor=executor), self.assertRaisesRegex(ValueError, "executor"):
                score(runs)

    def test_all_bursts_reconcile_h2d_without_claiming_physical_bytes(self):
        runs = receipts()
        for index, warmup in ((1, False), (3, False), (3, True)):
            for field, value, reason in (
                    ("software_transformer_payload_bytes", -2, "component"),
                    ("head", 999996, "sum"),
                    ("software_weight_h2d_bytes_per_step", -3, "step"),
                    ("physical_pcie_bytes", 512, "physical"),
                    ("integrated_physical_pcie_bytes", 512, "physical"),
                    ("software_weight_h2d_bytes", -888, "total")):
                bad = deepcopy(runs)
                trial = bad[index]["warmups"][0] if warmup else bad[index]["trial"]
                ledger = trial["ledger"]
                if field == "head":
                    ledger = ledger["software_vocab_payload_bytes"]
                elif field == "integrated_physical_pcie_bytes":
                    ledger = trial.setdefault("pcie_link_observation", {"status":"UNKNOWN"})
                ledger[field] = value
                with self.subTest(index=index,warmup=warmup,field=field), self.assertRaisesRegex(ValueError, reason):
                    score(bad)
