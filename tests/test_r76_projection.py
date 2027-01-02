"""Deterministic CPU controls for real B1 admission and cuBLASLt descriptor selection.

The scheduler and small PyTorch tensors are real. Device capability, library
responses and launch counts are simulations, never GPU qualifications.
"""
from contextlib import ExitStack, nullcontext
from dataclasses import replace
from importlib.metadata import PackageNotFoundError
from random import Random
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import Mock, patch

import torch

from layer_streaming import ContinuousBatchScheduler, SamplingConfig
from layer_streaming import grouped_projection as gp, input_bmm
from layer_streaming.batch_schedule import WorkItemMeta
from layer_streaming.kv import PagedKVRuntime
from layer_streaming.kv_policy import KVPolicy
from tools.qwen_single_cuda_service import (
    GenericServiceLimits, SingleRequestWorkRuntime, validate_qwen_service_args,
)


class ProjectionBudget(TestCase):
    def test_actual_admission_reserves_first_output_before_deciding_fragment(self):
        # Hold the input constant. Change only the chunk ceiling.
        for pages in (1, 2, 3, 9):
            capacity = 16 * pages
            prompt = [2] * (capacity - 1)
            for q in (capacity - 2, capacity - 1, capacity):
                with self.subTest(capacity=capacity, chunk=q), PagedKVRuntime(
                        layer_count=1, num_query_heads=2, num_kv_heads=1, head_dim=4,
                        page_count=pages, page_size=16, device="cpu", dtype=torch.bfloat16,
                        policy=KVPolicy(attention_backend="reference_paged_exact"), allow_reference=True) as kv:
                    runtime = SingleRequestWorkRuntime(NS(device=torch.device("cpu")), q)
                    executor = NS(top_k=2, kv_cache=None,
                                  config=NS(vocab_size=16, max_position_embeddings=capacity))
                    sched = ContinuousBatchScheduler.scheduled(
                        kv, executor, runtime, max_queued=1, max_active=1, max_batch_size=1,
                        prefill_chunk_tokens=q, max_context_tokens=capacity)
                    try:
                        for bad, count in ((prompt, 0), (prompt, 2), (prompt + [1], 1)):
                            with self.assertRaises(ValueError):
                                sched.submit(1, bad, SamplingConfig(max_new_tokens=count))
                        sched.submit(1, prompt, SamplingConfig(max_new_tokens=1))
                        self.assertEqual(sched.admit(), [1])
                        chosen, tokens, positions = sched._choose(sched.active)
                        cache = sched._work_cache(chosen, tokens, positions)
                        self.assertEqual(list(tokens[0]), prompt[:q])
                        self.assertEqual(cache.prompt_lengths, (len(prompt),))
                        self.assertEqual(cache.work_item_meta.query_lengths, (len(tokens[0]),))
                        partial = len(tokens[0]) < len(prompt)
                        self.assertEqual(GenericServiceLimits(capacity, q).projection_workspace_bytes,
                                         gp.WORKSPACE_PER_STREAM if partial else 0)
                        self.assertEqual(gp.prompt_fragment(cache.work_item_meta, cache.prompt_lengths,
                                                          (1, len(tokens[0]), 33), capacity),
                                         (len(prompt),) if partial else None)
                    finally:
                        sched.close()
                    self.assertFalse(kv.request_table)

    def test_single_queue_rejects_noninteger_capacity_and_control_aliases(self):
        p = NS(error=Mock(side_effect=ValueError("invalid options")))
        args = dict(mode="single", device="cuda", host="127.0.0.1", devices=None, layer_counts=None,
                    aligned_bf16=False, resident_lm_head=False, requestwise_numerics=False, expert_cache_mib=0,
                    gpu_memory_budget_mib=None, chat_template_date=None, kv_attention_backend="generic_cuda",
                    kv_prefill_backend="gather_sdpa_prefill", max_active=1, max_batch_size=1,
                    max_queued=1, page_size=16, page_count=1, prefill_chunk_tokens=1)
        with patch.dict("os.environ", {}, clear=True):
            self.assertEqual(validate_qwen_service_args(NS(**args), p), GenericServiceLimits(16, 1))
            for field in ("max_active", "max_batch_size", "max_queued", "page_count", "prefill_chunk_tokens"):
                for value in (True, 1.0, 0):
                    with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                        validate_qwen_service_args(NS(**dict(args, **{field: value})), p)

    def test_generated_fragments_restore_the_same_input_and_keep_decode_distinct(self):
        seed = 760203
        gen = Random(seed)
        for chunk in (1, 2, 3, 7, 14, 15, 16, 17, 31, 32):
            for tail in (0, 1, 2, 3):
                p, k, n = 2 * chunk + tail, gen.randrange(3, 38), gen.randrange(3, 42)
                rows = torch.arange(p*k).reshape(1, p, k).remainder(3).double() - 1
                w = torch.arange(k*n).reshape(n, k).remainder(5).double() - 2
                outputs = []
                with self.subTest(seed=seed, p=p, chunk=chunk, k=k, n=n):
                    for start in range(0, p, chunk):
                        x = rows[:, start:start+chunk]
                        meta = WorkItemMeta("prefill", ("a",), (start,), (x.size(1),), ((9, start),))
                        self.assertEqual(gp.prompt_fragment(meta, (p,), x.shape, p+1), (p,))
                        outputs.append(x @ w.T)
                    self.assertTrue(torch.equal(torch.cat(outputs, 1), rows @ w.T))
                    decode = replace(meta, phase="decode", starts=(p,), query_lengths=(1,))
                    self.assertIsNone(gp.prompt_fragment(decode, None, (1, 1, k), p+1))
                    for length, shape in (((p,), (1, 1, k)), (None, (1, 1, 0)), (None, (1, 1, 2**31)),
                                          (None, (True, True, k)), (None, None), (None, (1, 1, 1.0))):
                        with self.assertRaises(ValueError):
                            gp.prompt_fragment(decode, length, shape, p+1)

    def test_gqa_projection_widths_and_abi_types(self):
        for kv in (1, 2, 3, 5):
            for ratio in (1, 2, 3, 4):
                for dim in (16, 32, 48, 128):
                    g = NS(num_attention_heads=kv*ratio, num_key_value_heads=kv,
                           head_dim=dim, intermediate_size=dim*kv+1)
                    plain = input_bmm.groups(g, ())
                    fused = input_bmm.groups(g, ("qkv", "gate_up"))
                    self.assertEqual(fused["qkv"], (kv*ratio*dim, kv*dim, kv*dim))
                    self.assertEqual(sum(map(sum, plain.values())), sum(map(sum, fused.values())))
                    input_bmm.projection_geometry(dim*kv, fused)
        for zero in (False, None, 0.0):
            for i in range(3):
                values = [0]*3
                values[i] = zero
                with self.assertRaises(RuntimeError):
                    input_bmm.validate_result(*values)
        for i, v in ((0, True), (0, 2**31), (1, -2), (1, 2**63), (2, 2**64), (2, 0)):
            args = [[2]*4, [0, 128, 2, 2], [128]*4]
            args[i][1] = v
            with self.assertRaises(RuntimeError):
                input_bmm.validate_alignment(*args)


class LtSelection(TestCase):
    def test_support_mismatch_is_not_a_broken_probe(self):
        with ExitStack() as stack:
            stack.enter_context(patch.dict("os.environ", {}, clear=True))
            sm = stack.enter_context(patch.object(torch.cuda, "get_device_capability", return_value=(8, 0)))
            stack.enter_context(patch.object(torch, "are_deterministic_algorithms_enabled", return_value=False))
            stack.enter_context(patch.object(gp.torch.backends.cuda, "matmul",
                                             NS(allow_bf16_reduced_precision_reduction=True)))
            stack.enter_context(patch.object(input_bmm.platform, "machine", return_value="x86_64"))
            stack.enter_context(patch.object(input_bmm.sys, "platform", "linux"))
            stack.enter_context(patch.object(torch, "__version__", "2.4.1+cu121"))
            stack.enter_context(patch.object(torch.version, "cuda", "12.1"))
            dist = stack.enter_context(patch.object(input_bmm, "distribution"))
            load = stack.enter_context(patch.object(input_bmm.ct, "CDLL"))
            self.assertIn("architecture", gp.prompt_projection_support(None))
            sm.return_value = (8, 9)
            dist.side_effect = PackageNotFoundError("absent")
            self.assertIn("missing", gp.prompt_projection_support(None))
            dist.side_effect = None
            dist.return_value.version = "different"
            self.assertIn("nvidia-cublas", gp.prompt_projection_support(None))
            load.assert_not_called()
            dist.return_value.version = input_bmm.LIBRARY_VERSION
            for fault in (OSError("loader"), AttributeError("symbol"), RuntimeError("query")):
                load.side_effect = fault
                with self.assertRaises(RuntimeError):
                    gp.prompt_projection_support(None)
            load.side_effect = None
            load.return_value.cublasLtGetVersion.return_value = 0
            with self.assertRaisesRegex(RuntimeError, "version"):
                gp.prompt_projection_support(None)
            load.return_value.cublasLtGetVersion.return_value = 120103
            self.assertIsNone(gp.prompt_projection_support(None))
            sm.side_effect = RuntimeError("lost device")
            with self.assertRaisesRegex(RuntimeError, "lost device"):
                gp.prompt_projection_support(None)

    def test_b1_needs_no_graph_but_single_lane_rank_still_validates_it(self):
        device = torch.device("cuda:0")
        with patch.dict("os.environ", {}, clear=True), patch.object(gp, "_Library"), \
                patch.object(gp, "_Driver", side_effect=RuntimeError("no graph")), \
                patch.object(torch.cuda, "device", return_value=nullcontext()), \
                patch.object(torch.cuda, "get_device_capability", return_value=(8, 9)), \
                patch.object(torch.cuda, "get_device_properties", return_value=NS(multi_processor_count=8)), \
                patch.object(gp, "context_identity", return_value=1):
            projection = gp.PromptProjection(device, 32)
            try:
                self.assertIsNone(projection.engine._driver)
                self.assertFalse(projection.engine._lanes)
                with self.assertRaisesRegex(RuntimeError, "no graph"):
                    gp.GroupedProjection(device, 1)
            finally:
                projection.close()

    def prepare(self, *, n=33, k=32, total=15, live=1, status=15, state=0, budget=0,
                count=1, flags=(1, 1), graph=False, live_error=0):
        obj = gp.GroupedProjection.__new__(gp.GroupedProjection)
        obj._lib = self.api = Mock()
        obj._handle, obj._op = 10, 11
        obj._driver = Mock() if graph else None
        obj._lanes = [(gp._P(12), None)] if graph else []
        obj._math_flags = Mock(side_effect=flags)
        self.trace = []
        self.api.layout.side_effect = lambda stack, n, m, ld: (n, m, ld)
        self.api.get.return_value = 1

        def check(*args):
            self.trace.append(("live_check", args[3][1]))
            return status

        def call(name, *args):
            self.trace.append((name, args[3][1]))
            if name == "MatmulAlgoGetHeuristic":
                args[-1]._obj.value = count
                args[-2]._obj.state = state
                args[-2]._obj.workspace = budget
                return 0
            self.assertEqual(name, "MatmulAlgoCheck")
            args[-1]._obj.workspace = budget
            return live_error

        self.api.support_status.side_effect = check
        self.api.call.side_effect = call
        x, w, y = (torch.empty(shape, dtype=torch.bfloat16)
                   for shape in ((live, k), (n, k), (live, n)))
        with ExitStack() as stack:
            _, rows, size = obj._prepare(stack, x, w, y, (live,), logical_lengths=(total,))
        return rows[0], size

    def test_only_unsupported_preflight_allows_a_live_query(self):
        cap = gp.WORKSPACE_PER_STREAM
        for total, live in ((2, 1), (15, 1), (16, 2), (33, 3), (127, 65)):
            for scratch in (0, 1, cap - 1, cap):
                with self.subTest(total=total, live=live, scratch=scratch):
                    row, size = self.prepare(total=total, live=live, budget=scratch)
                    self.assertEqual((row["logical"], row["selection_rows"], row["count"]), (total, live, live))
                    self.assertEqual(row["selection"], "live_after_unsupported")
                    self.assertEqual(row["rejected_logical"]["check_status"], 15)
                    self.assertEqual(size, (scratch + 255) // 256 * 256)
                    self.assertEqual(self.trace, [("MatmulAlgoGetHeuristic", total), ("live_check", live),
                                                  ("MatmulAlgoGetHeuristic", live), ("MatmulAlgoCheck", live)])
        row, _ = self.prepare(status=0)
        self.assertNotIn("selection", row)
        self.assertEqual(self.trace, [("MatmulAlgoGetHeuristic", 15), ("live_check", 1)])
        for failure in (dict(count=0), dict(state=15), dict(status=13), dict(flags=(1, 2)),
                        dict(live_error=15), dict(budget=cap+1), dict(graph=True, live_error=15)):
            with self.subTest(failure=failure), self.assertRaises(RuntimeError):
                self.prepare(**failure)
            if failure.get("graph"):
                self.api.support_status.assert_not_called()
            self.assertFalse(any(tag == "Matmul" for tag, _ in self.trace))
