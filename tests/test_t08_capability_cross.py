"""CPU simulations of independent Lt and packed Flash decisions, not GPU qualification."""
from contextlib import ExitStack
from types import SimpleNamespace as NS
from unittest import TestCase, main
from unittest.mock import Mock, patch

import torch
from torch.nn import functional as F

from layer_streaming import grouped_projection as gp
from layer_streaming.attention.paged import native_varlen_abi, reference as ref
from layer_streaming.batch_schedule import WorkItemMeta
from layer_streaming.kv.errors import KVUnsupportedError
from layer_streaming.llama31 import Llama31DecodeExecutor


class CrossCapability(TestCase):
    def exercise(self, lt, flash, q, fault=None):
        # Three rows of history. Marked V and zero dot products give the inclusive prefix mean.
        n = q + 3
        row = ref._GatherSDPARow(0, q, tuple(range(3, n)), n, ((0, 0, n),), False, q > 1, q > 1)
        query = torch.zeros(q, 1, 8, dtype=torch.bfloat16)
        k = torch.zeros(1, 1, n, 8, dtype=query.dtype)
        v = k.clone()
        v[0, 0, :, 0] = torch.arange(1, n+1)
        req = NS(query=query, num_query_heads=1, num_kv_heads=1, head_dim=8, softmax_scale=8**-.5,
                 return_logsumexp=False, key_pool_view=k, value_pool_view=v)
        state = NS(request_id=23, sequence_length=3)
        runner = object.__new__(Llama31DecodeExecutor)
        runner.kv_cache = NS(work_item_meta=WorkItemMeta.capture("prefill", (state,), (q,)), prompt_lengths=(n,))
        runner.dense_compute_mode = runner.linear_trace_callback = runner.linear_profile_callback = None
        runner.requestwise_linear = False
        runner._prompt_projection = None
        engine = Mock(_closed=False)

        def multiply(x, w, lengths, prompts):
            if fault == "lt_launch":
                raise RuntimeError(fault)
            return x @ w.T, dict(logical_lt=dict(matmul_status=0, launches=1, workspace_bytes=0,
                                                 branches=[dict(logical=prompts[0], count=lengths[0])]))

        def packed_op(qt, kt, vt, cq, ck, mq, mk, *args, **kwargs):
            if fault == "flash_launch":
                raise RuntimeError(fault)
            self.assertEqual((cq.tolist(), ck.tolist(), mq, mk), ([0, q], [0, n], n, n))
            # CPU test double for a pinned ABI, concerned only with routing and operand binding.
            return torch.stack([vt[:i+1].mean(0) for i in row.positions]), torch.empty(1, 1, n)

        engine.input_slice.side_effect = multiply
        packed = Mock(side_effect=packed_op)
        with ExitStack() as stack:
            def mock(target, key, **kwargs):
                return stack.enter_context(patch.object(target, key, **kwargs))
            mock(torch, "__version__", new="2.4.1+cu121")
            mock(torch.version, "cuda", new="12.1")
            mock(torch.cuda, "get_device_capability", return_value=(8, 9))
            mock(torch, "are_deterministic_algorithms_enabled", return_value=False)
            mock(torch.backends.cuda, "matmul", new=NS(allow_bf16_reduced_precision_reduction=True))
            mock(torch.backends.cuda, "flash_sdp_enabled", return_value=flash)
            mock(gp, "validate_environment")
            library = mock(gp, "_Library")
            if not lt:
                library.side_effect = gp.UnsupportedLtABI("outside pinned Lt")
            if fault == "lt_probe":
                library.side_effect = RuntimeError(fault)
            mock(gp.GroupedProjection, "_prompt", return_value=engine)
            resolve = mock(native_varlen_abi, "native_varlen_flash_op", return_value=packed)
            if fault == "flash_probe":
                resolve.side_effect = KVUnsupportedError(fault)
            reason = gp.prompt_projection_support(None)
            self.assertEqual(reason is None, lt)
            if reason is None:
                runner._prompt_projection = gp.PromptProjection(None, 16)
                self.addCleanup(runner._prompt_projection.close)
            plan, unavailable = ref._causal_prefix_plan(req, row)
            self.assertEqual((plan is not None, unavailable is None, resolve.call_count), (flash, flash, int(flash)))
        with patch.object(F, "linear", wraps=F.linear) as linear:
            weight = torch.eye(8, dtype=query.dtype)
            try:
                y = runner._linear(0, "q_proj", query.view(1, q, 8), weight)
            finally:
                self.assertEqual((engine.input_slice.call_count, linear.call_count), (int(lt), int(not lt)))
        torch.testing.assert_close(y[0], query[:, 0])
        bias = None if plan else ref._continuation_bias(row, "prefill")
        with ExitStack() as calls:
            if flash:
                calls.enter_context(patch.object(F, "scaled_dot_product_attention",
                                                  side_effect=AssertionError("attempted SDPA retry")))
            try:
                out = ref.GatherSDPAPrefillBackend()._execute(
                    req, "prefill", checked_rows=(row,), packed_suffix=plan, position_bias=bias)
            finally:
                self.assertEqual(packed.call_count, int(flash))
        expected = torch.zeros_like(query)
        expected[:, 0, 0] = torch.arange(5, n+2)/2
        torch.testing.assert_close(out.output, expected, rtol=0, atol=0)
        self.assertEqual(out.provider_metrics.get("position_bias"),
                         "varlen_lower_right" if flash else "causal_lower_right" if q > 1 else None)

    def test_independent_presence_and_absence(self):
        for lt in (True, False):
            for flash in (True, False):
                for q in (1, 2):
                    with self.subTest(lt=lt, flash=flash, q=q):
                        self.exercise(lt, flash, q)

    def test_probe_and_launch_errors_do_not_retry(self):
        for other in (True, False):
            for fault in ("lt_probe", "lt_launch", "flash_probe", "flash_launch"):
                with self.subTest(other=other, fault=fault), self.assertRaisesRegex(
                        KVUnsupportedError if fault == "flash_probe" else RuntimeError, fault):
                    self.exercise(fault.startswith("lt") or other, fault.startswith("flash") or other, 2, fault)


if __name__ == "__main__":
    main(verbosity=2)
