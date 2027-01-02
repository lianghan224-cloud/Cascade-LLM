"""CPU operator checks for explicit compact BF16 projections. No hardware claim."""
from contextlib import nullcontext, redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import torch
from torch.nn import functional as F
from transformers import LlamaConfig, LlamaForCausalLM

from layer_streaming import Llama31DecodeExecutor, Qwen3DecodeExecutor, run_batch_work_item
from layer_streaming.batch_schedule import WorkItemMeta
from layer_streaming.dense_compute import PACKED_LIVE_ROWS, capture_gemm_shapes, gemm_receiver
from layer_streaming.kv import PagedKVRuntime, RaggedBatchKVCache
from layer_streaming.qwen3 import Qwen3ModelAdapter
from tests.test_phased_qwen import CONFIG
from tests.test_practical_compute import executor, streamed_runtime
from tests.test_tiny_ragged_batch_e2e import ResidentCPUModelRuntime, ResidentWeights
from tools.practical_device_evidence import validate_gemm_shapes


class CompactDense(TestCase):
    def run_model(self, cls, config, weights, mode):
        result = []
        with torch.inference_mode(), PagedKVRuntime(
                layer_count=1, num_query_heads=4, num_kv_heads=2, head_dim=4, page_size=16,
                page_count=8, device="cpu", dtype=torch.bfloat16, allow_reference=True) as kv:
            states = [kv.create_request(16, request_id=i) for i in (8, 2, 5)]
            rt = ResidentCPUModelRuntime(weights)
            with cls(config, weights, kv_cache=kv, top_k=3, requestwise_linear=mode is None,
                     dense_compute_mode=mode) as ex:
                for phase, tokens, selected in (
                        ("prefill", ((1, 2, 3), (2,), (6, 7)), ()),
                        ("prefill", ((4,), (3, 5), (9,)), (0, 1, 2)),
                        ("decode", ((5,), (6,), (7,)), (0, 1, 2))):
                    lengths = tuple(map(len, tokens))
                    cache = ex.kv_cache = RaggedBatchKVCache(kv, states)
                    cache.use_sdpa_projection = True
                    cache.output_request_indices = selected
                    meta = cache.work_item_meta = WorkItemMeta.capture(phase, states, lengths)
                    positions = [range(s, s+q) for s, q in zip(meta.starts, lengths)]
                    receipts, logits = [], []
                    ex.logits_observer = logits.append
                    with capture_gemm_shapes(receipts.append), patch.object(F, "linear", wraps=F.linear) as leaf:
                        out = run_batch_work_item(ex, rt, meta.request_ids, tokens, positions)
                    self.assertIsNone(gemm_receiver())
                    self.assertEqual([r["input_shape"] for r in receipts],
                                     [tuple(c.args[0].shape) for c in leaf.call_args_list])
                    self.assertEqual([r["weight_shape"] for r in receipts],
                                     [tuple(c.args[1].shape) for c in leaf.call_args_list])
                    self.assertEqual(len(receipts), (7 + bool(selected)) * (1 if mode else 3))
                    self.assertEqual({r["logical_width"] for r in receipts}, {3})
                    self.assertEqual({r["b"] for r in receipts if r["layer"] is not None}, {1})
                    self.assertEqual([r["m"] for r in receipts if r["operation"] == "q_proj"],
                                     [sum(lengths)] if mode else list(lengths))
                    self.assertEqual([rid for rid, r in out.items() if r is not None],
                                     [meta.request_ids[i] for i in selected])
                    result.append(logits[0].clone())
                    # Offline replay of the actual CPU operator receipts.
                    step = dict(phase=phase, owners=meta.request_ids, q_lengths=lengths, tick=0,
                                thread=1, started_ns=1, ended_ns=3, tensors=[
                                    dict(name="logits", owner=meta.request_ids[i], shape=[1, 32])
                                    for i in selected])
                    doc = dict(device="cpu", gemm_schema="cascade.dense.linear.v1", geometry=[4, 2, 4],
                               hidden_size=config.hidden_size, vocab_size=32, layers=1, steps=[step],
                               events=[dict(r, name="dense_gemm", thread=1, tick=0, host_ns=2)
                                       for r in receipts])
                    from tools.t06_gemm_proof import synthetic_plan
                    expected=synthetic_plan(layers=1,geometry=[4,2,4],hidden=config.hidden_size,
                        intermediate=config.intermediate_size,vocab=32,storage="resident",
                        mode=mode or "requestwise",steps=[(phase,[8,2,5],list(lengths),
                                                         [int(i in selected) for i in range(3)])])
                    summary = validate_gemm_shapes(json.loads(json.dumps(doc)), "resident",plan=expected)
                    self.assertEqual(summary["transformer_calls"], 7 if mode else 21)
                    self.assertEqual(summary["max_owners_per_call"], 3 if mode else 1)
                for state in states:
                    kv.release(state)
                self.assertEqual(kv.page_pool.allocated_pages, 0)
        return result

    def test_two_families_real_paged_prefill_suffix_decode_and_capture(self):
        for cls in (Llama31DecodeExecutor, Qwen3DecodeExecutor):
            with self.subTest(family=cls.__name__), torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(891)
                shape = dict(intermediate_size=32, head_dim=4, num_attention_heads=4,
                             num_key_value_heads=2, num_hidden_layers=1, vocab_size=32,
                             max_position_embeddings=128, tie_word_embeddings=False)
                if cls is Llama31DecodeExecutor:
                    config = LlamaConfig(hidden_size=16, **shape)
                    weights = ResidentWeights(LlamaForCausalLM(config).bfloat16().eval().state_dict())
                else:
                    # The service lock uses Transformers 4.45, before HF Qwen3.
                    config = SimpleNamespace(**(CONFIG | shape | {"hidden_size": 24}))
                    weights = ResidentWeights({w.key: (torch.ones(w.logical_shape) if w.role == "norm"
                                              else .1 * torch.randn(w.logical_shape)).bfloat16()
                                              for w in Qwen3ModelAdapter().enumerate_weights(config)})
                baseline = self.run_model(cls, config, weights, None)
                packed = self.run_model(cls, config, weights, PACKED_LIVE_ROWS)
                for a, b in zip(baseline, packed, strict=True):
                    torch.testing.assert_close(a, b, atol=0, rtol=0)

    @patch.object(torch.cuda, "current_stream", return_value=object())
    @patch.object(torch.cuda, "stream", side_effect=lambda _: nullcontext())
    def test_streamed_partial_selection_tail_and_failed_call(self, *_):
        ex = executor((0, 2))
        ex.dense_compute_mode, ex.requestwise_linear = PACKED_LIVE_ROWS, False
        ids = torch.arange(6)[None]
        state = ex.begin(ids, output_positions=(2, 5))
        expected = ex.finish(state).logits.clone()
        rt = ex.vocab_runtime = streamed_runtime(ex.resident["lm_head.weight"])
        receipts, launches, logits = [], [], []
        ex.logits_observer = logits.append
        ex._diagnostic_head_projection = receipts.append
        with capture_gemm_shapes(launches.append), patch.object(F, "linear", wraps=F.linear) as leaf:
            ex.finish(ex.begin(ids, output_positions=(2, 5)))
        self.assertEqual([tuple(c.args[0].shape) for c in leaf.call_args_list], [(2, 8)]*3)
        self.assertEqual([(r["vocab_start"], r["n"]) for r in receipts], [(0, 6), (6, 6), (12, 1)])
        self.assertEqual([(r["owner_ids"], r["m"], r["logical_width"]) for r in launches],
                         [((0, 2), 2, 3)]*3)
        self.assertEqual(rt.last_profile["lm_head_backend"], "torch_linear_packed_live_rows")
        self.assertEqual(rt.last_profile["h2d_bytes"], 13*8*2)
        self.assertTrue(torch.equal(expected, logits[0]))
        launches.clear()
        with capture_gemm_shapes(launches.append), patch.object(F, "linear", side_effect=RuntimeError("failed")):
            with self.assertRaisesRegex(RuntimeError, "failed"):
                ex.finish(ex.begin(ids, output_positions=(2, 5)))
        self.assertFalse(launches)
        rt.copy_stream.synchronize.assert_called_once()
        rt.compute_stream.synchronize.assert_called_once()

    def test_no_implicit_fallback_or_invalid_partition(self):
        ex = executor((0, 2))
        ex.dense_compute_mode = PACKED_LIVE_ROWS
        with patch.object(F, "linear") as leaf:
            def invoke():
                ex._linear(0, "q_proj", torch.ones(1, 6, 8), torch.eye(8))
            with self.assertRaisesRegex(ValueError, "requestwise_linear"):
                invoke()
            ex.requestwise_linear = False
            ex.kv_cache.use_sdpa_projection = False
            with self.assertRaisesRegex(ValueError, "compact"):
                invoke()
            ex.kv_cache.use_sdpa_projection = True
            ex.kv_cache.states = ex.kv_cache.states[::-1]
            with self.assertRaisesRegex(ValueError, "ownership"):
                invoke()
            leaf.assert_not_called()

    def test_plan_only_explicit_mode_requires_research_compact_profile(self):
        from tools import serve_native_varlen_research
        with TemporaryDirectory() as root, patch("tools.serve_gloo_pp_cpu.CheckpointManifest.from_path"), \
                patch("tools.serve_gloo_pp_cpu.require_visible_cuda", side_effect=AssertionError("probe")):
            Path(root, "config.json").write_text(json.dumps(dict(CONFIG, num_hidden_layers=2)))
            args = ["--research-sm", "sm89", "--research-max-context", "129",
                    "--research-max-requests", "7", "--research-workspace-mib", "128",
                    "--research-prefill-batch-tokens", "65", "--", "--checkpoint", root,
                    "--max-active", "9", "--max-batch-size", "5", "--prefill-chunk-tokens", "32",
                    "--page-count", "32", "--plan-only", "--dense-compute-mode", PACKED_LIVE_ROWS]
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                serve_native_varlen_research.main(args)
            with redirect_stdout(StringIO()) as buf:
                serve_native_varlen_research.main(["--gather-sdpa", *args])
            data = json.loads(buf.getvalue())
            self.assertEqual(data["dense_compute_mode"], PACKED_LIVE_ROWS)
            self.assertFalse(data["native_phased_decode"]["fallback"])
            self.assertEqual(data["native_phased_decode"]["execution"]["decode"]["operator_width_at_max"], 1)
