"""CPU-only packed model and scheduler invariants. No simulated operator scores."""
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch
from torch.nn import functional as F

from layer_streaming.batch_schedule import WorkItemMeta
from layer_streaming.kv.api import RequestKVCacheV1
from layer_streaming.kv.ragged_api import RaggedBatchKVCache
from layer_streaming.llama31 import Llama31DecodeExecutor
from layer_streaming.moe.olmoe_engine import OlmoeAttentionExecutor
from tests.test_cpu_eleven import runtime


def executor(cls=Llama31DecodeExecutor, lengths=(1, 3)):
    ex = cls.__new__(cls)
    ex.requestwise_linear = True
    states = tuple(SimpleNamespace(request_id=91-i, sequence_length=0, pending_append=None)
                   for i in range(len(lengths)))
    ex.kv_cache = RaggedBatchKVCache(None, states)
    ex.kv_cache.work_item_meta = WorkItemMeta.capture("prefill", states, lengths)
    ex.kv_cache.set_work_item(lengths)
    ex.linear_profile_callback = ex.linear_trace_callback = ex.trace_callback = None
    return ex


class PackedSteps(unittest.TestCase):
    def test_invalid_partitions_never_consume_a_weight(self):
        for lengths, replacement, shape in (
                ((2,), None, (1, 2, 8)),
                ((2,), (2,), (1, 3, 8)),
                ((2,), (2,), (1, 2, 1, 8)),
                ((1, 3), (4,), (1, 4, 8)),
                ((1, 3), (3, 1), (1, 4, 8)),
                ((1, 3), (0, 4), (1, 4, 8))):
            with self.subTest(lengths=lengths, replacement=replacement, shape=shape):
                ex = executor(lengths=lengths)
                ex.kv_cache.query_lengths = replacement
                weight = SimpleNamespace(execute=Mock(side_effect=lambda chunk: chunk))
                ex.set_linear_profiler(Mock())
                with self.assertRaises(ValueError):
                    ex._linear(0, "q_proj", torch.zeros(shape), weight)
                weight.execute.assert_not_called()
                ex.linear_profile_callback.assert_not_called()

    def test_owner_order_and_slot_contract_survive_consumer_failure(self):
        ex = executor()
        calls = []
        ex.set_linear_contract(lambda key, x, w: calls.append((key, x.shape[1], w)))
        seen = []
        def observer(key, owners, rows):
            seen.append((owners, rows))
            if owners == (90,):
                raise RuntimeError("last consumer")
        ex.set_weight_consumer_observer(observer)
        ex.linear_trace_callback = Mock()
        weight = SimpleNamespace(execute=lambda x: x+1)
        x = torch.zeros(1, 4, 8)
        with self.assertRaisesRegex(RuntimeError, "last consumer"):
            ex._linear(0, "q_proj", x, weight)
        self.assertEqual(seen, [((91,), 1), ((90,), 3)])
        self.assertEqual(calls, [(ex._matrix_key(0, "q_proj"), n, weight) for n in (1, 3)])
        ex.linear_trace_callback.assert_not_called()
        ex.set_weight_consumer_observer(None)
        result = ex._linear(0, "q_proj", x, weight)
        ex.linear_trace_callback.assert_called_once_with(calls[0][0], x, weight, result)
        ex.kv_cache.states = ex.kv_cache.states[::-1]
        with self.assertRaises(ValueError):
            ex._requestwise_rms_norm(x, torch.ones(8), 1e-5)
        with self.assertRaises(ValueError):
            ex._linear(0, "q_proj", x, weight)

    def test_olmoe_full_projection_norm_then_clip_with_unnormalized_v(self):
        g = torch.Generator().manual_seed(101)
        x = torch.randn(1, 4, 8, generator=g).bfloat16()
        w = torch.randn(8, 8, generator=g).bfloat16()
        norm = torch.linspace(.25, 1.5, 8).bfloat16()
        def rms(y):
            z = y.float()
            return norm * (z * (z.square().mean(-1, keepdim=True) + 1e-6).rsqrt()).bfloat16()
        expected = torch.cat([F.linear(rms(chunk), w) for chunk in x.split((1, 3), dim=1)], dim=1)
        for clip in (None, .375):
            ex = executor(OlmoeAttentionExecutor)
            ex.config = SimpleNamespace(rms_norm_eps=1e-6, clip_qkv=clip)
            ex.resident = {"model.layers.0." + name + ".weight": norm for name in
                           ("input_layernorm", "self_attn.q_norm", "self_attn.k_norm")}
            state = SimpleNamespace(layer_values={}, hidden_states=x)
            for name in ("q", "k", "v"):
                ex._execute_matrix(0, name+"_proj", w, state)
                out = expected if name == "v" else rms(expected)
                if clip is not None:
                    out = out.clamp(-clip, clip)
                self.assertTrue(torch.equal(state.layer_values[name], out))

    def test_bad_model_positions_rejected_before_embedding_or_append(self):
        for single in (True, False):
            with self.subTest(single=single), runtime() as kv:
                st = kv.create_request(8)
                ex = executor(lengths=(2,))
                cache = RequestKVCacheV1(kv, st) if single else RaggedBatchKVCache(kv, [st])
                cache.work_item_meta = WorkItemMeta.capture("prefill", [st], (2,))
                if not single:
                    cache.set_work_item((2,))
                ex.kv_cache = cache
                ex.vocab_runtime = None
                ex.resident = {"model.embed_tokens.weight": torch.ones(3, 4)}
                with patch.object(F, "embedding", wraps=F.embedding) as embed:
                    with self.assertRaises(ValueError):
                        ex.begin(torch.tensor([[1, 2]]), position_ids=torch.tensor([[1, 2]]))
                    embed.assert_not_called()
                p = cache.create_work_positions("cpu")
                state = ex.begin(torch.tensor([[1, 2]]))
                self.assertIs(state.position_ids, p)
                # Mutations through a host alias bypass the Tensor version counter.
                p.numpy()[0, 1] = 0
                q = torch.zeros(1, 1, 2, 4, dtype=torch.bfloat16)
                with self.assertRaises(ValueError):
                    cache.append_only(0, q, q)
                p.numpy()[0, 1] = 1
                p.add_(1)
                with self.assertRaises(ValueError):
                    cache.create_work_positions("cpu")
                self.assertEqual(st.sequence_length, 0)
                cache.close()

    def test_boundaries_cannot_change_after_final_layer(self):
        with runtime() as kv:
            states = [kv.create_request(8) for _ in range(2)]
            c = RaggedBatchKVCache(kv, states)
            c.work_item_meta = WorkItemMeta.capture("prefill", states, (2, 1))
            c.set_work_item((2, 1))
            p = c.create_work_positions("cpu")
            q = torch.zeros(1, 1, 3, 4, dtype=torch.bfloat16)
            c.append_only(0, q, q+3)
            with patch.object(kv, "attend", wraps=kv.attend) as leaf:
                with self.assertRaises(ValueError):
                    c.attend(1, q, position_ids=p)
                c.query_lengths = (1, 2)
                with self.assertRaises(ValueError):
                    c.attend(0, q, position_ids=p)
                leaf.assert_not_called()
            c.query_lengths = (2, 1)
            self.assertTrue(torch.all(c.attend(0, q, position_ids=p) == 3))
            c.close()
            self.assertEqual(kv.page_pool.allocated_pages, 0)
