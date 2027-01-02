"""Validate independent GEMM shape without restarting the streamed slot."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from layer_streaming.kv.ragged_api import RaggedBatchKVCache
from layer_streaming.llama31 import Llama31DecodeExecutor, _rms_norm


class RequestwiseLinearTests(unittest.TestCase):
    def test_ragged_partition_preserves_shape_and_single_profiler_span(self):
        executor = Llama31DecodeExecutor.__new__(Llama31DecodeExecutor)
        executor.kv_cache = RaggedBatchKVCache(
            None, [SimpleNamespace(request_id=i) for i in range(3)]
        ).set_work_item((2, 1, 3))
        executor.requestwise_linear = True
        spans = []
        executor.linear_profile_callback = lambda phase, key: spans.append((phase, key))
        executor.linear_trace_callback = None
        calls = []
        weights = torch.arange(20, dtype=torch.float32).reshape(5, 4)
        data = torch.arange(24, dtype=torch.float32).reshape(1, 6, 4)

        def execute(part):
            calls.append(tuple(part.shape))
            return torch.nn.functional.linear(part, weights)

        same_slot = SimpleNamespace(execute=execute)
        actual = executor._linear(0, "q_proj", data, same_slot)
        self.assertTrue(torch.equal(actual, torch.nn.functional.linear(data, weights)))
        self.assertEqual(calls, [(1, 2, 4), (1, 1, 4), (1, 3, 4)])
        key = "model.layers.0.self_attn.q_proj.weight"
        self.assertEqual(spans, [("start", key), ("end", key)])

        executor.requestwise_linear = False
        calls.clear()
        self.assertTrue(torch.equal(executor._linear(0, "q_proj", data, same_slot), actual))
        self.assertEqual(calls, [(1, 6, 4)])



class RequestwiseNormTests(unittest.TestCase):
    def executor(self, lengths):
        e = Llama31DecodeExecutor.__new__(Llama31DecodeExecutor)
        e.requestwise_linear = True
        e.kv_cache = RaggedBatchKVCache(
            None, [SimpleNamespace(request_id=i) for i in range(len(lengths))]
        ).set_work_item(lengths)
        return e

    def test_ragged_bf16_matches_independent_request_shapes_including_heads(self):
        lengths = (2, 1, 3)
        g = torch.Generator().manual_seed(189)
        for shape in [(1, 6, 16), (1, 6, 4, 16), (1, 6, 2, 16)]:
            with self.subTest(shape=shape):
                x = torch.randn(shape, dtype=torch.bfloat16, generator=g)
                w = torch.randn((16,), dtype=torch.bfloat16, generator=g)
                eps = 1e-5
                expected = []
                start = 0
                for n in lengths:
                    u = x[:, start:start+n].float()
                    expected.append(w * (u * (u.square().mean(-1, keepdim=True) + eps).rsqrt()).to(w.dtype))
                    start += n
                with patch("layer_streaming.llama31._rms_norm", wraps=_rms_norm) as calls:
                    y = self.executor(lengths)._requestwise_rms_norm(x, w, eps)
                self.assertTrue(torch.equal(y, torch.cat(expected, dim=1)))
                seen = [c.args for c in calls.call_args_list]
                self.assertEqual([tuple(t.shape) for t, _, _ in seen],
                                 [(1,n,*shape[2:]) for n in lengths])
                self.assertTrue(all(weight is w and e == eps for _, weight, e in seen))
                self.assertTrue(torch.equal(torch.cat([t for t,_,_ in seen],dim=1),x))

    def test_legacy_and_single_request_make_one_unchanged_call(self):
        x = torch.arange(48,dtype=torch.float32).reshape(1,6,8)
        w = torch.linspace(.3,1.2,8)
        for lengths, enabled, ragged in [((6,),True,True),((2,4),False,True),((6,),True,False)]:
            e = self.executor(lengths);e.requestwise_linear = enabled
            if not ragged:e.kv_cache = None
            with patch("layer_streaming.llama31._rms_norm",wraps=_rms_norm) as calls:
                y=e._requestwise_rms_norm(x,w,1e-6)
            self.assertEqual(calls.call_count,1)
            self.assertIs(calls.call_args.args[0],x)
            self.assertTrue(torch.equal(y,_rms_norm(x,w,1e-6)))

    def test_invalid_owner_lengths_axes_fail_before_reduction(self):
        for lengths,shape in [(None,(1,3,8)),((1,),(1,1,8)),((1,0),(1,1,8)),
                              ((1,-1),(1,0,8)),((True,2),(1,3,8)),((1,2),(1,4,8)),
                              ((1,2),(2,3,8)),((1,2),(3,8))]:
            e=self.executor((1,2));e.kv_cache.query_lengths=lengths
            with self.subTest(lengths=lengths,shape=shape), patch("layer_streaming.llama31._rms_norm") as calls:
                with self.assertRaisesRegex(ValueError,"packed token lengths"):
                    e._requestwise_rms_norm(torch.empty(shape),torch.ones(8),1e-6)
                calls.assert_not_called()

    def test_qwen_qk_bind_distinct_head_counts_and_actual_owners(self):
        from layer_streaming.qwen3 import Qwen3DecodeExecutor
        q = Qwen3DecodeExecutor.__new__(Qwen3DecodeExecutor)
        q.kv_cache = self.executor((2,1,2)).kv_cache
        q.requestwise_linear = True
        q.config = SimpleNamespace(num_attention_heads=4,num_key_value_heads=2,rms_norm_eps=1e-6)
        q.head_dim=8
        q.resident={f"model.layers.0.self_attn.{k}_norm.weight":torch.linspace(.5,1.1,8) for k in ("q","k")}
        g=torch.Generator().manual_seed(37)
        raw={k:torch.randn((1,5,h*8),generator=g) for k,h in (("q",4),("k",2))}
        st=SimpleNamespace(layer_values=raw.copy())
        with patch.object(Llama31DecodeExecutor,"_attention_output",return_value=None), patch("layer_streaming.llama31._rms_norm",wraps=_rms_norm) as calls:
            q._attention_output(0,st)
        expected=[(1,n,h,8) for h in (4,2) for n in (2,1,2)]
        self.assertEqual([tuple(c.args[0].shape) for c in calls.call_args_list],expected)
        for k,h in (("q",4),("k",2)):
            w=q.resident[f"model.layers.0.self_attn.{k}_norm.weight"]
            parts=raw[k].reshape(1,5,h,8).split((2,1,2),dim=1)
            oracle=torch.cat([_rms_norm(v,w,1e-6) for v in parts],dim=1).reshape_as(raw[k])
            self.assertTrue(torch.equal(st.layer_values[k],oracle))

if __name__ == "__main__":
    unittest.main(verbosity=2)
