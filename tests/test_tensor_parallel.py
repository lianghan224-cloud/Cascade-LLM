import unittest

import torch
import torch.nn.functional as F

from layer_streaming import (
    ExecutionPolicy, LlamaModelAdapter, QuantizationSpec, WeightFormat,
)
from layer_streaming.tensor_parallel import (
    plan_tensor_parallel_shards, shard_canonical_int4_cpu,
    tensor_parallel_linear_cpu,
)
from layer_streaming.backends import backend_for_weight, pack_int4
from tests.test_plan import tiny_config


class TensorParallelTest(unittest.TestCase):
    def test_matrix_shards_and_kv_heads_match_cpu_linear(self):
        plan = LlamaModelAdapter().build_execution_plan(
            tiny_config(num_hidden_layers=1), ExecutionPolicy(vocab_chunk_bytes=4096)
        )
        by_rank = plan_tensor_parallel_shards(plan, 2)
        names = {item.weight_name for item in by_rank[0]}
        torch.manual_seed(47)
        for name in names:
            shards = tuple(next(item for item in by_rank[rank]
                                if item.weight_name == name) for rank in range(2))
            spec = plan.weights[name]
            weight = torch.randn(spec.logical_shape)
            hidden = torch.randn(2, 3, spec.logical_shape[1])
            torch.testing.assert_close(
                tensor_parallel_linear_cpu(hidden, weight, shards),
                F.linear(hidden, weight), rtol=1e-5, atol=1e-5,
            )
            if spec.role in {"attention_q", "attention_k", "attention_v", "attention_o"}:
                self.assertEqual(shards[0].stop % plan.geometry.head_dim, 0)

    def test_quant_group_and_kv_head_boundaries_rejected(self):
        policy = ExecutionPolicy(
            weight_format=WeightFormat.INT4_DEQUANT_BF16_FALLBACK,
            quantization=QuantizationSpec(bits=4, granularity="per_group",
                                          group_size=32),
            vocab_chunk_bytes=4096,
        )
        plan = LlamaModelAdapter().build_execution_plan(
            tiny_config(num_hidden_layers=1, num_key_value_heads=4), policy,
        )
        self.assertEqual(len(plan_tensor_parallel_shards(plan, 2)), 2)
        with self.assertRaisesRegex(ValueError, "quantization groups"):
            plan_tensor_parallel_shards(plan, 4)
        with self.assertRaisesRegex(ValueError, "head counts"):
            plan_tensor_parallel_shards(plan, 8)

    def test_canonical_int4_shards_match_full_dequant_linear(self):
        policy = ExecutionPolicy(
            weight_format=WeightFormat.INT4_DEQUANT_BF16_FALLBACK,
            quantization=QuantizationSpec(bits=4, granularity="per_group",
                                          group_size=32),
            vocab_chunk_bytes=4096,
        )
        plan = LlamaModelAdapter().build_execution_plan(
            tiny_config(num_hidden_layers=1), policy,
        )
        by_rank = plan_tensor_parallel_shards(plan, 2)
        torch.manual_seed(59)
        for operation in ("q_proj", "o_proj"):
            name = f"model.layers.0.self_attn.{operation}.weight"
            spec = plan.weights[name]
            values = torch.randint(-8, 8, spec.logical_shape, dtype=torch.int8)
            packed = pack_int4(values)
            scale = torch.rand(spec.quantization.scale_shape(spec.logical_shape),
                               dtype=torch.bfloat16) + 0.1
            hidden = torch.randn(2, spec.logical_shape[1])
            backend = backend_for_weight(spec)
            full = backend.dequantize(spec, packed, {"scale": scale})
            expected = F.linear(hidden, full.float())
            parts = []
            dense_parts = []
            for rank in range(2):
                shard = next(item for item in by_rank[rank] if item.weight_name == name)
                shard_spec, shard_packed, shard_scale = shard_canonical_int4_cpu(
                    spec, packed, scale, shard,
                )
                dense = backend.dequantize(shard_spec, shard_packed,
                                            {"scale": shard_scale})
                dense_parts.append(dense)
                part_input = hidden if shard.axis == 0 else hidden[:, shard.start:shard.stop]
                parts.append(F.linear(part_input, dense.float()))
            actual = torch.cat(parts, dim=-1) if operation == "q_proj" else sum(parts)
            torch.testing.assert_close(
                torch.cat(dense_parts, dim=0 if operation == "q_proj" else 1), full,
                atol=0, rtol=0,
            )
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
