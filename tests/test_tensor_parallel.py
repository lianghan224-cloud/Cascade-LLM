import unittest

import torch
import torch.nn.functional as F

from layer_streaming import (
    ExecutionPolicy, LlamaModelAdapter, QuantizationSpec, WeightFormat,
)
from layer_streaming.tensor_parallel import (
    plan_tensor_parallel_shards, tensor_parallel_linear_cpu,
)
from test_plan import tiny_config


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


if __name__ == "__main__":
    unittest.main()
