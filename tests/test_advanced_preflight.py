"""Advanced configs fail before an adapter can load checkpoint weights."""

import unittest

from layer_streaming import adapter_for_config
from layer_streaming.advanced_preflight import advanced_model_requirements


class AdvancedPreflightTest(unittest.TestCase):
    def test_deepseek_v2_and_v3_requirements(self):
        base = dict(model_type="deepseek_v2", kv_lora_rank=8,
                    qk_nope_head_dim=4, qk_rope_head_dim=2, v_head_dim=4,
                    n_routed_experts=4, num_experts_per_tok=2,
                    n_shared_experts=1)
        self.assertIn("shared experts", advanced_model_requirements(base))
        with self.assertRaisesRegex(ValueError, "MLA state.*shared experts"):
            adapter_for_config(base)
        v3 = dict(base, model_type="deepseek_v3", n_group=2, topk_group=1,
                  quantization_config={"quant_method": "fp8", "weight_block_size": [8, 8]})
        with self.assertRaisesRegex(ValueError, "grouped routing.*block FP8"):
            adapter_for_config(v3)
        with self.assertRaisesRegex(ValueError, "weight_block_size"):
            adapter_for_config(dict(v3, quantization_config={"quant_method": "fp8"}))
        with self.assertRaisesRegex(ValueError, "kv_lora_rank"):
            adapter_for_config(dict(base, kv_lora_rank=0))

    def test_qwen35_text_state_and_moe(self):
        base = {"model_type": "qwen3_5", "text_config": {
            "num_hidden_layers": 2,
            "layer_types": ["linear_attention", "full_attention"],
        }}
        with self.assertRaisesRegex(ValueError, "recurrent state.*KV state"):
            adapter_for_config(base)
        with self.assertRaisesRegex(ValueError, "MoE experts"):
            adapter_for_config(dict(base, model_type="qwen3_5_moe"))
        with self.assertRaisesRegex(ValueError, "must match"):
            adapter_for_config(dict(base, text_config={"num_hidden_layers": 3,
                                                     "layer_types": ["full_attention"]}))

    def test_other_model_family_unchanged(self):
        self.assertIsNone(advanced_model_requirements({"model_type": "llama"}))


if __name__ == "__main__":
    unittest.main()
