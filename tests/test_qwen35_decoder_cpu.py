import unittest

import torch

from layer_streaming.qwen35_decoder_cpu import decoder_block_cpu


class Qwen35DecoderCPUTest(unittest.TestCase):
    def test_both_text_mixers_match_chunked_decode(self):
        torch.manual_seed(29)
        hidden = torch.randn(1, 3, 4) / 5
        base = {
            "input_layernorm.weight": torch.randn(4) / 5,
            "post_attention_layernorm.weight": torch.randn(4) / 5,
            "mlp.gate_proj.weight": torch.randn(6, 4) / 5,
            "mlp.up_proj.weight": torch.randn(6, 4) / 5,
            "mlp.down_proj.weight": torch.randn(4, 6) / 5,
        }
        linear = dict(base, **{
            "in_proj_qkv.weight": torch.randn(12, 4) / 5,
            "in_proj_z.weight": torch.randn(8, 4) / 5,
            "in_proj_b.weight": torch.randn(2, 4) / 5,
            "in_proj_a.weight": torch.randn(2, 4) / 5,
            "out_proj.weight": torch.randn(4, 8) / 5,
            "norm.weight": torch.ones(4),
            "A_log": torch.zeros(2), "dt_bias": torch.zeros(2),
            "conv1d.weight": torch.randn(12, 1, 3) / 5,
        })
        full = dict(base, **{
            "q_proj.weight": torch.randn(8, 4) / 5,
            "k_proj.weight": torch.randn(2, 4) / 5,
            "v_proj.weight": torch.randn(2, 4) / 5,
            "o_proj.weight": torch.randn(4, 4) / 5,
            "q_norm.weight": torch.zeros(2),
            "k_norm.weight": torch.zeros(2),
        })
        angle = torch.arange(3.).reshape(1, 3, 1) / 4
        cos, sin = angle.cos().expand(1, 3, 2), angle.sin().expand(1, 3, 2)
        cases = (
            ("linear_attention", linear,
             dict(key_heads=1, key_width=2, value_heads=2, value_width=4), {}),
            ("full_attention", full,
             dict(query_heads=2, kv_heads=1, head_width=2),
             dict(cos=cos, sin=sin)),
        )
        for kind, weights, attention_args, rotary in cases:
            with self.subTest(kind=kind):
                common = dict(kind=kind, attention_args=attention_args)
                whole, final = decoder_block_cpu(hidden, weights, **common,
                                                 **rotary)
                outputs = []
                state = None
                for index in range(3):
                    part = {name: tensor[:, index:index + 1]
                            for name, tensor in rotary.items()}
                    output, state = decoder_block_cpu(
                        hidden[:, index:index + 1], weights,
                        state=state, **common, **part,
                    )
                    outputs.append(output)
                torch.testing.assert_close(whole, torch.cat(outputs, dim=1))
                for actual, expected in zip(state, final):
                    torch.testing.assert_close(actual, expected)

    def test_bad_mlp_and_unknown_kind_rejected(self):
        hidden = torch.ones(1, 1, 4)
        with self.assertRaisesRegex(ValueError, "mlp.gate_proj.weight"):
            decoder_block_cpu(hidden, {}, kind="linear_attention",
                              attention_args={})
        weights = {
            "input_layernorm.weight": torch.zeros(4),
            "post_attention_layernorm.weight": torch.zeros(4),
            "mlp.gate_proj.weight": torch.zeros(2, 4),
            "mlp.up_proj.weight": torch.zeros(2, 4),
            "mlp.down_proj.weight": torch.zeros(4, 2),
        }
        with self.assertRaisesRegex(ValueError, "unknown Qwen3.5 decoder"):
            decoder_block_cpu(hidden, weights, kind="unsupported",
                              attention_args={})


if __name__ == "__main__":
    unittest.main()
