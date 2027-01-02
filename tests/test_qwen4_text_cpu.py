"""Bounded, checkpoint-free CPU contract regressions; not HF or GPU qualification."""
import unittest
import torch

from layer_streaming.qwen4_text_cpu import Qwen4TextCPUSession, qwen4_text_logits_cpu
from layer_streaming.qwen4_text_weights import qwen4_text_weight_specs


def mini():
    c = dict(model_type="qwen4_moe_text", hidden_size=8, vocab_size=32, hc_count=2,
             hc_lowrank=3, layer_types=["linear_attention", "full_attention"], num_hidden_layers=2,
             num_attention_heads=2, num_key_value_heads=1, head_dim=4,
             linear_num_key_heads=1, linear_num_value_heads=2, linear_key_head_dim=4,
             linear_value_head_dim=4, linear_conv_kernel_dim=3,
             indexer_n_heads=8, indexer_kv_heads=1, indexer_head_dim=4,
             indexer_budget=2, indexer_compress_ratio=2,
             num_experts=4, num_experts_per_tok=2, moe_intermediate_size=4,
             shared_expert_intermediate_size=4, norm_topk_prob=True,
             ple_layer_ids=[1], ple_embed_dim=4, ple_conv_kernel_size=2,
             split_ngram_parts=2, ngram_size=3, heads_per_ngram=1, ngram_vocab_size_base=5,
             make_ngram_vocab_size_divisible_by=2, eos_token_id=0, rms_norm_eps=1e-6,
             max_position_embeddings=64, mamba_ssm_dtype="float32", output_gate_type="sigmoid",
             hidden_act="silu", rope_parameters=dict(rope_type="default", rope_theta=10000))
    cfg = dict(model_type="qwen4_moe", text_config=c, dtype="float32", image_token_id=31,
               architectures=["Qwen4MoeForConditionalGeneration"])
    gen = torch.Generator().manual_seed(324)
    w = {}
    for name, (shape, dtype) in qwen4_text_weight_specs(cfg).items():
        if dtype != "int64":
            w[name] = torch.randn(shape, generator=gen) * .35
        elif name.endswith("multipliers"):
            w[name] = torch.tensor([3, 7, 13], dtype=torch.long)
        elif name.endswith("offsets"):
            w[name] = torch.tensor([0, 5], dtype=torch.long)
        else:
            w[name] = torch.tensor([5, 7], dtype=torch.long)
    return cfg, w


class TestQwen4TextCPU(unittest.TestCase):
    def setUp(self):
        self.c, self.w = mini()
        self.ids = torch.tensor([[2, 5, 0, 3, 7, 9, 13, 6, 8]])

    def run_full(self, ids, **opts):
        return qwen4_text_logits_cpu(ids, self.c, self.w, **opts)

    def test_cache_continuation_sparse_groups_and_eos(self):
        whole = self.run_full(self.ids)
        for cuts in [(1, 2, 3, 5, 8, 9), (4, 5, 9), (9,)]:
            start, result = 0, []
            s = Qwen4TextCPUSession(self.c, self.w)
            for stop in cuts:
                result.append(s.append(self.ids[:, start:stop], expected_position=start))
                start = stop
            torch.testing.assert_close(torch.cat(result, 1), whole, atol=2e-5, rtol=2e-5)
            self.assertEqual(s.position, 9)

    def test_real_sparse_selection_not_dense_substitute(self):
        sparse = self.run_full(self.ids)
        self.c["text_config"]["indexer_budget"] = 64
        dense = self.run_full(self.ids)
        torch.testing.assert_close(sparse[:, :3], dense[:, :3], atol=1e-6, rtol=1e-6)
        self.assertGreater((sparse[:, 4:] - dense[:, 4:]).abs().max().item(), .001)

    def test_batch_rows_independent(self):
        other = self.ids.flip(1)
        both = self.run_full(torch.cat((self.ids, other)))
        for idx, ids in enumerate([self.ids, other]):
            torch.testing.assert_close(both[idx:idx+1], self.run_full(ids), atol=2e-5, rtol=2e-5)
        self.assertFalse(torch.equal(both[0], both[1]))

    def test_failed_late_stage_is_retryable_once(self):
        s = Qwen4TextCPUSession(self.c, self.w)
        s.append(self.ids[:, :5], expected_position=0)
        head = self.w.pop("lm_head.weight")
        with self.assertRaises(KeyError):
            s.append(self.ids[:, 5:], expected_position=5)
        self.assertEqual(s.position, 5)
        self.w["lm_head.weight"] = head
        after = s.append(self.ids[:, 5:], expected_position=5)
        torch.testing.assert_close(after, self.run_full(self.ids)[:, 5:], atol=2e-5, rtol=2e-5)
        with self.assertRaises(ValueError):
            s.append(self.ids[:, 5:], expected_position=5)
        s.close()
        with self.assertRaises(ValueError):
            s.append(self.ids[:, :1], expected_position=0)

    def test_finite_sparse_cutoff_tie_rejects_without_consuming_tokens(self):
        key = "model.language_model.layers.1.self_attn.indexer.index_qk_proj.weight"
        self.w[key].zero_()
        s = Qwen4TextCPUSession(self.c, self.w)
        s.append(self.ids[:, :3], expected_position=0)
        with self.assertRaisesRegex(ValueError, "ambiguous sparse indexer"):
            s.append(self.ids[:, 3:5], expected_position=3)
        self.assertEqual(s.position, 3)
        with self.assertRaisesRegex(ValueError, "ambiguous sparse indexer"):
            self.run_full(self.ids)

    def test_fail_closed_on_invalid_inputs(self):
        for ids in (torch.tensor([[31]]), self.ids.float(), self.ids[:, :0],
                    self.ids.repeat(1, 8), self.ids.expand(5, -1)):
            with self.assertRaises(ValueError):
                self.run_full(ids)
        with self.assertRaises(ValueError):
            self.run_full(self.ids, dtype=torch.float16)

    def test_wrong_arch_quantized_pad_and_mismatched_source_refused(self):
        from copy import deepcopy
        for location in ("root", "text"):
            invalid = deepcopy(self.c)
            (invalid if location == "root" else invalid["text_config"])["quantization_config"] = {"bits": 4}
            with self.assertRaisesRegex(ValueError, "quantization"):
                qwen4_text_logits_cpu(self.ids, invalid, self.w)
        invalid = deepcopy(self.c)
        invalid["architectures"] = ["WrongWrapper"]
        with self.assertRaisesRegex(ValueError, "architecture"):
            qwen4_text_logits_cpu(self.ids, invalid, self.w)
        invalid = deepcopy(self.c)
        invalid["text_config"]["pad_token_id"] = 5
        with self.assertRaisesRegex(ValueError, "unpadded"):
            qwen4_text_logits_cpu(self.ids, invalid, self.w)
        self.w["lm_head.weight"] = self.w["lm_head.weight"].to(torch.int8)
        with self.assertRaisesRegex(ValueError, "weight dtype"):
            self.run_full(self.ids)

    def test_ple_sharded_vs_single(self):
        expected = self.run_full(self.ids)
        prefix = "model.language_model.layers.0.ple.ple_embedding.ngram_embedding."
        self.w[prefix+"weight"] = torch.cat([self.w.pop(prefix+f"shard_{i}.weight") for i in range(2)])
        self.c["text_config"]["split_ngram_parts"] = 1
        torch.testing.assert_close(expected, self.run_full(self.ids), rtol=0., atol=0.)
