"""Cold deterministic HF-vs-Cascade CPU differential tests."""
import unittest

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from layer_streaming import ExecutionPolicy, Llama31DecodeExecutor, LlamaModelAdapter, PlacementMode


ATOL = 5e-2  # BF16 projections and paged attention accumulate in a different order than HF.
RTOL = 5e-2


class _Resident:
    device = torch.device("cpu")

    def __init__(self, tensors):
        self.tensors = tensors

    def __getitem__(self, name):
        return self.tensors[name]


class OrcaLlamaDifferentialTest(unittest.TestCase):
    def _fixture(self, *, layers=2, hidden=32, heads=4, kv_heads=2, seed=991):
        torch.manual_seed(seed)
        config = LlamaConfig(
            vocab_size=101, hidden_size=hidden, intermediate_size=hidden * 2,
            num_hidden_layers=layers, num_attention_heads=heads,
            num_key_value_heads=kv_heads, max_position_embeddings=96,
            tie_word_embeddings=False, torch_dtype="bfloat16", bos_token_id=1,
            eos_token_id=2,
        )
        model = LlamaForCausalLM(config).to(torch.bfloat16).eval()
        weights = model.state_dict()
        plan = LlamaModelAdapter().build_plan(config, ExecutionPolicy(
            embedding_mode=PlacementMode.RESIDENT, lm_head_mode=PlacementMode.RESIDENT,
            vocab_chunk_bytes=4096))
        return config, model, weights, plan

    def _cascade(self, config, weights, plan, chunks, *, copied_units):
        executor = Llama31DecodeExecutor(
            config, _Resident(weights), top_k=8, return_full_logits=True,
            max_cache_length=64, kv_block_size=16, allow_kv_reference=True)
        outputs = []
        try:
            with torch.inference_mode():
                for ids in chunks:
                    state = executor.begin(ids)
                    for unit in plan.units:
                        if hasattr(unit, "tensors"):
                            names = (item.weight_name for item in unit.tensors)
                        else:
                            names = (piece.tensor.key for piece in unit.pieces)
                        unit_weights = {name: weights[name] for name in names}
                        if copied_units:
                            unit_weights = {name: value.clone()
                                            for name, value in unit_weights.items()}
                        state = executor(unit, unit_weights, state)
                    outputs.append(executor.finish(state))
        finally:
            executor.close()
        return outputs

    def _hf(self, model, chunks):
        outputs, past = [], None
        with torch.inference_mode():
            for ids in chunks:
                result = model(ids, past_key_values=past, use_cache=True)
                outputs.append(result.logits.float())
                past = result.past_key_values
        return outputs

    def _assert_logits(self, actual, expected, label):
        self.assertTrue(torch.isfinite(actual).all(), label)
        self.assertTrue(torch.isfinite(expected).all(), label)
        diff = (actual - expected).abs()
        maximum = float(diff.max())
        torch.testing.assert_close(actual, expected, atol=ATOL, rtol=RTOL,
                                   msg=lambda msg: f"{label}: max_diff={maximum:.8f}; {msg}")
        actual_argmax = actual.argmax(-1)
        expected_argmax = expected.argmax(-1)
        margins = expected.topk(2, dim=-1).values
        minimum_margin = float((margins[..., 0] - margins[..., 1]).min())
        self.assertTrue(torch.equal(actual_argmax, expected_argmax),
                        f"{label}: max_diff={maximum:.8f}, min_margin={minimum_margin:.8f}")

    def test_fp16_generic_plan_matches_hf_across_page_boundary(self):
        """CPU weight copies exercise the unit ABI, without any CUDA transfer."""
        config, model, _, _ = self._fixture()
        config.torch_dtype = torch.float16
        model.half()
        weights = model.state_dict()
        policy = ExecutionPolicy.from_config(
            config, embedding_mode=PlacementMode.RESIDENT,
            lm_head_mode=PlacementMode.RESIDENT, vocab_chunk_bytes=4096)
        plan = LlamaModelAdapter().build_execution_plan(config, policy)
        chunks = torch.arange(1, 24).view(1, -1).split((17, 1, 5), dim=1)
        oracle = self._hf(model, chunks)
        resident = self._cascade(config, weights, plan, chunks, copied_units=False)
        copied = self._cascade(config, weights, plan, chunks, copied_units=True)
        for step, expected in enumerate(oracle):
            with self.subTest(step=step):
                logits = resident[step].logits
                self._assert_logits(logits, expected, "fp16")
                torch.testing.assert_close(logits, expected, atol=0.002, rtol=0.002)
                torch.testing.assert_close(logits, copied[step].logits, atol=0, rtol=0)

    def test_prefill_decode_suffix_long_and_weight_modes_match_hf(self):
        scenarios = (
            ("q1_prefill_then_decode", ([[1]], [[17]])),
            ("explicit_suffix", ([[1, 7, 9]], [[11, 13, 15]])),
            ("long_cross_page", ([list(range(1, 18))], [[19]], [[21, 23, 25, 27, 29]])),
        )
        for layers, hidden, heads, kv_heads in ((1, 24, 4, 2), (2, 32, 4, 1)):
            config, model, weights, plan = self._fixture(
                layers=layers, hidden=hidden, heads=heads, kv_heads=kv_heads,
                seed=900 + layers + kv_heads)
            for name, raw_chunks in scenarios:
                chunks = tuple(torch.tensor(item, dtype=torch.long) for item in raw_chunks)
                oracle = self._hf(model, chunks)
                resident = self._cascade(config, weights, plan, chunks, copied_units=False)
                streamed = self._cascade(config, weights, plan, chunks, copied_units=True)
                for index, expected in enumerate(oracle):
                    label = f"{layers=} {kv_heads=} {name} chunk={index}"
                    self._assert_logits(resident[index].logits, expected, label + " resident")
                    self._assert_logits(streamed[index].logits, expected, label + " streamed")
                    torch.testing.assert_close(resident[index].logits, streamed[index].logits,
                                               atol=0, rtol=0)
                    self.assertTrue(torch.equal(resident[index].topk_indices,
                                                streamed[index].topk_indices))


if __name__ == "__main__":
    unittest.main()
