import unittest
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from layer_streaming import ExecutionPolicy, LlamaModelAdapter, MultiDtypeWeightStore
from layer_streaming.packed_quant import (
    decode_packed_int4, packed_int4_layout, validate_packed_int4_checkpoint,
)
from tests.test_checkpoint_manifest import expected_tensors
from tests.test_plan import tiny_config
from layer_streaming.policy_resolution import resolve_execution_policy


def pack_rows(values, order=range(8)):
    packed = torch.zeros(values.shape[0], values.shape[1] // 8, dtype=torch.int32)
    for index, offset in enumerate(order):
        packed |= values[:, offset::8].to(torch.int32) << (4 * index)
    return packed


class PackedInt4Test(unittest.TestCase):
    def test_metadata_preflight_rejects_bad_scale_and_layout(self):
        plan = LlamaModelAdapter().build_execution_plan(
            tiny_config(num_hidden_layers=1), ExecutionPolicy(vocab_chunk_bytes=4096)
        )
        tensors = expected_tensors(plan.weights.values())
        projections = [spec for spec in plan.weights.values()
                       if spec.role.startswith("attention_") or spec.role.startswith("mlp_")]
        for spec in projections:
            tensors.pop(spec.name)
            out_features, in_features = spec.logical_shape
            prefix = spec.name.removesuffix(".weight")
            tensors[prefix + ".qweight"] = torch.zeros(in_features, out_features // 8,
                                                        dtype=torch.int32)
            tensors[prefix + ".qzeros"] = torch.zeros(in_features // 32,
                                                       out_features // 8, dtype=torch.int32)
            tensors[prefix + ".scales"] = torch.ones(in_features // 32,
                                                      out_features, dtype=torch.float16)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "model.safetensors"
            save_file(tensors, str(path))
            layout, group = packed_int4_layout({
                "quant_method": "awq", "bits": 4, "group_size": 32,
                "zero_point": True, "version": "gemm",
            })
            validate_packed_int4_checkpoint(directory, plan, layout, group)
            name = projections[0].name.removesuffix(".weight") + ".scales"
            tensors[name] = tensors[name][:-1]
            save_file(tensors, str(path))
            with self.assertRaisesRegex(ValueError, "shape conflicts"):
                validate_packed_int4_checkpoint(directory, plan, layout, group)
        with self.assertRaisesRegex(ValueError, "unsupported AWQ layout"):
            packed_int4_layout({"quant_method": "awq", "bits": 4,
                                "group_size": 32, "zero_point": True,
                                "version": "gemv"})

    def test_dense_store_loads_awq_and_gptq_source(self):
        for layout in ("awq_gemm", "gptq"):
            with self.subTest(layout=layout), TemporaryDirectory() as directory:
                config = tiny_config(num_hidden_layers=1)
                config["quantization_config"] = (
                    {"quant_method": "awq", "bits": 4, "group_size": 32,
                     "zero_point": True, "version": "gemm"}
                    if layout == "awq_gemm" else
                    {"quant_method": "gptq", "bits": 4, "group_size": 32,
                     "desc_act": False}
                )
                policy = ExecutionPolicy.from_config(config, vocab_chunk_bytes=4096)
                self.assertEqual(policy.weight_format.value, "bf16")
                plan = LlamaModelAdapter().build_execution_plan(config, policy)
                tensors = expected_tensors(plan.weights.values())
                for spec in plan.weights.values():
                    if spec.role not in {
                        "attention_q", "attention_k", "attention_v", "attention_o",
                        "mlp_gate", "mlp_up", "mlp_down",
                    }:
                        continue
                    tensors.pop(spec.name)
                    out_features, in_features = spec.logical_shape
                    prefix = spec.name.removesuffix(".weight")
                    shape = ((in_features, out_features // 8) if layout == "awq_gemm"
                             else (in_features // 8, out_features))
                    tensors[prefix + ".qweight"] = torch.full(
                        shape, 0 if layout == "awq_gemm" else 0x11111111,
                        dtype=torch.int32,
                    )
                    tensors[prefix + ".qzeros"] = torch.zeros(
                        in_features // 32, out_features // 8, dtype=torch.int32)
                    tensors[prefix + ".scales"] = torch.ones(
                        in_features // 32, out_features, dtype=torch.float16)
                    if layout == "gptq":
                        tensors[prefix + ".g_idx"] = (
                            torch.arange(in_features, dtype=torch.int32) // 32
                        )
                save_file(tensors, str(Path(directory) / "model.safetensors"))
                (Path(directory) / "config.json").write_text(
                    json.dumps(config), encoding="utf-8",
                )
                validate_packed_int4_checkpoint(directory, plan, layout, 32)
                self.assertTrue(LlamaModelAdapter().validate_checkpoint(
                    directory, config, policy,
                ).ok)
                with self.assertRaisesRegex(ValueError, "conflicts with checkpoint"):
                    resolve_execution_policy(
                        config, weight_format="int4_dequant_bf16_fallback",
                    )
                allocate = torch.empty

                def cpu_allocate(*args, **kwargs):
                    kwargs.pop("pin_memory", None)
                    return allocate(*args, **kwargs)

                with patch("layer_streaming.multi_dtype_store.torch.empty",
                           side_effect=cpu_allocate):
                    with MultiDtypeWeightStore(plan) as store:
                        store.load_checkpoint(directory)
                        weight = store.view("model.layers.0.self_attn.q_proj.weight")
                        self.assertEqual(weight.dtype, torch.bfloat16)
                        self.assertTrue(torch.equal(weight, torch.zeros_like(weight)))
                if layout == "gptq":
                    name = "model.layers.0.self_attn.q_proj.g_idx"
                    tensors[name][0] = 1
                    save_file(tensors, str(Path(directory) / "model.safetensors"))
                    with self.assertRaisesRegex(ValueError, "act-order indices"):
                        validate_packed_int4_checkpoint(directory, plan, layout, 32)

    def test_awq_gemm_and_unpermuted_gptq_match_direct_equations(self):
        torch.manual_seed(13)
        codes = torch.randint(0, 16, (32, 16), dtype=torch.int32)
        zeros = torch.randint(1, 15, (1, 16), dtype=torch.int32)
        scales = torch.rand(1, 16, dtype=torch.float16) + 0.25
        expected = ((codes - zeros).to(torch.float16) * scales).t()
        order = (0, 2, 4, 6, 1, 3, 5, 7)
        awq = decode_packed_int4(
            pack_rows(codes, order), pack_rows(zeros, order), scales,
            layout="awq_gemm", group_size=32,
        )
        gptq_qweight = torch.zeros(4, 16, dtype=torch.int32)
        for offset in range(8):
            gptq_qweight |= codes[offset::8] << (4 * offset)
        gptq = decode_packed_int4(
            gptq_qweight, pack_rows(zeros - 1), scales,
            layout="gptq", group_size=32,
            g_idx=torch.zeros(32, dtype=torch.int32),
        )
        torch.testing.assert_close(awq, expected, atol=0, rtol=0)
        torch.testing.assert_close(gptq, expected, atol=0, rtol=0)

    def test_unknown_layout_and_bad_metadata_fail(self):
        weight = torch.zeros(32, 2, dtype=torch.int32)
        zeros = torch.zeros(1, 2, dtype=torch.int32)
        scales = torch.ones(1, 16, dtype=torch.float16)
        with self.assertRaisesRegex(ValueError, "unsupported packed INT4 layout"):
            decode_packed_int4(weight, zeros, scales, layout="awq_gemv",
                               group_size=32)
        with self.assertRaisesRegex(ValueError, "qweight shape"):
            decode_packed_int4(weight[:1], zeros, scales, layout="awq_gemm",
                               group_size=32)
        with self.assertRaisesRegex(ValueError, "act-order"):
            decode_packed_int4(torch.zeros(4, 16, dtype=torch.int32), zeros,
                               scales, layout="gptq", group_size=32,
                               g_idx=torch.ones(32, dtype=torch.int32))


if __name__ == "__main__":
    unittest.main()
