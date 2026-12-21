"""CPU-only sparse work-item regression. The two-environment HF oracle is separate."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from layer_streaming.adapter import ExecutionPolicy
from layer_streaming.kv.errors import KVUnsupportedError
from layer_streaming.moe.adapters import OlmoeModelAdapter, Qwen3MoeModelAdapter
from layer_streaming.moe.olmoe_engine import OlmoeStreamingEngine
from layer_streaming.moe.research import (TinyQwen3MoeReference, Qwen3MoeResearchStreamingEngine,
                                         Qwen3MoeAttentionExecutor, geometry, REFERENCE)
from layer_streaming.qwen3 import Qwen3DecodeExecutor
from tests.test_qwen3_moe_adapter import tiny_qwen3_moe


def config(**kw):
    c = tiny_qwen3_moe(rope_theta=1000000.,rms_norm_eps=1e-6,hidden_act="silu",
                       architectures=["Qwen3MoeForCausalLM"],num_experts=8,num_experts_per_tok=3)
    c.update(kw)
    return c


def fixture(root):
    c = config()
    (root/"config.json").write_text(json.dumps(c))
    side = Qwen3MoeModelAdapter().build_moe_plan(c,ExecutionPolicy())
    generator = torch.Generator().manual_seed(41)
    weights = {n:(torch.ones(s.storage_shape) if s.role=="norm" else
                  torch.randn(s.storage_shape,generator=generator)*.03).bfloat16()
               for n,s in side.execution_plan.weights.items() if not s.alias_of}
    save_file(weights,str(root/"model.safetensors"))


class Qwen3MoeExecutionTest(unittest.TestCase):
    def test_geometry_and_fail_closed(self):
        c=SimpleNamespace(**config(hidden_size=2048,head_dim=128,num_attention_heads=32,num_key_value_heads=4))
        g=geometry(c)
        self.assertEqual((g.num_attention_heads,g.num_key_value_heads,g.head_dim),(32,4,128))
        self.assertEqual([x[2] for x in Qwen3MoeModelAdapter()._attention_shapes(g)],
                         [(4096,2048),(512,2048),(512,2048),(2048,4096)])
        self.assertIs(Qwen3MoeAttentionExecutor._attention_output,Qwen3DecodeExecutor._attention_output)
        self.assertIs(OlmoeStreamingEngine.run,Qwen3MoeResearchStreamingEngine.run)
        with self.assertRaisesRegex(KVUnsupportedError,"not qualified"):
            Qwen3MoeResearchStreamingEngine._attention_plan(c,ExecutionPolicy(),16,"native_flash_sdpa_decode",REFERENCE)
        with self.assertRaisesRegex(KVUnsupportedError,"private B1"):
            Qwen3MoeResearchStreamingEngine(None,None,None,None,kv_runtime=object())
        with self.assertRaisesRegex(ValueError,"expected an OLMoE"):
            OlmoeModelAdapter().build_geometry(dict(config(),model_type="unmapped",architectures=["NotOlmoe"]))
        with self.assertRaisesRegex(ValueError,"RoPE parameters"):
            geometry(SimpleNamespace(**config(rope_parameters={"rope_type":"linear","factor":2})))

    def test_mapping_and_namespace_reject_unsupported_semantics_identically(self):
        for kw in ({"partial_rotary_factor": 0.25}, {"mlp_bias": True}, {"layer_types": ["sliding_attention"]},
                   {"rope_parameters": {"rope_type": "bad"}}, {"quantization_config": {"bits": 4}}):
            c=config(**kw)
            for value in (c, SimpleNamespace(**c)):
                with self.subTest(fields=kw, config=type(value).__name__), self.assertRaises(ValueError):
                    geometry(value)

    def test_expert_index_rejects_missing_duplicate_and_cross_expert_ids(self):
        from dataclasses import replace
        side = Qwen3MoeModelAdapter().build_moe_plan(config(), ExecutionPolicy())
        for change in ("missing", "duplicate", "swap"):
            ids = {l:dict(entries) for l,entries in side.expert_unit_ids_by_layer.items()}
            if change == "missing":
                del ids[0][1]
            elif change == "duplicate":
                ids[0][1] = ids[0][0]
            else:
                ids[0][1],ids[0][0] = ids[0][0],ids[0][1]
            with self.subTest(change=change), self.assertRaises(ValueError):
                replace(side, expert_unit_ids_by_layer=ids)
        with self.assertRaises(TypeError):
            side.expert_unit_ids_by_layer[0][0] = "wrong"

    def test_cpu_eager_provider_is_private_and_rejects_non_cpu(self):
        from layer_streaming.attention.paged.dispatcher import default_paged_registry
        from layer_streaming.moe.cpu_eager_reference import TinyCPUEagerReference, registry
        public = default_paged_registry(load_cuda=False)
        self.assertNotIn(TinyCPUEagerReference.name, public.list())
        provider = registry().get(TinyCPUEagerReference.name).attention_backend
        self.assertEqual(provider.capability().architectures, ("cpu",))
        self.assertTrue(provider.capability().requires_full_score_matrix)
        fake = SimpleNamespace(query=SimpleNamespace(device=torch.device("cuda")))
        with self.assertRaisesRegex(ValueError, "CPU BF16 only"):
            provider.decode(fake)
        self.assertIsNot(Qwen3MoeResearchStreamingEngine._attention_plan,
                         OlmoeStreamingEngine._attention_plan)

    def test_research_rejects_large_checkpoint_before_weights(self):
        with TemporaryDirectory() as tmp:
            p=Path(tmp)
            (p/"config.json").write_text(json.dumps(config(hidden_size=2048,moe_intermediate_size=768,
                num_experts=128,num_experts_per_tok=8,num_attention_heads=32,num_key_value_heads=4,
                num_hidden_layers=48,head_dim=128,vocab_size=151936)))
            with patch.object(Qwen3MoeModelAdapter,"build_moe_plan",side_effect=AssertionError("built before guard")):
                with self.assertRaisesRegex(ValueError,"128 MiB"):
                    TinyQwen3MoeReference(p)

    def test_request_isolation_ragged_across_page_and_cleanup(self):
        with TemporaryDirectory() as tmp:
            p=Path(tmp)
            fixture(p)
            prompts=[[1,5,7],list(range(1,17))]
            steps=([11,21],[13,23])
            def run(indices):
                results={}
                with TinyQwen3MoeReference(p,max_context_tokens=20) as model:
                    inputs={i:prompts[i] for i in indices}
                    for step in range(3):
                        outputs=model.step(inputs)
                        for i in indices:
                            results[i,step]=outputs[i].clone()
                        if step<2:
                            inputs={i:[steps[step][i]] for i in indices}
                    self.assertEqual(tuple(model.states[i].sequence_length for i in indices),
                                     tuple(len(prompts[i])+2 for i in indices))
                    with self.assertRaisesRegex(ValueError,"context budget"):
                        model.step({indices[0]:list(range(20))})
                self.assertEqual(model.manager.page_pool.allocated_pages,0)
                with self.assertRaisesRegex(RuntimeError,"closed or failed"):
                    model.step({indices[0]:[1]})
                return results
            both=run((0,1))
            for i in range(2):
                for key,logits in run((i,)).items():
                    torch.testing.assert_close(both[key],logits,atol=0,rtol=0)


if __name__ == "__main__":
    unittest.main()
