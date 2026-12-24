import unittest
import torch
from tools.hf_prefill_partition_probe import partition_capture, compare

class HFPartitionCPU(unittest.TestCase):
    def test_tiny_llama_and_qwen_real_cache_partition(self):
        from transformers import LlamaConfig,LlamaForCausalLM,Qwen3Config,Qwen3ForCausalLM
        for cfg,cls in [(LlamaConfig,LlamaForCausalLM),(Qwen3Config,Qwen3ForCausalLM)]:
            with self.subTest(model=cls.__name__):
                torch.manual_seed(55)
                config=cfg(vocab_size=64,hidden_size=32,intermediate_size=64,num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,head_dim=8, max_position_embeddings=256)
                config._attn_implementation="sdpa"
                model=cls(config).eval()
                ids=[1,2,3,4,5,6,7,8,9,10,11]; forced=[12,13]
                full=partition_capture(model,ids,forced,11,[0,4,5,10,11],device="cpu")
                part=partition_capture(model,ids,forced,5,[0,4,5,10,11],device="cpu")
                self.assertEqual([len(x["tokens"]) for x in part["calls"]],[5,5,1,1,1])
                self.assertEqual(full["input_ids"],part["input_ids"])
                self.assertEqual(compare(full,part)["element_outliers"],0)
                torch.testing.assert_close(full["logits"],part["logits"],atol=2e-6,rtol=2e-5)
                with self.assertRaises(ValueError): partition_capture(model,ids,forced,0,[0],device="cpu")

