import argparse
from contextlib import redirect_stderr
from io import StringIO
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from transformers import LlamaConfig, LlamaForCausalLM
from safetensors.torch import save_file

from tools.qualify_llama_pp2_nccl import (
    load_rank_host_arena, main, parse_ids, plan_case,
)


class PP2NCCLQualificationTest(unittest.TestCase):
    def test_local_checkpoint_plan_and_rank_ownership(self):
        config = LlamaConfig(
            hidden_size=16, intermediate_size=32, num_attention_heads=4,
            num_key_value_heads=2, num_hidden_layers=2, vocab_size=32,
            max_position_embeddings=64, torch_dtype="bfloat16",
        )
        with TemporaryDirectory() as directory:
            checkpoint = Path(directory)
            # This verifies the OLD PP2 manifest / CPU host-loader / plan-only CLI,
            # not HF wrapper export. save_pretrained may import Dynamo/CUDA through
            # Accelerate; write the same real untied HF tensors and config directly.
            model = LlamaForCausalLM(config).to(torch.bfloat16)
            config.to_json_file(checkpoint / "config.json", use_diff=False)
            save_file(model.state_dict(), checkpoint / "model.safetensors", metadata={"format":"pt"})
            _, plan, ranks = plan_case(checkpoint, "pp2")
            self.assertEqual([rank.kv_layer_ids for rank in ranks], [(0,), (1,)])
            self.assertEqual(set(ranks[0].weight_names) & set(ranks[1].weight_names), set())
            self.assertEqual(set(ranks[0].weight_names) | set(ranks[1].weight_names),
                             set(plan.weights))
            for rank in ranks:
                arena, views, allocation, fill = load_rank_host_arena(
                    checkpoint, plan, rank,
                )
                self.assertEqual(arena.numel(), rank.host_weight_bytes)
                self.assertEqual(set(views), set(rank.weight_names))
                self.assertGreaterEqual(allocation, 0)
                self.assertGreaterEqual(fill, 0)
            output = checkpoint / "plan.json"
            result = main(["--checkpoint", str(checkpoint), "--mode", "pp2",
                           "--input-ids", "1,2", "--plan-only", "--output", str(output)])
            self.assertEqual(json.loads(output.read_text()), result)
            self.assertEqual(result["input_ids"], [1, 2])
            self.assertEqual([item["layers"] for item in result["ranks"]],
                             [[0, 1], [1, 2]])
            _, _, single = plan_case(checkpoint, "single")
            self.assertEqual(single[0].kv_layer_ids, (0, 1))
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                main(["--checkpoint", str(checkpoint), "--mode", "pp2",
                      "--input-ids", "32", "--plan-only"])
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                main(["--checkpoint", str(checkpoint), "--mode", "pp2",
                      "--safety-margin-mib", "64", "--output", str(output)])
            next(checkpoint.glob("*.safetensors")).unlink()
            with self.assertRaises(FileNotFoundError):
                plan_case(checkpoint, "pp2")

    def test_bad_ids_rejected(self):
        with self.assertRaises(argparse.ArgumentTypeError):
            parse_ids("1,x")


if __name__ == "__main__":
    unittest.main()
