import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from layer_streaming import ExecutionPolicy, LlamaModelAdapter
from layer_streaming.parallel_topology import (
    load_rank_weight_tensors, plan_pipeline_ranks,
)
from test_checkpoint_manifest import expected_tensors
from test_plan import tiny_config


class PipelineTopologyTest(unittest.TestCase):
    def test_eighty_layers_across_one_to_eight_ranks(self):
        plan = LlamaModelAdapter().build_execution_plan(
            tiny_config(num_hidden_layers=80), ExecutionPolicy(vocab_chunk_bytes=4096)
        )
        for count in (1, 2, 3, 4, 8):
            with self.subTest(count=count):
                ranks = plan_pipeline_ranks(plan, range(count))
                self.assertEqual(tuple(len(rank.kv_layer_ids) for rank in ranks),
                                 (27, 27, 26) if count == 3 else
                                 tuple(80 // count for _ in ranks))
                self.assertEqual(tuple(layer for rank in ranks
                                       for layer in rank.kv_layer_ids), tuple(range(80)))
                self.assertIn("model.embed_tokens.weight", ranks[0].weight_names)
                self.assertIn("lm_head.weight", ranks[-1].weight_names)
                self.assertIn("model.norm.weight", ranks[-1].weight_names)
                self.assertEqual(sum(rank.streamed_bytes_per_token for rank in ranks),
                                 plan.stream_bytes_per_token)
                self.assertEqual(sum(rank.host_weight_bytes for rank in ranks),
                                 sum(spec.storage_nbytes for spec in plan.weights.values()
                                     if spec.alias_of is None))

    def test_invalid_devices_and_tied_head_replica(self):
        plan = LlamaModelAdapter().build_execution_plan(
            tiny_config(tie_word_embeddings=True), ExecutionPolicy(vocab_chunk_bytes=4096)
        )
        for devices in ((), (0, 0), range(4)):
            with self.assertRaises(ValueError):
                plan_pipeline_ranks(plan, devices)
        ranks = plan_pipeline_ranks(plan, range(2))
        self.assertIn("model.embed_tokens.weight", ranks[-1].weight_names)
        self.assertIn("lm_head.weight", ranks[-1].weight_names)

    def test_rank_loads_only_owned_tensors_after_metadata_validation(self):
        plan = LlamaModelAdapter().build_execution_plan(
            tiny_config(num_hidden_layers=2), ExecutionPolicy(vocab_chunk_bytes=4096)
        )
        ranks = plan_pipeline_ranks(plan, ("cpu:0", "cpu:1"))
        tensors = expected_tensors(plan.weights.values())
        with TemporaryDirectory() as directory:
            filename = Path(directory) / "model.safetensors"
            save_file(tensors, str(filename))
            for rank in ranks:
                loaded = load_rank_weight_tensors(directory, plan, rank)
                self.assertEqual(set(loaded), set(rank.weight_names))
                self.assertTrue(all(torch.equal(loaded[name], tensors[name])
                                    for name in loaded))
            tensors["model.layers.1.self_attn.q_proj.weight"] = torch.zeros(1)
            save_file(tensors, str(filename))
            with patch("layer_streaming.parallel_topology.safe_open") as opening:
                with self.assertRaisesRegex(ValueError, "shape conflicts"):
                    load_rank_weight_tensors(directory, plan, ranks[1])
                opening.assert_not_called()


if __name__ == "__main__":
    unittest.main()
