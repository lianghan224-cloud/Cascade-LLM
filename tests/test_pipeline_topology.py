import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch
from threading import Thread

import torch
from safetensors.torch import save_file

from layer_streaming import ExecutionPolicy, LlamaModelAdapter
from layer_streaming.parallel_topology import (
    LocalLayerKVCache, PipelineStepCoordinator, load_rank_weight_tensors,
    plan_pipeline_ranks,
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

    def test_ordered_handoff_empty_batch_and_step_reuse(self):
        for count in (1, 2, 3, 4, 8):
            with self.subTest(count=count):
                coordinator = PipelineStepCoordinator(count, 2)
                for step in range(2):
                    for microbatch in range(2):
                        shape = (0 if microbatch else 2, 3, 16)
                        for rank in range(count):
                            coordinator.submit(rank=rank, step=step,
                                               microbatch=microbatch, shape=shape)
                self.assertEqual(coordinator.expected, (2, 0, 0))

    def test_duplicate_shape_timeout_and_abort(self):
        coordinator = PipelineStepCoordinator(2, 1)
        with self.assertRaises(TimeoutError):
            coordinator.submit(rank=1, step=0, microbatch=0,
                               shape=(1, 2, 16), timeout_seconds=0.001)
        coordinator.submit(rank=0, step=0, microbatch=0, shape=(1, 2, 16))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            coordinator.submit(rank=0, step=0, microbatch=0, shape=(1, 2, 16))
        with self.assertRaisesRegex(ValueError, "shape changed"):
            coordinator.submit(rank=1, step=0, microbatch=0, shape=(1, 3, 16))
        coordinator.submit(rank=1, step=0, microbatch=0, shape=(1, 2, 16))
        with self.assertRaisesRegex(ValueError, "activation shape"):
            coordinator.submit(rank=0, step=1, microbatch=0, shape=(-1, 2, 16))
        result = []
        waiting = Thread(target=lambda: result.append(self._wait_for_abort(coordinator)))
        waiting.start()
        coordinator.abort(ValueError("rank failure"))
        waiting.join(timeout=1)
        self.assertEqual(result, ["rank failure"])

    def test_rank_local_kv_remaps_global_layer_ids(self):
        class Cache:
            calls = []

            def sequence_length(self):
                return 4

            def append_only(self, layer, key, value):
                self.calls.append(("append", layer))

            def attend(self, layer, query, **kwargs):
                self.calls.append(("attend", layer))

            def close(self):
                self.calls.append(("close",))

        plan = LlamaModelAdapter().build_execution_plan(
            tiny_config(num_hidden_layers=3), ExecutionPolicy(vocab_chunk_bytes=4096)
        )
        rank = plan_pipeline_ranks(plan, ("cpu:0", "cpu:1"))[1]
        cache = Cache()
        view = LocalLayerKVCache(cache, rank)
        self.assertEqual(view.sequence_length(), 4)
        view.append_only(2, None, None)
        view.attend(2, None)
        with self.assertRaisesRegex(ValueError, "not owned"):
            view.append_only(1, None, None)
        view.close()
        self.assertEqual(cache.calls, [("append", 0), ("attend", 0), ("close",)])

    @staticmethod
    def _wait_for_abort(coordinator):
        try:
            coordinator.submit(rank=1, step=1, microbatch=0,
                               shape=(1, 2, 16), timeout_seconds=1)
        except RuntimeError as error:
            return str(error.__cause__)


if __name__ == "__main__":
    unittest.main()
