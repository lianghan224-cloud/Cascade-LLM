"""CPU storage tests with physical bytes and a pageable allocation substitute."""
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from safetensors.torch import save_file

import layer_streaming.multi_dtype_store as store
from tests.test_t08_tied_storage import fixture, EMBED, HEAD


def pageable_store(plan, mode="full_pinned"):
    original = torch.empty

    def allocate(*args, **kwargs):
        kwargs.pop("pin_memory", None)
        return original(*args, **kwargs)

    with patch("torch.empty", side_effect=allocate):
        return store.MultiDtypeWeightStore(plan, mode)


class ArenaReads(unittest.TestCase):
    def test_partial_io_and_byte_preservation(self):
        class Partial(io.BytesIO):
            def readinto(self, view):
                self.assertion(len(view))
                return super().readinto(view[:65521])
        data = bytes(range(256)) * 4381
        with torch.inference_mode():
            for dtype in (torch.uint8, torch.int16, torch.bfloat16, torch.float16, torch.float32):
                n = len(data)//torch.empty(0, dtype=dtype).element_size()
                owner = torch.zeros(n+2, dtype=dtype)
                target = owner[1:-1].view(2, -1)
                packet = Partial(b"prefix"+data)
                packet.assertion = lambda count: self.assertLessEqual(count, 1 << 20)
                store._read_weight(packet, 6, target)
                self.assertEqual(target.view(torch.uint8).numpy().tobytes(), data)
                self.assertEqual(owner[0].item(), 0)
                self.assertEqual(owner[-1].item(), 0)
                with self.assertRaisesRegex(ValueError, "truncated"):
                    store._read_weight(io.BytesIO(data[:-1]), 0, target)

    def test_physical_and_logical_ownership(self):
        for mode, sharded in (("both", False), ("both", True), ("single", False), ("untied", True)):
            with TemporaryDirectory() as tmp, self.subTest(mode=mode, sharded=sharded):
                root = Path(tmp)
                _, _, plan, data = fixture(root, mode, sharded)
                with pageable_store(plan) as arena:
                    with torch.inference_mode():
                        record = arena.load_checkpoint(root)
                    self.assertEqual(set(record.tensors), set(data))
                    self.assertEqual(arena.load_generation, 1)
                    for key, tensor in data.items():
                        self.assertTrue(torch.equal(arena.view(key).view(torch.uint8), tensor.view(torch.uint8)))
                    self.assertEqual(arena.view(HEAD).data_ptr() == arena.view(EMBED).data_ptr(), mode != "untied")

    def test_staging_and_partial_rank_reads(self):
        from layer_streaming.parallel_topology import plan_pipeline_ranks, slice_pipeline_execution_plan

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, _, plan, tensors = fixture(root, "both", True)
            for rank in plan_pipeline_ranks(plan, ["cpu:0", "cpu:1"]):
                local = slice_pipeline_execution_plan(plan, rank)
                with pageable_store(local, "pinned_staging") as arena:
                    with patch.object(store, "_read_weight", wraps=store._read_weight) as read:
                        manifest = arena.load_checkpoint(root, allow_extra=True)
                    real = {name for name in rank.weight_names if name != HEAD}
                    self.assertLess(len(real), len(manifest.tensors))
                    self.assertEqual(read.call_count, len(real))
                    for name in real:
                        self.assertTrue(torch.equal(arena.view(name), tensors[name]))
                    self.assertEqual(arena.pageable_bytes, local.host_arena_bytes)
                    self.assertEqual(arena.pinned_bytes, local.slot_bytes * local.slot_count)

    def test_sparse_expert_logical_regions(self):
        from layer_streaming import ExecutionPolicy, adapter_for_config
        from tests.test_mixtral_adapter import tiny_mixtral
        from tests.test_checkpoint_manifest import expected_tensors

        config = tiny_mixtral()
        plan = adapter_for_config(config).build_moe_plan(
            config, ExecutionPolicy(vocab_chunk_bytes=4096)).execution_plan
        tensors = expected_tensors(plan.weights.values())
        for i, tensor in enumerate(tensors.values(), 1):
            tensor.fill_(i)
        self.assertTrue(any(".experts." in name for name in tensors))
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            config.save_pretrained(root)
            save_file(tensors, root/"model.safetensors")
            with pageable_store(plan, "pinned_staging") as arena:
                with patch.object(store, "_read_weight", wraps=store._read_weight) as read:
                    arena.load_checkpoint(root)
                self.assertEqual(read.call_count, len(tensors))
                self.assertTrue(all(torch.equal(arena.view(key), tensor) for key, tensor in tensors.items()))

    def test_reject_conflict_and_changed_shard(self):
        for issue in ("conflict", "replaced", "truncated"):
            with TemporaryDirectory() as tmp, self.subTest(issue=issue):
                root = Path(tmp)
                _, _, plan, tensors = fixture(root, "conflict" if issue == "conflict" else "both", True)
                original = store._load_shard
                def change(filename, *args):
                    if issue == "truncated":
                        Path(filename).write_bytes(b"truncated")
                    elif issue == "replaced":
                        # Replace the redundant shard while the primary payload is being read.
                        temp = root/"replacement"
                        save_file({HEAD: tensors[HEAD].clone()+1}, temp)
                        temp.replace(root/"end.safetensors")
                    return original(filename, *args)
                with pageable_store(plan) as arena, patch.object(store, "_load_shard", side_effect=change) as read:
                    with self.assertRaises(ValueError):
                        arena.load_checkpoint(root, allow_extra=True)
                    if issue == "conflict":
                        read.assert_not_called()
                    else:
                        self.assertEqual(arena.regions, {})
                    self.assertEqual(arena.load_generation, 0)
