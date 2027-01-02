"""Two CPU Gloo processes execute a tiny packed Llama PP work item."""

from datetime import timedelta
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch
import torch.distributed as dist
from transformers import LlamaConfig, LlamaForCausalLM

from layer_streaming import ExecutionPolicy, Llama31DecodeExecutor, LlamaModelAdapter
from layer_streaming.cross_node import CrossNodeEdge, GlooActivationTransport
from layer_streaming.kv import PagedKVRuntime, RaggedBatchKVCache
from layer_streaming.parallel_topology import LocalLayerKVCache, plan_pipeline_ranks
from layer_streaming.pipeline_batch import (
    run_two_rank_gloo_ragged_work_item, sync_two_rank_gloo_admissions,
    sync_two_rank_gloo_cancellations,
)


class Resident(dict):
    device = torch.device("cpu")


def _run_rank(rank_id, init_file, results):
    try:
        dist.init_process_group(
            "gloo", init_method="file://" + init_file, rank=rank_id,
            world_size=2, timeout=timedelta(seconds=10),
        )
        torch.manual_seed(53)
        config = LlamaConfig(
            hidden_size=16, intermediate_size=32, num_attention_heads=4,
            num_key_value_heads=2, num_hidden_layers=2, vocab_size=32,
            max_position_embeddings=64,
        )
        reference = LlamaForCausalLM(config).to(torch.bfloat16).eval()
        all_weights = reference.state_dict()
        plan = LlamaModelAdapter().build_execution_plan(
            config, ExecutionPolicy(vocab_chunk_bytes=4096),
        )
        rank = plan_pipeline_ranks(plan, ("cpu:0", "cpu:1"))[rank_id]
        resident = Resident({name: all_weights[name] for name in rank.weight_names
                             if name in all_weights})
        forward = CrossNodeEdge("pp", 0, 1, "node-a", "node-b")
        backward = CrossNodeEdge("pp_result", 1, 0, "node-b", "node-a")
        transport = GlooActivationTransport((forward, backward))
        with PagedKVRuntime(
            layer_count=1, num_query_heads=4, num_kv_heads=2,
            head_dim=4, page_count=2, page_size=16,
            dtype=torch.bfloat16, device="cpu", allow_reference=True,
        ) as manager:
            states = [manager.create_request(16, request_id=item) for item in (7, 9)]
            cache = LocalLayerKVCache(RaggedBatchKVCache.legacy(manager, states), rank)
            executor = Llama31DecodeExecutor(config, resident, kv_cache=cache, top_k=3)
            try:
                with torch.inference_mode():
                    batches = (
                        (((1, 2), (3, 4, 5)), ((0, 1), (0, 1, 2))),
                        (((6,), (8, 9)), ((2,), (0, 1))),
                    )
                    for step, (tokens, positions) in enumerate(batches):
                        if rank_id == 0:
                            flat = tuple(value for item in tokens for value in item)
                            flat_positions = tuple(value for item in positions for value in item)
                            endpoints = tuple(
                                sum(len(item) for item in tokens[:index + 1]) - 1
                                for index in range(len(tokens))
                            )
                            output = run_two_rank_gloo_ragged_work_item(
                                transport, forward, backward, rank, plan,
                                executor, resident, step=step,
                                input_ids=torch.tensor([flat]),
                                position_ids=torch.tensor([flat_positions]),
                                output_positions=torch.tensor(endpoints),
                                request_ids=(7, 9) if step == 0 else (7, 11),
                            )
                            expected_prompts = (
                                ((7, (1, 2)), (9, (3, 4, 5))) if step == 0
                                else ((7, (1, 2, 6)), (11, (8, 9)))
                            )
                            for request_id, prompt in expected_prompts:
                                expected = reference(torch.tensor([prompt])).logits[0, -1]
                                values, indices = torch.topk(expected, 3)
                                actual_values, actual_indices = output[request_id]
                                torch.testing.assert_close(
                                    actual_values, values.float(), atol=3e-2, rtol=3e-2,
                                )
                                if set(actual_indices.tolist()) != set(indices.tolist()):
                                    raise AssertionError("PP Top-K indices changed")
                        else:
                            run_two_rank_gloo_ragged_work_item(
                                transport, forward, backward, rank, plan,
                                executor, resident, step=step,
                            )
                        if step == 0:
                            sync_two_rank_gloo_cancellations(
                                transport, forward, backward, rank, cache,
                                step=step, request_ids=(9,) if rank_id == 0 else (),
                            )
                            if tuple(state.request_id for state in cache.states) != (7,):
                                raise AssertionError("PP cancellation left an old KV request")
                            if rank_id == 0:
                                cache.cache.states += (manager.create_request(
                                    16, request_id=11,
                                ),)
                            sync_two_rank_gloo_admissions(
                                transport, forward, backward, rank, cache,
                                step=step,
                                admissions=((11, 16),) if rank_id == 0 else (),
                            )
                            if tuple(state.request_id for state in cache.states) != (7, 11):
                                raise AssertionError("late PP request was not mirrored")
                    if rank_id == 0:
                        cache.cache.states += tuple(
                            manager.create_request(16, request_id=item)
                            for item in (12, 13)
                        )
                    else:
                        original_create = manager.create_request

                        def fail_second(capacity, request_id=None):
                            if request_id == 13:
                                raise RuntimeError("injected admission failure")
                            return original_create(capacity, request_id=request_id)

                        manager.create_request = fail_second
                    try:
                        sync_two_rank_gloo_admissions(
                            transport, forward, backward, rank, cache, step=2,
                            admissions=((12, 16), (13, 16)) if rank_id == 0 else (),
                        )
                    except (RuntimeError, ValueError) as error:
                        expected = ("acknowledgement" if rank_id == 0
                                    else "injected admission failure")
                        if expected not in str(error):
                            raise
                    else:
                        raise AssertionError("PP admission failure was not propagated")
                    if rank_id == 1:
                        manager.create_request = original_create
                    if tuple(state.request_id for state in cache.states) != (7, 11):
                        raise AssertionError("failed PP admission changed KV requests")
                    if rank_id == 0:
                        cache.cache.states += (manager.create_request(16, request_id=12),)
                    sync_two_rank_gloo_admissions(
                        transport, forward, backward, rank, cache, step=3,
                        admissions=((12, 16),) if rank_id == 0 else (),
                    )
                    sync_two_rank_gloo_cancellations(
                        transport, forward, backward, rank, cache, step=4,
                        request_ids=(12,) if rank_id == 0 else (),
                    )
                    if tuple(state.request_id for state in cache.states) != (7, 11):
                        raise AssertionError("PP admission retry or cancellation failed")
                    if rank_id == 0:
                        executor.kv_cache = LocalLayerKVCache(
                            RaggedBatchKVCache.legacy(manager, cache.states[:1]), rank,
                        )
                    try:
                        subset = run_two_rank_gloo_ragged_work_item(
                            transport, forward, backward, rank, plan,
                            executor, resident, step=4,
                            **(dict(
                                input_ids=torch.tensor([[10]]),
                                position_ids=torch.tensor([[3]]),
                                output_positions=torch.tensor([0]),
                                request_ids=(7,),
                            ) if rank_id == 0 else {}),
                        )
                    finally:
                        executor.kv_cache = cache
                    if rank_id == 0:
                        expected = reference(torch.tensor([[1, 2, 6, 10]])).logits[0, -1]
                        _, expected_indices = torch.topk(expected, 3)
                        if set(subset[7][1].tolist()) != set(expected_indices.tolist()):
                            raise AssertionError("PP subset request output changed")
                    if tuple(state.request_id for state in cache.states) != (7, 11):
                        raise AssertionError("PP subset work lost inactive KV")
                    failing_key = (
                        "model.layers.0.self_attn.q_proj.weight" if rank_id == 0
                        else "model.layers.1.self_attn.q_proj.weight"
                    )
                    if rank_id == 1:
                        missing = resident.pop(failing_key)
                    try:
                        run_two_rank_gloo_ragged_work_item(
                            transport, forward, backward, rank, plan,
                            executor, resident, step=5,
                            **(dict(
                                input_ids=torch.tensor([[10, 11]]),
                                position_ids=torch.tensor([[4, 2]]),
                                output_positions=torch.tensor([0, 1]),
                                request_ids=(7, 11),
                            ) if rank_id == 0 else {}),
                        )
                    except (RuntimeError, KeyError) as error:
                        if rank_id == 0 and "PP remote model stage failed" not in str(error):
                            raise
                    else:
                        raise AssertionError("remote model failure was not propagated")
                    if rank_id == 1:
                        resident[failing_key] = missing
                    sync_two_rank_gloo_cancellations(
                        transport, forward, backward, rank, cache, step=5,
                        request_ids=(7, 11) if rank_id == 0 else (),
                    )
                    if cache.states:
                        raise AssertionError("failed PP requests retained KV")
                    if rank_id == 0:
                        cache.cache.states += (manager.create_request(16, request_id=20),)
                    sync_two_rank_gloo_admissions(
                        transport, forward, backward, rank, cache, step=6,
                        admissions=((20, 16),) if rank_id == 0 else (),
                    )
                    if rank_id == 0:
                        missing = resident.pop(failing_key)
                    try:
                        run_two_rank_gloo_ragged_work_item(
                            transport, forward, backward, rank, plan,
                            executor, resident, step=7,
                            **(dict(
                                input_ids=torch.tensor([[1]]),
                                position_ids=torch.tensor([[0]]),
                                output_positions=torch.tensor([0]),
                                request_ids=(20,),
                            ) if rank_id == 0 else {}),
                        )
                    except (RuntimeError, KeyError) as error:
                        if rank_id == 1 and "PP source stage failed" not in str(error):
                            raise
                    else:
                        raise AssertionError("source model failure was not propagated")
                    if rank_id == 0:
                        resident[failing_key] = missing
                    sync_two_rank_gloo_cancellations(
                        transport, forward, backward, rank, cache, step=7,
                        request_ids=(20,) if rank_id == 0 else (),
                    )
                    if cache.states:
                        raise AssertionError("source failure retained KV")
            finally:
                cache.close()
                executor.close()
            if manager.page_pool.allocated_pages:
                raise AssertionError("rank-local KV pages remain allocated")
        results.put((rank_id, "ok"))
    except Exception as error:
        results.put((rank_id, repr(error)))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


class GlooRaggedModelTest(unittest.TestCase):
    @unittest.skipUnless(dist.is_gloo_available(), "CPU Gloo unavailable")
    def test_two_rank_packed_prefill_decode_and_kv_release(self):
        context = get_context("spawn")
        with TemporaryDirectory() as directory:
            queue = context.Queue()
            init_file = str(Path(directory) / "init")
            ranks = [context.Process(target=_run_rank, args=(rank, init_file, queue))
                     for rank in (0, 1)]
            for process in ranks:
                process.start()
            for process in ranks:
                process.join(timeout=20)
                if process.is_alive():
                    process.terminate()
                    process.join(timeout=2)
            self.assertEqual([process.exitcode for process in ranks], [0, 0])
            self.assertEqual(dict(queue.get(timeout=1) for _ in ranks), {0: "ok", 1: "ok"})


if __name__ == "__main__":
    unittest.main()
