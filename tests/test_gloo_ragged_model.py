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
    run_two_rank_gloo_ragged_work_item, sync_two_rank_gloo_cancellations,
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
            cache = LocalLayerKVCache(RaggedBatchKVCache(manager, states), rank)
            executor = Llama31DecodeExecutor(config, resident, kv_cache=cache, top_k=3)
            try:
                with torch.inference_mode():
                    batches = (
                        (((1, 2), (3, 4, 5)), ((0, 1), (0, 1, 2))),
                        (((6,),), ((2,),)),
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
                                request_ids=(7, 9) if step == 0 else (7,),
                            )
                            expected_prompts = (
                                ((7, (1, 2)), (9, (3, 4, 5))) if step == 0
                                else ((7, (1, 2, 6)),)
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
