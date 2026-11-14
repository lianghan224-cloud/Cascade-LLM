"""CPU Gloo PP runs the existing continuous batch and SSE service contracts."""

from datetime import timedelta
from multiprocessing import get_context
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import torch
import torch.distributed as dist
from transformers import LlamaConfig, LlamaForCausalLM

from layer_streaming import (
    ContinuousBatchScheduler, ExecutionPolicy, Llama31DecodeExecutor,
    LlamaModelAdapter, SamplingConfig,
)
from layer_streaming.cross_node import CrossNodeEdge, GlooActivationTransport
from layer_streaming.kv import PagedKVRuntime
from layer_streaming.parallel_topology import plan_pipeline_ranks
from layer_streaming.pipeline_batch_runtime import (
    GlooPPBatchRuntime, serve_gloo_pp_batch_rank,
)
from layer_streaming.service import StreamingBatchService


class Resident(dict):
    device = torch.device("cpu")


def _worker(rank_id, init_file, results, fail_remote=False, close_active=False,
            crash_remote=False):
    try:
        dist.init_process_group(
            "gloo", init_method="file://" + init_file, rank=rank_id,
            world_size=2, timeout=timedelta(seconds=10),
        )
        if crash_remote and rank_id == 1:
            os._exit(7)
        torch.manual_seed(61)
        config = LlamaConfig(
            hidden_size=16, intermediate_size=32, num_attention_heads=4,
            num_key_value_heads=2, num_hidden_layers=2, vocab_size=32,
            max_position_embeddings=64,
        )
        reference = LlamaForCausalLM(config).to(torch.bfloat16).eval()
        weights = reference.state_dict()
        plan = LlamaModelAdapter().build_execution_plan(
            config, ExecutionPolicy(vocab_chunk_bytes=4096),
        )
        rank = plan_pipeline_ranks(plan, ("cpu:0", "cpu:1"))[rank_id]
        resident = Resident({name: weights[name] for name in rank.weight_names
                             if name in weights})
        if fail_remote and rank_id == 1:
            resident.pop("model.layers.1.self_attn.q_proj.weight")
        control = CrossNodeEdge("pp_control", 0, 1, "node-a", "node-b")
        forward = CrossNodeEdge("pp", 0, 1, "node-a", "node-b")
        backward = CrossNodeEdge("pp_result", 1, 0, "node-b", "node-a")
        transport = GlooActivationTransport((control, forward, backward))
        with PagedKVRuntime(
            layer_count=1, num_query_heads=4, num_kv_heads=2,
            head_dim=4, page_count=3, page_size=16,
            dtype=torch.bfloat16, device="cpu", allow_reference=True,
        ) as manager:
            executor = Llama31DecodeExecutor(
                config, resident,
                kv_cache=SimpleNamespace(sequence_length=lambda: 0), top_k=3,
            )
            try:
                with torch.inference_mode():
                    if rank_id == 1:
                        failures = serve_gloo_pp_batch_rank(
                            transport, control, forward, backward,
                            rank, plan, executor, resident, manager,
                        )
                        if fail_remote:
                            if len(failures) != 1 or "q_proj.weight" not in failures[0][2]:
                                raise AssertionError(failures)
                        elif failures:
                            raise AssertionError(failures)
                    else:
                        runtime = GlooPPBatchRuntime(
                            transport, control, forward, backward,
                            rank, plan, executor, resident, manager,
                        )
                        scheduler = ContinuousBatchScheduler(
                            manager, executor, runtime, prefill_chunk_tokens=2,
                        )
                        service = StreamingBatchService(scheduler)
                        if crash_remote:
                            service.submit(7, [1, 2], sampling=SamplingConfig(
                                top_k=3, max_new_tokens=2,
                            ))
                            events = list(service.stream(7))
                            if (len(events) != 1 or b"event: error" not in events[0]
                                    or manager.page_pool.allocated_pages):
                                raise AssertionError("rank failure retained KV or hung SSE")
                            try:
                                scheduler.close()
                            except RuntimeError:
                                pass
                            results.put((rank_id, "ok"))
                            return
                        if close_active:
                            service.submit(7, [1, 2], sampling=SamplingConfig(
                                top_k=3, max_new_tokens=3,
                            ))
                            service.submit(9, [3, 4, 5], sampling=SamplingConfig(
                                top_k=3, max_new_tokens=3,
                            ))
                            service.pump()
                            scheduler.close()
                            runtime.close()
                            if (runtime.control_cache.states
                                    or manager.page_pool.allocated_pages
                                    or any(item.status != "cancelled"
                                           for item in scheduler.requests.values())):
                                raise AssertionError("PP shutdown retained active requests")
                            results.put((rank_id, "ok"))
                            return
                        if fail_remote:
                            service.submit(7, [1, 2], sampling=SamplingConfig(
                                top_k=3, max_new_tokens=2,
                            ))
                            events = list(service.stream(7))
                            if len(events) != 1 or b"event: error" not in events[0]:
                                raise AssertionError("remote model failure did not end SSE")
                            if (scheduler.requests[7].status != "cancelled"
                                    or runtime.control_cache.states):
                                raise AssertionError("remote failure retained coordinator KV")
                            runtime.close()
                            if manager.page_pool.allocated_pages:
                                raise AssertionError("remote failure retained KV pages")
                            results.put((rank_id, "ok"))
                            return
                        service.submit(7, [1, 2], sampling=SamplingConfig(
                            top_k=3, max_new_tokens=3,
                        ))
                        service.submit(9, [3, 4, 5], sampling=SamplingConfig(
                            top_k=3, max_new_tokens=2,
                        ))
                        service.pump()
                        service.pump()
                        disconnected = service.stream(9)
                        if b"event: token" not in next(disconnected):
                            raise AssertionError("cancelled stream emitted no token")
                        disconnected.close()
                        if scheduler.requests[9].status != "cancelled":
                            raise AssertionError("SSE disconnect did not cancel request")
                        service.submit(11, [8, 9], sampling=SamplingConfig(
                            top_k=3, max_new_tokens=2,
                        ))
                        service.pump()
                        events7 = list(service.stream(7))
                        events11 = list(service.stream(11))
                        for events, count in ((events7, 3), (events11, 2)):
                            if (sum(b"event: token" in item for item in events) != count
                                    or b"event: done" not in events[-1]):
                                raise AssertionError("PP SSE token or done count changed")
                        if any(item.status != "finished" for item in (
                            scheduler.requests[7], scheduler.requests[11],
                        )):
                            raise AssertionError("PP requests did not finish")
                        if runtime.control_cache.states:
                            raise AssertionError("coordinator retained PP KV references")
                        runtime.close()
            finally:
                executor.close()
            if manager.page_pool.allocated_pages:
                raise AssertionError("PP service retained KV pages")
        results.put((rank_id, "ok"))
    except Exception as error:
        results.put((rank_id, repr(error)))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


class GlooBatchServiceTest(unittest.TestCase):
    @unittest.skipUnless(dist.is_gloo_available(), "CPU Gloo unavailable")
    def test_continuous_batch_sse_disconnect_and_late_request(self):
        self._run(False)

    @unittest.skipUnless(dist.is_gloo_available(), "CPU Gloo unavailable")
    def test_remote_model_error_ends_sse_and_releases_kv(self):
        self._run(True)

    @unittest.skipUnless(dist.is_gloo_available(), "CPU Gloo unavailable")
    def test_shutdown_releases_active_rank_local_kv(self):
        self._run(False, True)

    @unittest.skipUnless(dist.is_gloo_available(), "CPU Gloo unavailable")
    def test_worker_exit_ends_stream_and_releases_coordinator_kv(self):
        context = get_context("spawn")
        with TemporaryDirectory() as directory:
            queue = context.Queue()
            ranks = [context.Process(
                target=_worker,
                args=(rank, str(Path(directory) / "init"), queue, False, False, True),
            ) for rank in (0, 1)]
            for process in ranks:
                process.start()
            for process in ranks:
                process.join(timeout=20)
                if process.is_alive():
                    process.terminate()
                    process.join(timeout=2)
            self.assertEqual([process.exitcode for process in ranks], [0, 7])
            self.assertEqual(queue.get(timeout=1), (0, "ok"))

    def _run(self, fail_remote, close_active=False):
        context = get_context("spawn")
        with TemporaryDirectory() as directory:
            queue = context.Queue()
            init_file = str(Path(directory) / "init")
            ranks = [context.Process(target=_worker,
                                     args=(rank, init_file, queue,
                                           fail_remote, close_active))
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
