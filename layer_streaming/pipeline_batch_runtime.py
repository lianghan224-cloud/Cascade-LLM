"""CPU Gloo PP runtime for the existing continuous batch scheduler."""

from types import SimpleNamespace

import torch

from .cross_node import ActivationMessage
from .kv.ragged_api import RaggedBatchKVCache
from .parallel_topology import LocalLayerKVCache
from .pipeline_batch import (
    run_two_rank_gloo_ragged_work_item, sync_two_rank_gloo_admissions,
    sync_two_rank_gloo_cancellations,
)


class GlooPPBatchRuntime:
    """Coordinator hooks; the remote rank runs ``serve_gloo_pp_batch_rank``."""

    def __init__(self, transport, control_edge, forward_edge, return_edge,
                 rank, plan, executor, weights, kv_runtime):
        if rank.rank != 0 or kv_runtime.device != transport.device:
            raise ValueError("PP batch runtime requires rank 0 and matching KV device")
        self.transport = transport
        self.control_edge = control_edge
        self.forward_edge = forward_edge
        self.return_edge = return_edge
        self.rank = rank
        self.plan = plan
        self.executor = executor
        self.weights = weights
        self.kv_runtime = kv_runtime
        self.device = transport.device
        self.control_cache = LocalLayerKVCache(
            SimpleNamespace(runtime=kv_runtime, states=()), rank,
        )
        self.next_step = 0
        self.closed = False

    def _command(self, opcode):
        step = self.next_step
        self.next_step += 1
        self.transport.send(self.control_edge, ActivationMessage(
            0, 0, self.transport.next_send[self.control_edge], (0,),
            torch.tensor([[opcode, step]], dtype=torch.long, device=self.device),
        ))
        return step

    def admit_request(self, request_id, capacity):
        state = self.kv_runtime.request(request_id)
        self.control_cache.cache.states += (state,)
        step = self._command(1)
        sync_two_rank_gloo_admissions(
            self.transport, self.forward_edge, self.return_edge,
            self.rank, self.control_cache, step=step,
            admissions=((request_id, capacity),), rollback_local=False,
        )

    def release_request(self, request_id):
        step = self._command(2)
        sync_two_rank_gloo_cancellations(
            self.transport, self.forward_edge, self.return_edge,
            self.rank, self.control_cache, step=step,
            request_ids=(request_id,), release_local=False,
        )

    def run_batch_work_item(self, executor, request_ids, tokens, positions):
        lengths = tuple(len(item) for item in tokens)
        if len(request_ids) > self.transport.max_request_ids:
            raise ValueError("PP work item exceeds activation request ID budget")
        hidden_bytes = sum(lengths) * self.plan.geometry.hidden_size * 4
        if hidden_bytes > self.transport.max_payload_bytes:
            raise ValueError("PP work item exceeds activation byte budget; reduce prefill chunk")
        flat_tokens = tuple(token for item in tokens for token in item)
        flat_positions = tuple(position for item in positions for position in item)
        endpoints = tuple(sum(lengths[:index + 1]) - 1 for index in range(len(lengths)))
        step = self._command(3)
        cache = executor.kv_cache
        executor.kv_cache = LocalLayerKVCache(cache, self.rank)
        try:
            return run_two_rank_gloo_ragged_work_item(
                self.transport, self.forward_edge, self.return_edge,
                self.rank, self.plan, executor, self.weights, step=step,
                input_ids=torch.tensor([flat_tokens], dtype=torch.long, device=self.device),
                position_ids=torch.tensor([flat_positions], dtype=torch.long, device=self.device),
                output_positions=torch.tensor(endpoints, dtype=torch.long, device=self.device),
                request_ids=request_ids,
            )
        finally:
            executor.kv_cache = cache

    def close(self):
        if not self.closed:
            self.closed = True
            self._command(4)


def serve_gloo_pp_batch_rank(transport, control_edge, forward_edge, return_edge,
                             rank, plan, executor, weights, kv_runtime):
    """Process coordinator commands on CPU rank 1 until stop."""
    if rank.rank != 1 or kv_runtime.device != transport.device:
        raise ValueError("PP batch worker requires rank 1 and matching KV device")
    control = LocalLayerKVCache(
        SimpleNamespace(runtime=kv_runtime, states=()), rank,
    )
    failures = []
    while True:
        command = transport.receive(control_edge, step=0, microbatch=0)
        if (command.request_ids != (0,) or command.payload.shape != (1, 2)
                or command.payload.dtype != torch.long):
            raise ValueError("PP batch command frame is invalid")
        opcode, step = (int(value) for value in command.payload[0])
        if opcode == 4:
            if control.cache.states:
                kv_runtime.quiesce()
                for state in control.cache.states:
                    kv_runtime.release(state)
                control.cache.states = ()
            return failures
        try:
            if opcode == 1:
                sync_two_rank_gloo_admissions(
                    transport, forward_edge, return_edge, rank, control, step=step,
                )
            elif opcode == 2:
                sync_two_rank_gloo_cancellations(
                    transport, forward_edge, return_edge, rank, control, step=step,
                )
            elif opcode == 3:
                if not control.cache.states:
                    raise ValueError("PP model work requires admitted requests")
                cache = LocalLayerKVCache(
                    RaggedBatchKVCache(kv_runtime, control.cache.states), rank,
                )
                executor.kv_cache = cache
                run_two_rank_gloo_ragged_work_item(
                    transport, forward_edge, return_edge, rank, plan,
                    executor, weights, step=step,
                )
            else:
                raise ValueError("unknown PP batch command")
        except Exception as error:
            failures.append((opcode, step, str(error)))
