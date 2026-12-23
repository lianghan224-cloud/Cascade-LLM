"""Sequential N-rank PP work items for the continuous batch scheduler."""

from types import SimpleNamespace

import torch

from .cross_node import ActivationMessage, CrossNodeEdge
from .kv.ragged_api import RaggedBatchKVCache
from .parallel_topology import (
    LocalLayerKVCache, pack_pipeline_handoff, receive_pipeline_handoff,
    run_rank_cpu_stage, send_pipeline_handoff, unpack_pipeline_handoff,
)
from .pipeline_batch_runtime import wait_for_command


def pipeline_edges(world_size):
    if world_size < 2:
        raise ValueError("pipeline transport requires at least two ranks")
    controls = tuple(CrossNodeEdge("pp_control", 0, rank, "local", "local")
                     for rank in range(1, world_size))
    acks = tuple(CrossNodeEdge("pp_ack", rank, 0, "local", "local")
                 for rank in range(1, world_size))
    forwards = tuple(CrossNodeEdge("pp", rank, rank + 1, "local", "local")
                     for rank in range(world_size - 1))
    result = CrossNodeEdge("pp_result", world_size - 1, 0, "local", "local")
    return controls, acks, forwards, result


def _frame(transport, edge, step, ids, payload, *, packed=False):
    return ActivationMessage(step, 0, transport.next_send[edge], tuple(ids),
                             payload, packed)


def _failure(transport, edge, step):
    transport.send(edge, _frame(transport, edge, step, (),
                                torch.empty(0, 1, dtype=torch.long,
                                            device=transport.device)))


class PipelineBatchRuntime:
    """Rank-zero scheduler hooks; each work item visits every rank once."""

    def __init__(self, transport, controls, acks, forwards, result, rank, plan,
                 executor, weights, kv_runtime, *, streaming_runtime=None,
                 control_store=None):
        if rank.rank != 0 or kv_runtime.device != transport.device:
            raise ValueError("PP coordinator requires rank zero and matching KV device")
        self.transport = transport
        self.controls = controls
        self.acks = acks
        self.forwards = forwards
        self.result = result
        self.rank = rank
        self.plan = plan
        self.executor = executor
        self.weights = weights
        self.kv_runtime = kv_runtime
        self.streaming_runtime = streaming_runtime
        self.control_store = control_store
        self.device = transport.device
        self.max_work_item_tokens = transport.max_payload_bytes // max(
            plan.geometry.hidden_size * 4, 8,
        )
        self.max_work_item_requests = min(transport.max_request_ids,
                                          transport.max_payload_bytes // 8)
        if min(self.max_work_item_tokens, self.max_work_item_requests) < 1:
            raise ValueError("PP activation budget cannot fit one token and request ID")
        self.step_number = 0
        self.closed = False
        self.closing = False
        self.quarantined = False
        self.close_error = None

    def _command(self, opcode, request_id=0, capacity=0):
        if self.closed or self.close_error is not None or (self.closing and opcode!=4):
            raise RuntimeError("PP runtime no longer accepts commands")
        if self.quarantined and opcode not in (2,4):
            raise RuntimeError("PP model step failed: restart the isolated group")
        if self.transport.broken:
            raise RuntimeError("PP transport is broken; command cannot be sent")
        step = self.step_number
        self.step_number += 1
        for edge in self.controls:
            if self.control_store is not None:
                self.control_store.set("cascade:command:{}:{}".format(edge.target_rank, step),
                                       "ready")
            payload = torch.tensor([[opcode, step, request_id, capacity]],
                                   dtype=torch.long, device=self.device)
            self.transport.send(edge, _frame(self.transport, edge, 0, (0,), payload))
        return step

    def _acks(self, step):
        failures = []
        for edge in self.acks:
            message = self.transport.receive(edge, step=step, microbatch=0)
            if (message.request_ids != (0,) or message.payload.shape != (1, 1)
                    or message.payload.dtype != torch.long
                    or int(message.payload[0, 0]) != 1):
                failures.append(edge.source_rank)
        if failures:
            raise RuntimeError("PP rank command failed: {}".format(failures))

    def admit_request(self, request_id, capacity):
        step = self._command(1, request_id, capacity)
        try:
            self._acks(step)
        except Exception:
            # A failed admission may have succeeded on earlier ranks.
            self.release_request(request_id)
            raise

    def release_request(self, request_id):
        step = self._command(2, request_id)
        self._acks(step)

    def run_batch_work_item(self, executor, request_ids, tokens, positions):
        request_ids = tuple(request_ids)
        lengths = tuple(len(item) for item in tokens)
        if (not request_ids or len(set(request_ids)) != len(request_ids)
                or len(request_ids) > self.transport.max_request_ids
                or len(tokens) != len(request_ids)
                or len(positions) != len(request_ids)
                or any(len(token) != len(position) or not token
                       for token, position in zip(tokens, positions))):
            raise ValueError("PP work item tokens or request IDs are invalid")
        if sum(lengths) * self.plan.geometry.hidden_size * 4 > self.transport.max_payload_bytes:
            raise ValueError("PP work item exceeds activation byte budget")
        owners = executor.kv_cache.states
        if (tuple(st.request_id for st in owners) != request_ids
                or any(tuple(pos) != tuple(range(st.sequence_length, st.sequence_length + size))
                       for st, pos, size in zip(owners, positions, lengths))):
            raise ValueError("PP request order or absolute positions differ from local KV")
        flat_tokens = [token for item in tokens for token in item]
        flat_positions = [position for item in positions for position in item]
        endpoints = [sum(lengths[:index + 1]) - 1 for index in range(len(lengths))]
        step = self._command(3)
        original = executor.kv_cache
        executor.kv_cache = LocalLayerKVCache(original, self.rank)
        error = None
        try:
            executor.kv_cache.set_work_item(lengths)
            state = run_rank_cpu_stage(
                self.rank, self.plan, executor, self.weights,
                input_ids=torch.tensor([flat_tokens], dtype=torch.long, device=self.device),
                position_ids=torch.tensor([flat_positions], dtype=torch.long, device=self.device),
                output_positions=torch.tensor(endpoints, dtype=torch.long, device=self.device),
                runtime=self.streaming_runtime,
            )
            send_pipeline_handoff(self.transport, self.forwards[0],
                                  pack_pipeline_handoff(state, request_ids),
                                  step=step, microbatch=0)
        except Exception as caught:
            error = caught
            if not self.transport.broken:
                _failure(self.transport, self.forwards[0], step)
        finally:
            executor.kv_cache = original
        if self.transport.broken:
            raise error or RuntimeError("PP transport failed")
        values = self.transport.receive(self.result, step=step, microbatch=0)
        if not values.request_ids:
            self.quarantined=True
            raise error or RuntimeError("PP remote model stage failed")
        indices = self.transport.receive(self.result, step=step, microbatch=0)
        if (values.request_ids != request_ids or indices.request_ids != request_ids
                or values.payload.shape != indices.payload.shape
                or values.payload.shape[0] != len(request_ids)
                or indices.payload.dtype != torch.long):
            self.quarantined=True
            raise ValueError("PP result frames disagree with request order")
        return {item: (values.payload[index], indices.payload[index])
                for index, item in enumerate(request_ids)}

    def close(self):
        if self.closed:
            return
        if self.close_error is not None:
            raise RuntimeError("PP group cleanup unproved; restart required") from self.close_error
        self.closing=True
        try:
            if self.transport.broken:
                raise RuntimeError("PP group is broken: cannot confirm peer cleanup")
            self._acks(self._command(4))
        except BaseException as error:
            self.close_error=error
            raise
        self.closed=True


def serve_pipeline_batch_rank(transport, controls, acks, forwards, result,
                              rank, plan, executor, weights, kv_runtime, *,
                              streaming_runtime=None, control_store=None,
                              idle_lease_seconds=30):
    """Worker loop for a middle or last PP rank."""
    if rank.rank < 1 or kv_runtime.device != transport.device:
        raise ValueError("PP worker rank or KV device is invalid")
    control = controls[rank.rank - 1]
    ack = acks[rank.rank - 1]
    incoming = forwards[rank.rank - 1]
    outgoing = forwards[rank.rank] if rank.rank < len(forwards) else result
    states = {}
    step_number = 0
    failures = []
    stop_step=None
    try:
        while True:
            if control_store is not None:
                wait_for_command(control_store, step_number,
                                 lease_seconds=idle_lease_seconds,
                                 key_prefix="cascade:command:{}:".format(rank.rank))
            command = transport.receive(control, step=0, microbatch=0)
            if (command.request_ids != (0,) or command.payload.shape != (1, 4)
                    or command.payload.dtype != torch.long):
                raise ValueError("PP command frame is invalid")
            opcode, step, request_id, capacity = (int(item) for item in command.payload[0])
            if step != step_number:
                raise ValueError("PP command sequence changed")
            step_number += 1
            if opcode == 4:
                stop_step=step
                return failures
            if opcode in (1, 2):
                accepted = 1
                try:
                    if opcode == 1:
                        if request_id in states:
                            raise ValueError("duplicate PP admission")
                        states[request_id] = kv_runtime.create_request(capacity, request_id)
                    else:
                        state = states.get(request_id)
                        if state is not None:
                            kv_runtime.quiesce()
                            kv_runtime.release(state)
                            del states[request_id]
                except Exception as error:
                    accepted = 0
                    failures.append((opcode, step, str(error)))
                transport.send(ack, _frame(transport, ack, step, (0,),
                                           torch.tensor([[accepted]], dtype=torch.long,
                                                        device=transport.device)))
                continue
            if opcode != 3:
                raise ValueError("unknown PP command")
            try:
                handoff = receive_pipeline_handoff(transport, incoming,
                                                   step=step, microbatch=0)
                ids = handoff.request_ids
                if not set(ids) <= set(states):
                    raise ValueError("PP KV request is missing")
                endpoints = tuple(int(item) for item in handoff.output_positions)
                lengths = tuple(end - start for start, end in
                                zip((-1,) + endpoints[:-1], endpoints))
                visible = handoff.position_ids.reshape(-1).split(lengths)
                if any(not torch.equal(pos, torch.arange(states[owner].sequence_length,
                        states[owner].sequence_length + count, device=pos.device))
                       for owner, pos, count in zip(ids, visible, lengths)):
                    raise ValueError("PP packed positions differ from rank-local KV")
                cache = RaggedBatchKVCache.legacy(kv_runtime, [states[item] for item in ids])
                executor.kv_cache = LocalLayerKVCache(cache, rank)
                executor.kv_cache.set_work_item(lengths)
                state = run_rank_cpu_stage(
                    rank, plan, executor, weights,
                    state=unpack_pipeline_handoff(handoff, ids),
                    runtime=streaming_runtime,
                )
                if rank.rank < len(forwards):
                    send_pipeline_handoff(transport, outgoing,
                                          pack_pipeline_handoff(state, ids),
                                          step=step, microbatch=0)
                else:
                    values = state.topk_values.squeeze(0).contiguous()
                    indices = state.topk_indices.squeeze(0).contiguous()
                    transport.send(result, _frame(transport, result, step, ids, values))
                    transport.send(result, _frame(transport, result, step, ids, indices))
            except Exception as error:
                failures.append((opcode, step, str(error)))
                print("PP rank {} step {} failed: {!r}".format(rank.rank, step, error),
                      flush=True)
                if transport.broken:
                    raise
                _failure(transport, outgoing, step)
    finally:
        drained=False
        try:
            if states:
                kv_runtime.quiesce()
                for rid in tuple(states):
                    kv_runtime.release(states[rid])
                    del states[rid]
            drained=True
        finally:
            if stop_step is not None and not transport.broken:
                transport.send(ack, _frame(transport,ack,stop_step,(0,),
                    torch.tensor([[int(drained)]],dtype=torch.long,device=transport.device)))
