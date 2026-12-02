"""Deterministic CPU pipeline microbatch work items."""

import math
from dataclasses import dataclass

import torch

from .parallel_topology import (
    PipelineStepCoordinator, pack_pipeline_handoff, receive_pipeline_handoff,
    run_rank_cpu_stage, send_pipeline_handoff,
    unpack_pipeline_handoff,
)
from .cross_node import ActivationMessage


@dataclass(frozen=True)
class PipelineMicrobatchTransfer:
    step: int
    microbatch: int
    request_ids: tuple
    forward_payload_bytes: int
    return_payload_bytes: int


def run_pipeline_microbatches(stages, activations, *, microbatch_size, step=0):
    """Run same-shape rank stages in ordered microbatches on one process."""
    stages = tuple(stages)
    if not stages:
        raise ValueError("pipeline requires at least one stage")
    if activations.ndim != 3 or any(size <= 0 for size in activations.shape[1:]):
        raise ValueError("activations must have shape [batch, tokens, hidden]")
    microbatch_size = int(microbatch_size)
    if microbatch_size < 1:
        raise ValueError("microbatch_size must be positive")
    if activations.shape[0] == 0:
        return activations.clone()
    count = math.ceil(activations.shape[0] / microbatch_size)
    coordinator = PipelineStepCoordinator(len(stages), count)
    results = []
    for index, start in enumerate(range(0, activations.shape[0], microbatch_size)):
        current = activations[start:start + microbatch_size]
        for rank, stage in enumerate(stages):
            try:
                output = stage(current, step=step, microbatch=index)
                if (not torch.is_tensor(output) or output.shape != current.shape
                        or output.dtype != current.dtype):
                    raise ValueError("pipeline stage changed activation shape or dtype")
                coordinator.submit(rank=rank, step=0, microbatch=index,
                                   shape=tuple(output.shape))
                current = output
            except BaseException as error:
                coordinator.abort(error)
                raise
        results.append(current)
    return torch.cat(results, dim=0)


def run_two_rank_gloo_batch(transport, forward_edge, return_edge, stage,
                            activations, *, microbatch_size, step=0,
                            request_ids=(), transfer_log=None):
    """Synchronous two-rank CPU PP reference with ordered microbatch return."""
    if (forward_edge.source_rank != return_edge.target_rank
            or forward_edge.target_rank != return_edge.source_rank):
        raise ValueError("PP return edge must reverse forward edge")
    rank = transport.dist.get_rank()
    if rank not in {forward_edge.source_rank, forward_edge.target_rank}:
        raise ValueError("rank does not own this PP pair")
    if not isinstance(microbatch_size, int) or microbatch_size < 1:
        raise ValueError("microbatch_size must be a positive integer")
    if rank == forward_edge.source_rank:
        if (activations is None or activations.ndim != 3
                or any(size < 1 for size in activations.shape[1:])
                or len(request_ids) != activations.shape[0]):
            raise ValueError("PP input activation or request IDs are invalid")
        results = []
        for index, start in enumerate(range(0, activations.shape[0], microbatch_size)):
            current = activations[start:start + microbatch_size]
            ids = tuple(request_ids[start:start + microbatch_size])
            try:
                output = stage(current, step=step, microbatch=index)
                if (not torch.is_tensor(output) or output.shape != current.shape
                        or output.dtype != current.dtype):
                    raise ValueError("PP local stage changed activation shape or dtype")
            except Exception:
                transport.send(forward_edge, ActivationMessage(
                    step, index, transport.next_send[forward_edge], (),
                    current[:0],
                ))
                transport.receive(return_edge, step=step, microbatch=index)
                raise
            transport.send(forward_edge, ActivationMessage(
                step, index, transport.next_send[forward_edge], ids, output,
            ))
            returned = transport.receive(return_edge, step=step, microbatch=index)
            if not returned.request_ids:
                raise RuntimeError("PP remote stage failed")
            if (returned.request_ids != ids or returned.payload.shape != output.shape
                    or returned.payload.dtype != output.dtype):
                raise ValueError("PP return shape, dtype, or request order changed")
            if transfer_log is not None:
                transfer_log.append(PipelineMicrobatchTransfer(
                    step, index, ids,
                    output.numel() * output.element_size(),
                    returned.payload.numel() * returned.payload.element_size(),
                ))
            results.append(returned.payload)
        sentinel = len(results)
        empty = activations[:0]
        transport.send(forward_edge, ActivationMessage(
            step, sentinel, transport.next_send[forward_edge], (), empty,
        ))
        returned = transport.receive(return_edge, step=step, microbatch=sentinel)
        if (returned.request_ids or returned.payload.shape != empty.shape
                or returned.payload.dtype != empty.dtype):
            raise ValueError("PP end marker changed")
        return torch.cat(results, dim=0) if results else empty.clone()
    index = 0
    while True:
        incoming = transport.receive(forward_edge, step=step, microbatch=index)
        if not incoming.request_ids:
            transport.send(return_edge, ActivationMessage(
                step, index, transport.next_send[return_edge], (), incoming.payload,
            ))
            return None
        try:
            output = stage(incoming.payload, step=step, microbatch=index)
        except Exception:
            transport.send(return_edge, ActivationMessage(
                step, index, transport.next_send[return_edge], (),
                incoming.payload[:0],
            ))
            raise
        if output.shape != incoming.payload.shape or output.dtype != incoming.payload.dtype:
            raise ValueError("PP remote stage changed activation shape or dtype")
        transport.send(return_edge, ActivationMessage(
            step, index, transport.next_send[return_edge], incoming.request_ids,
            output,
        ))
        index += 1


def run_two_rank_gloo_ragged_work_item(
    transport, forward_edge, return_edge, rank, plan, executor, weights,
    *, step, input_ids=None, position_ids=None, output_positions=None,
    request_ids=(), runtime=None,
):
    """Run one packed CPU model work item on two Gloo ranks with local KV."""
    from .cross_node import ActivationMessage

    if (forward_edge.source_rank != rank.rank
            and forward_edge.target_rank != rank.rank):
        raise ValueError("PP rank does not own the forward edge")
    if (forward_edge.source_rank, forward_edge.target_rank) != (0, 1):
        raise ValueError("CPU model PP work item requires ranks 0 and 1")
    if (forward_edge.source_rank != return_edge.target_rank
            or forward_edge.target_rank != return_edge.source_rank):
        raise ValueError("PP return edge must reverse forward edge")
    if rank.rank == forward_edge.source_rank:
        request_ids = tuple(request_ids)
        if (input_ids is None or position_ids is None or output_positions is None
                or not request_ids or len(output_positions) != len(request_ids)):
            raise ValueError("PP packed input or request IDs are invalid")
        if tuple(state.request_id for state in executor.kv_cache.states) != request_ids:
            raise ValueError("PP KV request order changed")
        endpoints = tuple(int(item) for item in output_positions)
        lengths = tuple(end - start for start, end in zip((-1,) + endpoints[:-1], endpoints))
        try:
            executor.kv_cache.set_work_item(lengths)
            state = run_rank_cpu_stage(
                rank, plan, executor, weights, input_ids=input_ids,
                position_ids=position_ids, output_positions=output_positions,
                runtime=runtime,
            )
            handoff = pack_pipeline_handoff(state, request_ids)
        except Exception:
            transport.send(forward_edge, ActivationMessage(
                step, 0, transport.next_send[forward_edge], (),
                torch.empty(0, 1, dtype=torch.long, device=transport.device),
            ))
            raise
        send_pipeline_handoff(
            transport, forward_edge, handoff,
            step=step, microbatch=0,
        )
        values = transport.receive(return_edge, step=step, microbatch=0)
        if not values.request_ids:
            raise RuntimeError("PP remote model stage failed")
        indices = transport.receive(return_edge, step=step, microbatch=0)
        if (values.request_ids != request_ids or indices.request_ids != request_ids
                or values.payload.ndim != 2 or indices.payload.shape != values.payload.shape
                or values.payload.shape[0] != len(request_ids)
                or indices.payload.dtype != torch.long):
            raise ValueError("PP result frames disagree with request order")
        return {item: (values.payload[index], indices.payload[index])
                for index, item in enumerate(request_ids)}
    if input_ids is not None or position_ids is not None or output_positions is not None:
        raise ValueError("remote PP rank receives activations from transport")
    handoff = receive_pipeline_handoff(transport, forward_edge, step=step, microbatch=0)
    if handoff.output_positions is None:
        raise ValueError("remote PP rank requires packed output positions")
    endpoints = tuple(int(item) for item in handoff.output_positions)
    lengths = tuple(end - start for start, end in zip((-1,) + endpoints[:-1], endpoints))
    base = executor.kv_cache.cache
    all_states = base.states
    by_id = {state.request_id: state for state in all_states}
    if not set(handoff.request_ids) <= set(by_id):
        raise ValueError("remote PP KV request is missing")
    base.states = tuple(by_id[item] for item in handoff.request_ids)
    try:
        executor.kv_cache.set_work_item(lengths)
        state = run_rank_cpu_stage(
            rank, plan, executor, weights,
            state=unpack_pipeline_handoff(handoff, handoff.request_ids),
            runtime=runtime,
        )
        values = state.topk_values.squeeze(0).contiguous()
        indices = state.topk_indices.squeeze(0).contiguous()
        if values.ndim != 2 or values.shape[0] != len(handoff.request_ids):
            raise ValueError("remote PP result shape changed")
    except Exception:
        transport.send(return_edge, ActivationMessage(
            step, 0, transport.next_send[return_edge], (),
            torch.empty(0, 1, dtype=torch.long, device=transport.device),
        ))
        raise
    finally:
        base.states = all_states
    sequence = transport.next_send[return_edge]
    transport.send(return_edge, ActivationMessage(
        step, 0, sequence, handoff.request_ids, values,
    ))
    transport.send(return_edge, ActivationMessage(
        step, 0, sequence + 1, handoff.request_ids, indices,
    ))
    return None


def sync_two_rank_gloo_cancellations(transport, forward_edge, return_edge,
                                     rank, cache, *, step, request_ids=(),
                                     release_local=True):
    """Release selected rank-local KV requests after both PP ranks agree."""
    from .cross_node import ActivationMessage

    if (forward_edge.source_rank, forward_edge.target_rank) != (0, 1):
        raise ValueError("CPU PP cancellation requires ranks 0 and 1")
    if (return_edge.source_rank, return_edge.target_rank) != (1, 0):
        raise ValueError("PP cancellation requires a reverse edge")
    base = cache.cache
    if rank.rank == 0:
        ids = tuple(request_ids)
        if len(ids) != len(set(ids)) or not set(ids) <= {
            state.request_id for state in base.states
        }:
            raise ValueError("PP cancellation has unknown or repeated request ID")
        transport.send(forward_edge, ActivationMessage(
            step, 1, transport.next_send[forward_edge], ids,
            torch.tensor(ids, dtype=torch.long, device=transport.device).reshape(-1, 1),
        ))
        ack = transport.receive(return_edge, step=step, microbatch=1)
        if (ack.request_ids != ids or ack.payload.shape != (len(ids), 1)
                or ack.payload.dtype != torch.long
                or tuple(ack.payload[:, 0].tolist()) != ids):
            raise ValueError("PP cancellation acknowledgement disagrees")
    elif rank.rank == 1:
        message = transport.receive(forward_edge, step=step, microbatch=1)
        ids = message.request_ids
        if (message.payload.dtype != torch.long
                or message.payload.shape != (len(ids), 1)
                or tuple(message.payload[:, 0].tolist()) != ids
                or not set(ids) <= {state.request_id for state in base.states}):
            raise ValueError("PP cancellation request disagrees")
    else:
        raise ValueError("rank does not own PP cancellation")
    if ids:
        if rank.rank == 1 or release_local:
            base.runtime.quiesce()
            for state in base.states:
                if state.request_id in ids:
                    base.runtime.release(state)
        base.states = tuple(state for state in base.states
                            if state.request_id not in ids)
    if rank.rank == 1:
        transport.send(return_edge, ActivationMessage(
            step, 1, transport.next_send[return_edge], ids,
            torch.tensor(ids, dtype=torch.long, device=transport.device).reshape(-1, 1),
        ))
    return ids


def sync_two_rank_gloo_admissions(transport, forward_edge, return_edge,
                                  rank, cache, *, step, admissions=(),
                                  rollback_local=True):
    """Mirror newly admitted request IDs and KV capacities on the remote rank."""
    from .cross_node import ActivationMessage

    if ((forward_edge.source_rank, forward_edge.target_rank) != (0, 1)
            or (return_edge.source_rank, return_edge.target_rank) != (1, 0)):
        raise ValueError("CPU PP admission requires ranks 0 and 1")
    base = cache.cache
    if rank.rank == 0:
        admissions = tuple((int(item), int(capacity)) for item, capacity in admissions)
        ids = tuple(item for item, _ in admissions)
        if (len(ids) != len(set(ids)) or any(capacity < 1 for _, capacity in admissions)
                or not set(ids) <= {state.request_id for state in base.states}):
            raise ValueError("PP admission has invalid request IDs or capacities")
        payload = torch.tensor(admissions, dtype=torch.long, device=transport.device).reshape(-1, 2)
        transport.send(forward_edge, ActivationMessage(
            step, 2, transport.next_send[forward_edge], ids, payload,
        ))
        ack = transport.receive(return_edge, step=step, microbatch=2)
        if (ack.request_ids != ids or ack.payload.shape != (len(ids), 1)
                or ack.payload.dtype != torch.long
                or tuple(ack.payload[:, 0].tolist()) != ids):
            if rollback_local:
                for state in base.states:
                    if state.request_id in ids:
                        base.runtime.release(state)
            base.states = tuple(state for state in base.states
                                if state.request_id not in ids)
            raise ValueError("PP admission acknowledgement disagrees")
    elif rank.rank == 1:
        message = transport.receive(forward_edge, step=step, microbatch=2)
        ids = message.request_ids
        if (message.payload.dtype != torch.long
                or message.payload.shape != (len(ids), 2)
                or tuple(message.payload[:, 0].tolist()) != ids
                or len(ids) != len(set(ids))
                or set(ids) & {state.request_id for state in base.states}
                or (message.payload[:, 1] < 1).any()):
            raise ValueError("PP admission frame is invalid")
        created = []
        try:
            for request_id, capacity in message.payload.tolist():
                created.append(base.runtime.create_request(capacity, request_id=request_id))
        except Exception:
            for state in created:
                base.runtime.release(state)
            transport.send(return_edge, ActivationMessage(
                step, 2, transport.next_send[return_edge], ids,
                torch.full((len(ids), 1), -1, dtype=torch.long, device=transport.device),
            ))
            raise
        base.states += tuple(created)
        transport.send(return_edge, ActivationMessage(
            step, 2, transport.next_send[return_edge], ids,
            torch.tensor(ids, dtype=torch.long, device=transport.device).reshape(-1, 1),
        ))
    else:
        raise ValueError("rank does not own PP admission")
    return ids
