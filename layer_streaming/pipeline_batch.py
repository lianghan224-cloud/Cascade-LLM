"""Deterministic CPU pipeline microbatch work items."""

import math
from dataclasses import dataclass

import torch

from .parallel_topology import PipelineStepCoordinator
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
