"""Deterministic CPU pipeline microbatch work items."""

import math

import torch

from .parallel_topology import PipelineStepCoordinator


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
