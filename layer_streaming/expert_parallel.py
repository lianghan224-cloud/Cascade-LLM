"""CPU/mock expert-parallel assignment ordering over existing MoE plans."""

from dataclasses import dataclass

import torch

from .moe.dispatch import ExpertDispatcher


def expert_owners(num_experts, rank_count):
    num_experts = int(num_experts)
    rank_count = int(rank_count)
    if num_experts < 1 or rank_count < 1 or rank_count > num_experts:
        raise ValueError("EP ranks must be between 1 and num_experts")
    return tuple(min(expert * rank_count // num_experts, rank_count - 1)
                 for expert in range(num_experts))


@dataclass(frozen=True)
class ExpertParallelWork:
    plan: object
    owners: tuple
    permutation: torch.Tensor
    inverse: torch.Tensor
    split_sizes: tuple
    hidden_by_rank: tuple
    experts_by_rank: tuple

    def combine(self, outputs_by_rank):
        outputs_by_rank = tuple(outputs_by_rank)
        if len(outputs_by_rank) != len(self.split_sizes):
            raise ValueError("EP output rank count mismatch")
        for rank, (output, count) in enumerate(zip(outputs_by_rank, self.split_sizes)):
            if (output.ndim != 2 or output.shape != self.hidden_by_rank[rank].shape
                    or output.dtype != self.hidden_by_rank[rank].dtype):
                raise ValueError("EP rank {} output shape mismatch".format(rank))
        ordered = torch.cat(outputs_by_rank, dim=0)
        assignment_order = ordered.index_select(0, self.inverse)
        return ExpertDispatcher.combine(assignment_order, self.plan)


def dispatch_expert_parallel(routing, hidden_states, owners):
    owners = tuple(int(owner) for owner in owners)
    if not owners or min(owners) < 0 or set(owners) != set(range(max(owners) + 1)):
        raise ValueError("EP owner ranks must be contiguous and nonempty")
    plan = ExpertDispatcher(len(owners))(routing)
    if hidden_states.ndim != 2 or hidden_states.shape[0] != plan.token_count or hidden_states.shape[1] < 1:
        raise ValueError("EP hidden_states must be [tokens, hidden]")
    if plan.assignment_count:
        if int(plan.assignment_expert_ids.min()) < 0 or int(plan.assignment_expert_ids.max()) >= len(owners):
            raise ValueError("EP assignment refers to unknown expert")
        rank_ids = torch.as_tensor(owners, device=hidden_states.device)[
            plan.assignment_expert_ids]
        permutation = torch.argsort(rank_ids, stable=True)
        inverse = torch.empty_like(permutation)
        inverse.scatter_(0, permutation, torch.arange(
            permutation.numel(), device=permutation.device,
        ))
        sorted_ranks = rank_ids[permutation]
    else:
        permutation = torch.empty(0, dtype=torch.long, device=hidden_states.device)
        inverse = permutation
        sorted_ranks = permutation
    count = max(owners) + 1
    split_sizes = tuple(torch.bincount(sorted_ranks, minlength=count).tolist())
    hidden = ExpertDispatcher.dispatch_hidden(hidden_states, plan)
    sorted_hidden = hidden.index_select(0, permutation)
    experts = plan.assignment_expert_ids.index_select(0, permutation)
    return ExpertParallelWork(
        plan=plan, owners=owners, permutation=permutation, inverse=inverse,
        split_sizes=split_sizes, hidden_by_rank=tuple(sorted_hidden.split(split_sizes)),
        experts_by_rank=tuple(experts.split(split_sizes)),
    )


def execute_expert_parallel(work, run_rank, cleanup_rank=None):
    """Return combined output only after every rank succeeds; unwind on failure."""
    outputs = []
    begun = []
    try:
        for rank, (hidden, experts) in enumerate(zip(
                work.hidden_by_rank, work.experts_by_rank)):
            begun.append(rank)
            outputs.append(run_rank(rank, hidden, experts))
        return work.combine(outputs)
    except BaseException as error:
        if cleanup_rank is not None:
            failures = []
            for rank in reversed(begun):
                try:
                    cleanup_rank(rank)
                except BaseException as cleanup_error:
                    failures.append(cleanup_error)
            if failures:
                error.ep_cleanup_errors = tuple(failures)
        raise


def _gloo_shape_ok(count, width):
    return count >= 0 and width >= 1 and count * width <= 1_000_000


def execute_expert_parallel_gloo(work, run_local, *, coordinator=0):
    """CPU Gloo reference for variable-size expert dispatch and combine.

    Every rank calls this function. Only the coordinator supplies ``work``;
    failure recovery remains the caller's process-group responsibility.
    """
    import torch.distributed as dist

    if not dist.is_initialized() or dist.get_backend() != "gloo":
        raise RuntimeError("EP reference requires an initialized Gloo group")
    rank = dist.get_rank()
    size = dist.get_world_size()
    dtypes = (torch.float32, torch.float16, torch.bfloat16)
    if coordinator not in range(size):
        raise ValueError("EP coordinator is not a process-group rank")
    # All participants finish preflight before any peer waits for data.
    # An empty expert shard has zero rows, but still requires a positive width.
    reason = None
    if rank == coordinator:
        if (not isinstance(work, ExpertParallelWork) or len(work.split_sizes) != size
                or len(work.hidden_by_rank) != size or len(work.experts_by_rank) != size):
            reason = "EP work must cover every Gloo rank"
        else:
            for expected, hidden, experts in zip(work.split_sizes, work.hidden_by_rank, work.experts_by_rank):
                if (not isinstance(hidden, torch.Tensor) or not isinstance(experts, torch.Tensor)
                        or hidden.device.type != "cpu" or hidden.dtype not in dtypes or hidden.ndim != 2
                        or not _gloo_shape_ok(*hidden.shape) or hidden.shape[0] != expected
                        or experts.device.type != "cpu" or experts.dtype != torch.long
                        or experts.shape != (expected,)):
                    reason = "EP Gloo input dtype, geometry or size is unsupported"
                    break
    elif work is not None:
        reason = "only the EP coordinator may hold dispatch work"
    invalid = torch.tensor([int(reason is not None)], dtype=torch.int64)
    dist.all_reduce(invalid, op=dist.ReduceOp.MAX)
    if int(invalid[0]):
        raise ValueError(reason or "a peer rejected the EP Gloo input")
    if rank == coordinator:
        outputs = [None] * size
        for peer in range(size):
            if peer == coordinator:
                continue
            hidden = work.hidden_by_rank[peer].contiguous()
            experts = work.experts_by_rank[peer].contiguous()
            count, width = hidden.shape
            header = torch.tensor((count, width, dtypes.index(hidden.dtype)),
                                  dtype=torch.int64)
            dist.send(header, dst=peer)
            if count:
                dist.send(hidden, dst=peer)
                dist.send(experts, dst=peer)
        local_error = None
        try:
            outputs[rank] = run_local(rank, work.hidden_by_rank[rank],
                                      work.experts_by_rank[rank])
        except BaseException as error:
            local_error = error
        remote_failures = []
        for peer in range(size):
            if peer == coordinator:
                continue
            status = torch.empty(1, dtype=torch.int64)
            dist.recv(status, src=peer)
            if int(status[0]):
                remote_failures.append(peer)
                continue
            output = torch.empty_like(work.hidden_by_rank[peer])
            if output.numel():
                dist.recv(output, src=peer)
            outputs[peer] = output
        if local_error is not None:
            raise local_error
        if remote_failures:
            raise RuntimeError("EP remote ranks failed: {}".format(remote_failures))
        return work.combine(outputs)
    header = torch.empty(3, dtype=torch.int64)
    dist.recv(header, src=coordinator)
    count, width, dtype_code = (int(item) for item in header)
    if not _gloo_shape_ok(count, width) or dtype_code not in range(len(dtypes)):
        raise ValueError("invalid EP dispatch header")
    hidden = torch.empty((count, width), dtype=dtypes[dtype_code])
    experts = torch.empty(count, dtype=torch.int64)
    if count:
        dist.recv(hidden, src=coordinator)
        dist.recv(experts, src=coordinator)
    error = None
    try:
        output = run_local(rank, hidden, experts)
        if output.shape != hidden.shape or output.dtype != hidden.dtype:
            raise ValueError("EP local output shape or dtype mismatch")
    except BaseException as failure:
        error = failure
    dist.send(torch.tensor((int(error is not None),), dtype=torch.int64),
              dst=coordinator)
    if error is not None:
        raise error
    if output.numel():
        dist.send(output.contiguous(), dst=coordinator)
    return None
