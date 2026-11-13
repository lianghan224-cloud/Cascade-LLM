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
    if hidden_states.ndim != 2 or hidden_states.shape[0] != plan.token_count:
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
