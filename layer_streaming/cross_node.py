"""Read-only cross-node communication edges from a parallel grid."""

from dataclasses import dataclass
from collections import deque
from threading import Condition
from time import monotonic

import torch


@dataclass(frozen=True)
class CrossNodeEdge:
    kind: str
    source_rank: int
    target_rank: int
    source_node: str
    target_node: str


def plan_cross_node_edges(grid, node_ids):
    grid = tuple(grid)
    node_ids = tuple(str(node) for node in node_ids)
    if len(grid) != len(node_ids) or not node_ids or any(not node for node in node_ids):
        raise ValueError("one nonempty node ID is required per rank")
    if tuple(rank.rank for rank in grid) != tuple(range(len(grid))):
        raise ValueError("parallel grid ranks must be ordered and contiguous")
    by_coordinate = {
        (rank.dp, rank.pp, rank.ep, rank.tp): rank
        for rank in grid
    }
    if len(by_coordinate) != len(grid):
        raise ValueError("parallel grid has duplicate coordinates")
    ep_count = 1 + max(rank.ep for rank in grid)
    edges = []
    for rank in grid:
        next_stage = by_coordinate.get((rank.dp, rank.pp + 1, rank.ep, rank.tp))
        if next_stage is not None and node_ids[rank.rank] != node_ids[next_stage.rank]:
            edges.append(CrossNodeEdge(
                "pp", rank.rank, next_stage.rank,
                node_ids[rank.rank], node_ids[next_stage.rank],
            ))
        for peer_ep in range(rank.ep + 1, ep_count):
            peer = by_coordinate.get((rank.dp, rank.pp, peer_ep, rank.tp))
            if peer is not None and node_ids[rank.rank] != node_ids[peer.rank]:
                edges.append(CrossNodeEdge(
                    "ep", rank.rank, peer.rank,
                    node_ids[rank.rank], node_ids[peer.rank],
                ))
                edges.append(CrossNodeEdge(
                    "ep", peer.rank, rank.rank,
                    node_ids[peer.rank], node_ids[rank.rank],
                ))
    return tuple(edges)


@dataclass(frozen=True)
class ActivationMessage:
    step: int
    microbatch: int
    sequence: int
    request_ids: tuple
    payload: torch.Tensor


class MockCrossNodeTransport:
    """Bounded CPU transport contract for planned directed PP/EP links."""

    def __init__(self, edges):
        self.edges = frozenset(edges)
        self.pending = {edge: deque() for edge in self.edges}
        self.next_send = {edge: 0 for edge in self.edges}
        self.next_receive = {edge: 0 for edge in self.edges}
        self.last_send = {edge: (-1, -1) for edge in self.edges}
        self.condition = Condition()
        self.closed = False

    def _check_edge(self, edge):
        if edge not in self.edges:
            raise ValueError("message uses unplanned cross-node link")

    def send(self, edge, source_rank, message, timeout_seconds=1.0):
        self._check_edge(edge)
        if source_rank != edge.source_rank:
            raise ValueError("message sender does not own link")
        if (not isinstance(message.payload, torch.Tensor)
                or message.payload.device.type != "cpu"
                or message.payload.ndim not in {2, 3}
                or message.payload.shape[0] != len(message.request_ids)
                or any(size <= 0 for size in message.payload.shape[1:])):
            raise ValueError("message payload shape or request IDs are invalid")
        if min(message.step, message.microbatch, message.sequence) < 0:
            raise ValueError("message counters must be nonnegative")
        deadline = monotonic() + float(timeout_seconds)
        with self.condition:
            if self.closed:
                raise RuntimeError("transport is closed")
            if message.sequence != self.next_send[edge]:
                raise ValueError("duplicate or out-of-order message sequence")
            if (message.step, message.microbatch) < self.last_send[edge]:
                raise ValueError("step or microbatch regressed on link")
            while self.pending[edge]:
                remaining = deadline - monotonic()
                if remaining <= 0:
                    raise TimeoutError("cross-node send timed out")
                self.condition.wait(remaining)
                if self.closed:
                    raise RuntimeError("transport is closed")
            self.pending[edge].append(ActivationMessage(
                message.step, message.microbatch, message.sequence,
                tuple(message.request_ids), message.payload.clone(),
            ))
            self.next_send[edge] += 1
            self.last_send[edge] = (message.step, message.microbatch)
            self.condition.notify_all()

    def receive(self, edge, target_rank, sequence, timeout_seconds=1.0,
                step=None, microbatch=None):
        self._check_edge(edge)
        if target_rank != edge.target_rank:
            raise ValueError("message recipient does not own link")
        deadline = monotonic() + float(timeout_seconds)
        with self.condition:
            if sequence != self.next_receive[edge]:
                raise ValueError("duplicate or out-of-order receive sequence")
            while not self.pending[edge]:
                if self.closed:
                    raise RuntimeError("transport is closed")
                remaining = deadline - monotonic()
                if remaining <= 0:
                    raise TimeoutError("cross-node receive timed out")
                self.condition.wait(remaining)
            message = self.pending[edge][0]
            if ((step is not None and message.step != step) or
                    (microbatch is not None and message.microbatch != microbatch)):
                raise ValueError("received unexpected step or microbatch")
            self.pending[edge].popleft()
            self.next_receive[edge] += 1
            self.condition.notify_all()
            return message

    def close(self):
        with self.condition:
            self.closed = True
            for queue in self.pending.values():
                queue.clear()
            self.condition.notify_all()
