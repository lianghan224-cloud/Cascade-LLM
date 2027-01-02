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
    packed: bool = False


def _valid_counters(message):
    # The Gloo header is signed int64; reject instead of silently truncating
    # booleans/fractions or failing during tensor construction.
    from numbers import Integral
    return all(isinstance(n, Integral) and not isinstance(n, bool)
               and 0 <= n <= torch.iinfo(torch.int64).max
               for n in (message.step, message.microbatch, message.sequence))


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
                or (message.payload.shape[0] != (1 if message.packed else len(message.request_ids)))
                or (message.packed and (edge.kind != "pp" or not message.request_ids))
                or any(size <= 0 for size in message.payload.shape[1:])):
            raise ValueError("message payload shape or request IDs are invalid")
        if not _valid_counters(message):
            raise ValueError("message counters must be nonnegative int64 integers")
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
                tuple(message.request_ids), message.payload.clone(), message.packed,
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


class GlooActivationTransport:
    """CPU point-to-point transport over an initialized Gloo process group.

    The process group owns the blocking-operation timeout. One sender and one
    receiver must process each directed edge in sequence.
    """

    _DTYPES = (torch.float32, torch.float16, torch.bfloat16, torch.int64)

    def __init__(self, edges, max_payload_elements=None, *, max_payload_bytes=8 * 1024 * 1024,
                 max_request_ids=4096, backend="gloo", device="cpu"):
        import torch.distributed as dist

        if not dist.is_initialized() or dist.get_backend() != backend:
            raise RuntimeError("activation transport requires an initialized {} group".format(backend))
        self.device = torch.device(device)
        if (backend, self.device.type) not in {("gloo", "cpu"), ("nccl", "cuda")}:
            raise ValueError("transport backend and tensor device disagree")
        self.dist = dist
        self.edges = frozenset(edges)
        self.max_payload_bytes = int(max_payload_bytes)
        self.max_request_ids = int(max_request_ids)
        if min(self.max_payload_bytes, self.max_request_ids) < 1:
            raise ValueError("activation byte and request ID budgets must be positive")
        # Old callers can still set the element cap; the byte cap always applies.
        self.max_payload_elements = (None if max_payload_elements is None
                                     else int(max_payload_elements))
        if self.max_payload_elements is not None and self.max_payload_elements < 1:
            raise ValueError("max_payload_elements must be positive")
        budget = torch.tensor([self.max_payload_bytes, self.max_request_ids],
                              dtype=torch.int64, device=self.device)
        gathered = [torch.empty_like(budget) for _ in range(dist.get_world_size())]
        dist.all_gather(gathered, budget)
        if any(not torch.equal(peer, budget) for peer in gathered):
            raise ValueError("activation transport budgets disagree across ranks")
        self.next_send = {edge: 0 for edge in self.edges}
        self.next_receive = {edge: 0 for edge in self.edges}
        self.broken = False

    def _send_tensor(self, tensor, rank):
        try:
            self.dist.send(tensor, dst=rank)
        except Exception:
            self.broken = True
            raise

    def _receive_tensor(self, tensor, rank):
        try:
            self.dist.recv(tensor, src=rank)
        except Exception:
            self.broken = True
            raise

    def _check(self, edge, rank):
        if self.broken:
            raise RuntimeError("activation transport process group is broken")
        if edge not in self.edges:
            raise ValueError("message uses unplanned cross-node link")
        if self.dist.get_rank() != rank:
            raise ValueError("process rank does not own link endpoint")

    def send(self, edge, message):
        self._check(edge, edge.source_rank)
        payload = message.payload
        if (not isinstance(payload, torch.Tensor) or payload.device != self.device
                or payload.ndim not in {2, 3} or payload.dtype not in self._DTYPES
                or payload.shape[0] != (1 if message.packed else len(message.request_ids))
                or (message.packed and (edge.kind != "pp" or not message.request_ids))
                or payload.numel() * payload.element_size() > self.max_payload_bytes
                or (self.max_payload_elements is not None
                    and payload.numel() > self.max_payload_elements)
                or len(message.request_ids) > self.max_request_ids
                or any(size < 1 for size in payload.shape[1:])
                or not _valid_counters(message)
                or message.sequence != self.next_send[edge]):
            raise ValueError("invalid or out-of-order activation message")
        shape = tuple(payload.shape)
        header = torch.tensor((
            message.step, message.microbatch, message.sequence,
            shape[0], len(message.request_ids), len(shape), shape[1],
            shape[2] if len(shape) == 3 else 1,
            self._DTYPES.index(payload.dtype), int(message.packed),
        ), dtype=torch.int64, device=self.device)
        ids = torch.tensor(message.request_ids, dtype=torch.int64, device=self.device)
        self._send_tensor(header, edge.target_rank)
        acknowledgement = torch.empty(1, dtype=torch.int64, device=self.device)
        self._receive_tensor(acknowledgement, edge.target_rank)
        if int(acknowledgement[0]) != 1:
            raise ValueError("activation header rejected by receiving rank")
        if ids.numel():
            self._send_tensor(ids, edge.target_rank)
        if payload.numel():
            self._send_tensor(payload.contiguous(), edge.target_rank)
        self.next_send[edge] += 1

    def receive(self, edge, *, step, microbatch):
        self._check(edge, edge.target_rank)
        header = torch.empty(10, dtype=torch.int64, device=self.device)
        self._receive_tensor(header, edge.source_rank)
        got_step, got_microbatch, sequence, count, id_count, ndim, d1, d2, dtype_code, packed = (
            int(item) for item in header
        )
        valid = not (got_step != step or got_microbatch != microbatch
                or sequence != self.next_receive[edge]
                or count < 0 or id_count < 0 or ndim not in {2, 3} or d1 < 1 or d2 < 1
                or packed not in {0, 1}
                or count != (1 if packed else id_count)
                or (packed and (edge.kind != "pp" or id_count == 0))
                or dtype_code not in range(len(self._DTYPES))
                or id_count > self.max_request_ids)
        payload_elements = count * d1 * d2 if valid else 0
        valid = valid and (
            payload_elements * torch.tensor([], dtype=self._DTYPES[dtype_code]).element_size()
            <= self.max_payload_bytes and
            (self.max_payload_elements is None
             or payload_elements <= self.max_payload_elements)
        )
        self._send_tensor(torch.tensor([int(valid)], dtype=torch.int64, device=self.device),
                          edge.source_rank)
        if not valid:
            raise ValueError("activation payload exceeds negotiated byte budget")
        ids = torch.empty(id_count, dtype=torch.int64, device=self.device)
        if id_count:
            self._receive_tensor(ids, edge.source_rank)
        shape = (count, d1) if ndim == 2 else (count, d1, d2)
        payload = torch.empty(shape, dtype=self._DTYPES[dtype_code], device=self.device)
        if payload.numel():
            self._receive_tensor(payload, edge.source_rank)
        self.next_receive[edge] += 1
        return ActivationMessage(
            got_step, got_microbatch, sequence,
            tuple(int(item) for item in ids), payload, bool(packed),
        )


class NCCLActivationTransport(GlooActivationTransport):
    """The same validated PP frames on rank-local CUDA tensors."""

    def __init__(self, edges, device, max_payload_elements=None, **budgets):
        super().__init__(edges, max_payload_elements, backend="nccl", device=device,
                         **budgets)
