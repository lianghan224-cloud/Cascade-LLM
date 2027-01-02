"""Session-bound ordered PP links. Gloo controls and replies never use CUDA.

The sole coordinator preposts a full bounded reply per worker per occupied slot.
Issuing a later activation never waits for its predecessor's reply. Tensors
and asynchronous Work objects stay owned until explicit completion. Gloo
and NCCL have different groups and independent P2P ordering.
"""

from dataclasses import dataclass, field
from datetime import timedelta
import hashlib
import json
import math
from time import monotonic, sleep

import torch
import torch.distributed as dist

from .pipeline_n_runtime import pipeline_edges


def header_limit(max_active):
    """Bound one control record, including a full set of simultaneous admission leases."""
    if type(max_active) is not int or max_active<1:
        raise ValueError("positive PP admission width required")
    return 4096 + 256 * max_active


def control_storage(stage_count, max_active, depth, width, top_k):
    """Upper bound on simultaneous Gloo payload buffers, in logical stage order."""
    if (not all(type(n) is int and n>0 for n in (stage_count, depth, width, top_k))
            or type(max_active) is not int or max_active<width):
        raise ValueError("invalid PP control dimensions")
    if stage_count == 1:
        return (0,)
    frame = header_limit(max_active) + PipelineWire._LENGTH_BYTES
    candidates = width*top_k*(4+8)
    # Reserve send and receive frames. The first actor talks to all peers,
    # plus one activation header. Intermediates also forward activations.
    return tuple(depth * (
        ((2*(stage_count-1)+1)*frame+candidates) if i==0 else
        (3*frame+candidates) if i==stage_count-1 else 4*frame)
        for i in range(stage_count))


def encoded(value):
    return json.dumps(value, allow_nan=False, separators=(",", ":"), sort_keys=True).encode()


def fingerprint(value):
    return hashlib.sha256(encoded(value)).hexdigest()


def _unique(pairs):
    record = dict(pairs)
    if len(record) != len(pairs):
        raise ValueError("duplicate PP header field")
    return record


@dataclass
class Pending:
    """Own every submitted tensor until wait succeeds, including shape headers."""
    items: list = field(default_factory=list)

    def hold(self, work, tensor):
        self.items.append((work, tensor))


def wait_ready(event, deadline):
    if event is None:
        return
    # No device-wide synchronize. An event covers only its producer stream.
    while not event.query():
        if monotonic() >= deadline:
            raise TimeoutError("PP stream fence did not complete")
        sleep(0.001)


def record_ready(device):
    if device.type == "cpu":
        return None
    return torch.cuda.current_stream(device).record_event()


class PipelineWire:
    """One ordered sender per edge. The default group is always Gloo."""

    # Protocol constants are tags, not rank numbers. Never multiplex a reply
    # body onto a tag shared by already preposted headers.
    _TAGS = {"pp_control": 10, "pp_ack": 20, "pp": 30, "pp_result": 40}
    _VERSION = 2
    _LENGTH_BYTES = 8

    @torch.inference_mode(False)
    def __init__(self, topology, rank, device, session, timeout_seconds, *,
                 activation_group, max_header_bytes, contract, trace):
        self.topology = tuple(topology)
        self.rank = rank
        self.device = torch.device(device)
        self.session = session
        self.timeout = timeout_seconds
        self.trace = trace
        self.group = activation_group
        self.limit = max_header_bytes
        if (not dist.is_initialized() or dist.get_backend() != "gloo"
                or dist.get_rank() != rank or dist.get_world_size() != len(topology)
                or type(session) is not str or not session or type(self.limit) is not int
                or self.limit < 1 or not math.isfinite(self.timeout) or self.timeout <= 0):
            raise ValueError("invalid PP Gloo group, session or work budget")
        if self.device.type == "cuda":
            if (self.group is None or dist.get_backend(self.group) != "nccl"
                    or dist.get_rank(self.group) != rank
                    or dist.get_world_size(self.group) != len(topology)):
                raise ValueError("PP CUDA activation group is missing or reordered")
        elif self.device.type != "cpu" or self.group is not None:
            raise ValueError("CPU activation transport requires the Gloo group")
        self.controls, self.acks, self.forwards, self.result = pipeline_edges(len(topology))
        edges = (*self.controls, *self.acks, *self.forwards, self.result)
        self.sent = {edge: 0 for edge in edges}
        self.received = {edge: 0 for edge in edges}
        self.spans = [(r.rank, r.layer_start, r.layer_stop) for r in self.topology]
        self.contract = fingerprint([self._VERSION, self.spans, self.limit, contract, self.session])
        self.frame_bytes = self._LENGTH_BYTES + self.limit
        digest = torch.tensor(list(bytes.fromhex(self.contract)), dtype=torch.uint8)
        peers = [torch.empty_like(digest) for _ in self.topology]
        dist.all_gather(peers, digest)
        if not all(torch.equal(peer, digest) for peer in peers):
            raise ValueError("PP peers did not agree on session, execution or topology")
        self.trace("connected", control="gloo", activation="nccl" if self.group is not None else "gloo",
                   ordered_ranks=[r.rank for r in self.topology], contract=self.contract,
                   version=self._VERSION, frame_bytes=self.frame_bytes)

    def _identity(self, edge, sequence):
        return dict(contract=self.contract, direction=edge.kind, sequence=sequence,
                    sender=self.spans[edge.source_rank], receiver=self.spans[edge.target_rank])

    def _wait(self, work, deadline):
        remaining = deadline - monotonic()
        if remaining <= 0 or not work.wait(timedelta(seconds=remaining)):
            raise TimeoutError("PP operation exceeded the work lease")

    def finish(self, pending, deadline):
        for work, tensor in pending.items:
            if tensor.is_cuda:
                # NCCL wait orders the current stream after the send. The
                # per-transfer event proves completion before storage reuse.
                with torch.cuda.device(tensor.device):
                    self._wait(work, deadline)
                    wait_ready(record_ready(tensor.device), deadline)
            else:
                self._wait(work, deadline)
        pending.items.clear()

    @torch.inference_mode(False)
    def send(self, edge, body, pending):
        if edge not in self.sent or self.rank != edge.source_rank:
            raise ValueError("unplanned PP sender or direction")
        tag = self._TAGS[edge.kind]
        data = encoded([self._identity(edge, self.sent[edge]), body])
        if not 0 < len(data) <= self.limit:
            raise ValueError("PP control exceeds negotiated envelope")
        # A variable second message would block the returning worker until
        # collect() reads its size. Reserve the entire bounded receive now.
        frame = bytearray(self.frame_bytes)
        frame[:self._LENGTH_BYTES] = len(data).to_bytes(self._LENGTH_BYTES, "little")
        frame[self._LENGTH_BYTES:self._LENGTH_BYTES+len(data)] = data
        content = torch.frombuffer(frame, dtype=torch.uint8)
        pending.hold(dist.isend(content, dst=edge.target_rank, tag=tag), content)
        self.sent[edge] += 1

    @torch.inference_mode(False)
    def post(self, edge):
        if edge not in self.received or self.rank != edge.target_rank:
            raise ValueError("unplanned PP receiver or direction")
        buf = torch.empty(self.frame_bytes, dtype=torch.uint8)
        return dist.irecv(buf, src=edge.source_rank, tag=self._TAGS[edge.kind]), buf

    @torch.inference_mode(False)
    def receive(self, edge, deadline, *, posted=None):
        work, buf = self.post(edge) if posted is None else posted
        self._wait(work, deadline)
        length = int.from_bytes(bytes(buf[:self._LENGTH_BYTES].tolist()),"little")
        if not 0 < length <= self.limit:
            raise ValueError("PP control length outside negotiated envelope")
        data = bytes(buf[self._LENGTH_BYTES:self._LENGTH_BYTES+length].tolist())
        frame = json.loads(data, object_pairs_hook=_unique)
        if (type(frame) is not list or len(frame) != 2 or type(frame[1]) is not dict
                or encoded(frame[0]) != encoded(self._identity(edge, self.received[edge]))):
            raise ValueError("stale, duplicated, reordered or foreign PP control")
        self.received[edge] += 1
        return frame[1]

    @torch.inference_mode(False)
    def activate(self, edge, binding, tensor, pending):
        self.send(edge, binding, pending)
        # NCCL ignores tags, and carries only this one ordered tensor stream.
        options = {"group": self.group} if self.group is not None else {"tag": self._TAGS[edge.kind] + 2}
        if tensor.is_inference():
            tensor = tensor.clone()
        pending.hold(dist.isend(tensor, dst=edge.target_rank, **options), tensor)

    @torch.inference_mode(False)
    def activation(self, edge, binding, shape, dtype, deadline):
        actual = self.receive(edge, deadline)
        if encoded(actual) != encoded(binding):
            raise ValueError("PP activation metadata differs from independently received intent")
        tensor = torch.empty(shape, device=self.device, dtype=dtype)
        if self.group is None:
            work = dist.irecv(tensor, src=edge.source_rank, tag=self._TAGS[edge.kind] + 2)
            self._wait(work, deadline)
        else:
            self._wait(dist.irecv(tensor, src=edge.source_rank, group=self.group), deadline)
            wait_ready(record_ready(self.device), deadline)
        return tensor

    @torch.inference_mode(False)
    def candidates(self, tensors, pending):
        if self.rank != self.result.source_rank:
            raise ValueError("only the final stage can return token candidates")
        for offset, tensor in enumerate(tensors):
            if tensor.numel():
                tag = self._TAGS[self.result.kind] + offset
                if tensor.is_inference():
                    tensor = tensor.clone()
                pending.hold(dist.isend(tensor, dst=self.result.target_rank, tag=tag), tensor)

    @torch.inference_mode(False)
    def post_candidates(self, shape):
        if self.rank != self.result.target_rank:
            raise ValueError("only the scheduler receives candidates")
        values = torch.empty(shape, dtype=torch.float32)
        indices = torch.empty(shape, dtype=torch.int64)
        pending = Pending()
        for offset, tensor in enumerate((values, indices)):
            if tensor.numel():
                tag = self._TAGS[self.result.kind] + offset
                pending.hold(dist.irecv(tensor, src=self.result.source_rank, tag=tag), tensor)
        return pending, (values, indices)
