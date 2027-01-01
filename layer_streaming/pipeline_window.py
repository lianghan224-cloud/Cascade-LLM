"""Bounded N-stage execution for ContinuousBatchScheduler.

The scheduler owns demand, chunking, history and RNG. A slot carries one
immutable work item through a topology and remains leased through the final
read on every stage. Depth one and the local cut-by-cut oracle share this
executor. An uncertain result poisons the session instead of replaying it.
"""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from itertools import accumulate
from time import monotonic

import torch

from .batch_schedule import WorkItemMeta
from .kv.ragged_api import RaggedBatchKVCache
from .parallel_topology import (
    LocalLayerKVCache, PipelineHandoff, run_rank_cpu_stage, unpack_pipeline_handoff,
)
from .pipeline_wire import Pending, encoded, fingerprint, record_ready, wait_ready


@dataclass(frozen=True)
class Admission:
    request_id: int
    epoch: int
    capacity: int
    prompt_length: int

    def __post_init__(self):
        if (any(type(i) is not int for i in vars(self).values()) or self.request_id < 0
                or self.epoch < 1 or not 0 < self.prompt_length < self.capacity):
            raise ValueError("invalid PP owner generation or capacity")


@dataclass(frozen=True)
class Ticket:
    step: int
    microbatch: int
    phase: str
    ids: tuple
    epochs: tuple
    starts: tuple
    lengths: tuple
    input_end_rows: tuple
    valid_rows: tuple
    head_rows: tuple

    @classmethod
    def create(cls, step, microbatch, meta, leases, diagnostic):
        ids = meta.request_ids
        if (type(meta) is not WorkItemMeta or type(diagnostic) is not bool
                or type(step) is not int or type(microbatch) is not int
                or step < 0 or microbatch < 0 or not set(ids) <= set(leases)):
            raise ValueError("unbound PP work descriptor")
        ends = tuple(n - 1 for n in accumulate(meta.query_lengths))
        valid = []
        for i, (rid, start, stop) in enumerate(zip(ids, meta.starts, meta.sequence_lengths)):
            lease = leases[rid]
            if (lease.request_id != rid or stop >= lease.capacity
                    or (meta.phase == "decode" and start < lease.prompt_length)
                    or (meta.phase == "prefill" and stop > lease.prompt_length)):
                raise ValueError("PP phase, owner or absolute position disagrees with admission")
            if stop >= lease.prompt_length:
                valid.append(ends[i])
        return cls(step, microbatch, meta.phase, ids, tuple(leases[i].epoch for i in ids),
                   meta.starts, meta.query_lengths, ends, tuple(valid),
                   tuple(range(ends[-1] + 1)) if diagnostic else tuple(valid))

    def lengths_after(self):
        return tuple(start + n for start, n in zip(self.starts, self.lengths))

    def result_ids(self):
        valid = set(self.valid_rows)
        return tuple(i for i, end in zip(self.ids, self.input_end_rows) if end in valid)

    def intent(self):
        # Deterministic row order is checked independently on every stage.
        # Avoid an O(tokens) wire header for all-row diagnostics.
        return dict(step=self.step, microbatch=self.microbatch, phase=self.phase,
                    ids=self.ids, epochs=self.epochs, starts=self.starts, lengths=self.lengths,
                    rows=fingerprint([self.input_end_rows, self.valid_rows, self.head_rows]))

    def activation(self, engine):
        return dict(work=fingerprint(self.intent()), step=self.step, microbatch=self.microbatch,
                    shape=(1, sum(self.lengths), engine.plan.geometry.hidden_size),
                    dtype=str(engine.kv_runtime.dtype))

    def reply(self, final, k):
        result = dict(work=fingerprint(self.intent()), step=self.step, microbatch=self.microbatch,
                      kv_lengths=self.lengths_after(), consumed=True)
        if final:
            result.update(ids=self.result_ids(), shape=(len(self.valid_rows), k),
                          dtypes=("torch.float32", "torch.int64"),
                          outcome="candidates" if self.valid_rows else "no_output")
        return result


def _same(actual, expected, what):
    if encoded(actual) != encoded(expected):
        raise ValueError("PP " + what + " differs from bound work")


def _pages(kv, states):
    pages = []
    for owner in states:
        row = []
        for index, handle in enumerate(owner.block_table.handles):
            desc = kv.page_pool.descriptor(handle)
            if ("request", owner.request_id, index) not in desc.logical_mappings:
                raise ValueError("stale or foreign PP page mapping")
            row.append((handle.page_id, handle.generation))
        pages.append(row)
    return pages


class PipelineStage:
    """Same local stage, KV and diagnostics for in-process and remote runs."""

    def __init__(self, engine, trace, *, limits, diagnostic, check_authorization):
        self.engine = engine
        self.rank = engine.rank
        self.index = self.rank.rank
        self.topology = engine.topology
        self.final = self.rank == self.topology[-1]
        self.kv = engine.kv_runtime
        self.device = self.kv.device
        self.trace = trace
        self.limits = limits
        self.diagnostic = diagnostic
        self.check = check_authorization
        self.leases = {}
        self.states = {}
        self.last_epoch = 0
        self.last_step = -1
        self.last_microbatch = -1
        self.runtime = engine.streaming_runtime
        self.k = min(engine.executor.top_k, engine.plan.geometry.vocab_size)
        if trace.observe:
            self.kv.enable_attention_route_events(trace)

    def install(self, leases, *, local=False):
        for lease in leases:
            rid = lease.request_id
            if (rid in self.leases or self.last_epoch + 1 != lease.epoch
                    or lease.capacity > self.limits["max_context_tokens"]
                    or len(self.leases) >= self.limits["max_active"]):
                raise ValueError("duplicate, stale or excessive PP admission")
            state = self.kv.request(rid) if local else self.kv.create_request(lease.capacity, rid)
            if state.sequence_length or state.block_table.max_length != lease.capacity:
                raise ValueError("PP admission bound to incompatible KV")
            self.leases[rid] = lease
            self.states[rid] = state
            self.last_epoch = lease.epoch
            self.trace("admitted", **asdict(lease))

    def release(self, leases, timeout, *, local=False):
        if not local:
            self.kv.quiesce(timeout_seconds=timeout)
        for lease in leases:
            rid = lease.request_id
            if self.leases.get(rid) != lease:
                raise ValueError("release does not own the active PP generation")
            state = self.states.pop(rid)
            del self.leases[rid]
            if not local:
                self.kv.release(state)
                self.trace("released", id=rid, epoch=lease.epoch, free_pages=self.kv.page_pool.free_pages)

    def drain(self, timeout):
        if self.states or self.leases or self.kv.request_table:
            raise RuntimeError("live PP owners remain at close")
        self.kv.quiesce(timeout_seconds=timeout)
        if self.kv.page_pool.allocated_pages:
            raise RuntimeError("PP KV pages remain at close")
        if self.trace.observe:
            self.kv.detach_attention_route_events(self.trace)
        self.trace("drained", owners=len(self.kv.request_table),
                   free_pages=self.kv.page_pool.free_pages, page_count=self.kv.page_pool.page_count)

    def reconstruct(self, intent, *, original=None):
        ids, lengths = tuple(intent["ids"]), tuple(intent["lengths"])
        if (not ids or len(ids) > self.limits["max_batch_size"]
                or any(type(i) is not int or i not in self.states for i in ids)
                or len(ids) != len(lengths) or any(type(n) is not int or n <= 0 for n in lengths)
                or sum(lengths) > self.limits["max_work_item_tokens"]
                or max(lengths) > self.limits["prefill_chunk_tokens"]):
            raise ValueError("invalid PP owners or work shape")
        states = [self.states[i] for i in ids]
        self.kv.request_table.owned_batch(states)
        _pages(self.kv, states)
        meta = WorkItemMeta.capture(intent["phase"], states, lengths)
        ticket = Ticket.create(intent["step"], intent["microbatch"], meta, self.leases, self.diagnostic)
        _same(intent, ticket.intent(), "work generation, position, phase or projection order")
        if (ticket.microbatch != self.last_microbatch + 1
                or ticket.step not in (self.last_step, self.last_step + 1)):
            raise ValueError("repeated or reordered PP step")
        self.last_step, self.last_microbatch = ticket.step, ticket.microbatch
        if original is not None:
            if original.runtime is not self.kv or original.work_item_meta != meta:
                raise ValueError("scheduler supplied a stale local work item")
            return ticket, original
        cache = RaggedBatchKVCache(self.kv, states)
        cache.work_item_meta = meta
        if meta.phase == "prefill":
            cache.prompt_lengths = tuple(self.leases[rid].prompt_length for rid in ids)
        cache.use_sdpa_projection = True
        cache.batch_execution = self.engine.capability.execution
        return ticket, cache

    def compute(self, ticket, cache, deadline, *, tokens=None, activation=None):
        self.check()
        engine, trace, device = self.engine, self.trace, self.device
        executor = engine.executor
        cache.batch_execution = engine.capability.execution
        engine.verify(self.runtime, executor=executor)
        meta = cache.work_item_meta
        trace("stage_start", **asdict(ticket))
        original = executor.kv_cache
        executor.kv_cache = LocalLayerKVCache(cache, self.rank)
        # Preserve immutable admission and delivery geometry even if a
        # diagnostic asks the final stage to project every live row.
        executor.kv_cache._pipeline_ticket = ticket
        executor.kv_cache._pipeline_prompts = tuple(self.leases[r].prompt_length for r in ticket.ids)
        try:
            executor.kv_cache.set_work_item(ticket.lengths)
            positions = cache.create_work_positions(device)
            ends = torch.tensor(ticket.input_end_rows, dtype=torch.long, device=device)
            if self.rank == self.topology[0]:
                if activation is not None or tuple(map(len, tokens)) != ticket.lengths:
                    raise ValueError("PP input does not match the scheduler")
                inputs = dict(input_ids=torch.tensor([[t for row in tokens for t in row]], device=device,
                                                     dtype=torch.long), position_ids=positions,
                              output_positions=ends)
                if trace.observe:
                    trace("inputs", microbatch=ticket.microbatch, tokens=tokens)
            else:
                if tokens is not None or activation is None:
                    raise ValueError("non-input PP stage requires an activation")
                trace.activation("recv", ticket, activation)
                # Canonical positions are reconstructed from the checked local
                # live snapshot. No extra position tensor crosses the link.
                state = unpack_pipeline_handoff(PipelineHandoff(activation, positions, ends, ticket.ids),
                                                 ticket.ids)
                state.position_ids = positions
                inputs = dict(state=state)
            with trace.observing(ticket):
                state = run_rank_cpu_stage(self.rank, engine.plan, executor, engine.weights,
                                           runtime=engine.streaming_runtime,
                                           head_rows=ticket.head_rows, **inputs)
            if engine.precision_policy is not None:
                trace("precision", microbatch=ticket.microbatch, precision=engine.precision_policy.last)
            cache.check_partition()
            self.kv.request_table.owned_batch(cache.states)
            if (tuple(s.sequence_length for s in cache.states) != ticket.lengths_after()
                    or any(s.pending_append is not None or any(n != s.sequence_length for n in s.layer_lengths)
                           for s in cache.states)):
                raise ValueError("partial local PP KV completion")
            pages = _pages(self.kv, cache.states)
            path = None
            if self.final:
                if trace.capture_logits:
                    if (state.logits is None or state.logits.shape !=
                            (1, len(ticket.head_rows), engine.plan.geometry.vocab_size)):
                        raise ValueError("missing PP full vocabulary rows")
                    path = trace.logits(ticket, state.logits.squeeze(0))
                payload = self._candidates(ticket, state)
            else:
                if state.layer_values or state.logits is not None:
                    raise ValueError("unfinished PP layer handoff")
                # Process-group threads must be able to mutate versioned
                # buffers even when the actor runs under inference_mode.
                with torch.inference_mode(False):
                    payload = state.hidden_states.detach().clone(memory_format=torch.contiguous_format)
                binding = ticket.activation(engine)
                _same((tuple(payload.shape), str(payload.dtype)), (binding["shape"], binding["dtype"]),
                      "activation shape or dtype")
            ready = record_ready(device)
            wait_ready(ready, deadline)
            if monotonic() >= deadline:
                raise TimeoutError("PP local stage missed work deadline")
            trace("stage_done", **asdict(ticket), layer_start=self.rank.layer_start,
                  layer_stop=self.rank.layer_stop, kv_lengths=ticket.lengths_after(),
                  kv_pages=pages, logits_file=path)
            if activation is not None:
                trace("last_consume", microbatch=ticket.microbatch, source="activation")
            if not self.final:
                trace.activation("send", ticket, payload)
            return payload
        finally:
            executor.kv_cache = original

    def _candidates(self, ticket, state):
        values, indices = state.topk_values, state.topk_indices
        expected = (1, len(ticket.head_rows), self.k)
        if (values is None or indices is None or values.shape != expected or indices.shape != expected
                or not values.is_floating_point() or indices.dtype != torch.long):
            raise ValueError("PP candidate output disagrees with projected Head rows")
        # Diagnostics widen projection only. Only eligible endpoint candidates
        # leave the final rank, and a zero-row packet still has an explicit ACK.
        selection = getattr(state, "_head_selection", None)
        if selection is not None and ticket.valid_rows == ticket.head_rows:
            raise ValueError("unexpected partitioned result index")
        if ticket.valid_rows != ticket.head_rows:
            if selection is not None:
                from .final_fusion import EndpointRows
                if type(selection) is not EndpointRows:
                    raise ValueError("unbound partitioned result index")
                take = selection.consume(ticket, self.device)
                state._head_selection = None
            else:
                positions = {r: i for i, r in enumerate(ticket.head_rows)}
                take = torch.tensor([positions[r] for r in ticket.valid_rows],
                                    device=self.device, dtype=torch.long)
            values, indices = values.index_select(1, take), indices.index_select(1, take)
        result = (values.squeeze(0).float().cpu().contiguous(),
                  indices.squeeze(0).cpu().contiguous())
        self.trace("candidate_ready", step=ticket.step, microbatch=ticket.microbatch,
                   ids=ticket.result_ids(), valid_rows=ticket.valid_rows,
                   outcome="candidates" if ticket.valid_rows else "no_output",
                   nbytes=sum(t.numel() * t.element_size() for t in result))
        return result


@dataclass
class _Flight:
    ticket: Ticket
    pending: Pending
    replies: tuple
    deadline: float
    candidates: tuple
    incoming: Pending


class WindowPipelineRuntime:
    """First-rank hooks. All decisions about request selection stay in the scheduler."""

    requires_explicit_phase = True
    pipeline_window = True

    def __init__(self, stages, *, wire, max_inflight, timeout_seconds):
        self.stages = tuple(stages)
        self.first = first = self.stages[0]
        self.trace = first.trace
        self.topology = first.topology
        self.wire = wire
        self.rank = first.rank
        self.kv_runtime = first.kv
        self.device = first.device
        self.executor = first.engine.executor
        self.weights = first.engine.weights
        self.streaming_runtime = first.engine.streaming_runtime
        self.plan = first.engine.plan
        self.backend_phase_plan = first.engine.backend_phase_plan
        self.max_work_item_tokens = first.limits["max_work_item_tokens"]
        self.max_work_item_requests = first.limits["max_batch_size"]
        self.max_inflight = max_inflight
        self.timeout_seconds = timeout_seconds
        if (type(max_inflight) is not int or max_inflight < 1
                or tuple(stage.rank for stage in stages) != (self.topology if wire is None else self.topology[:1])
                or any(stage.topology != self.topology for stage in stages)
                or (wire is not None and (wire.topology != self.topology or wire.rank != first.index))):
            raise ValueError("invalid local or distributed PP window")
        self._bound_limits = (self.max_inflight, self.max_work_item_tokens, self.max_work_item_requests)
        self.step = -1
        self.next_microbatch = 0
        self.epoch = 0
        self.active = {}
        self.admitting = []
        self.pending = []
        self._cohort_sizes = ()
        self._cohorts = None
        self.quarantined = False
        self.closed = False
        self.before_collect = None
        first.runtime = self

    @property
    def cohort_sizes(self):
        return self._cohort_sizes

    @cohort_sizes.setter
    def cohort_sizes(self, sizes):
        # Only the fixed-load comparison opts in. Continuous service retains
        # the scheduler's normal dynamic admission and rotation policy.
        if (self.step!=-1 or self.pending or self.active or type(sizes) is not tuple
                or any(type(n) is not int or not 0<n<=self.max_work_item_requests for n in sizes)
                or (sizes and sum(sizes)!=self.first.limits["max_active"])):
            raise ValueError("invalid fixed microbatch partition or changed active comparison")
        self._cohort_sizes=sizes

    def cohort(self, active, offset):
        """Constrain a fixed-load comparison to the same owners at every decode position."""
        owners=tuple((r.request_id,r.remote_admission_receipt.epoch) for r in active)
        if self._cohorts is None:
            if len(active)!=sum(self.cohort_sizes) or offset or self.next_microbatch:
                raise ValueError("fixed comparison requires simultaneous admission")
            stops=tuple(accumulate(self.cohort_sizes))
            self._cohorts=tuple(owners[end-n:end] for end,n in zip(stops,self.cohort_sizes))
        group=self._cohorts[(self.next_microbatch+offset)%len(self._cohorts)]
        if owners[:len(group)]!=group:
            raise ValueError("fixed microbatch changed its owners, order or generations")
        return active[:len(group)]

    def verify_binding(self, kv_runtime, executor):
        if (self.quarantined or self.closed or kv_runtime is not self.kv_runtime
                or executor is not self.executor or self.first.engine.executor is not executor
                or self.first.engine.kv_runtime is not kv_runtime
                or self._bound_limits != (self.max_inflight, self.max_work_item_tokens,
                                          self.max_work_item_requests)
                or self.first.engine.backend_phase_plan is not self.backend_phase_plan):
            raise ValueError("PP runtime, queue or execution binding changed")
        self.first.engine.verify(self, executor=executor)

    def run_batch_work_item(self, executor, request_ids, tokens, positions):
        # Only ContinuousBatchScheduler can reserve slots, commit and return
        # queue credits. Old synchronous callers must use PipelineBatchRuntime.
        raise RuntimeError("PP window requires a scheduled workload")

    def quarantine(self, error):
        if not self.quarantined:
            self.quarantined = True
            self.trace("quarantined", error=repr(error), pending=len(self.pending),
                       owners=sorted(self.active), reusable=False)

    def admit_request(self, request_id, capacity, *, prompt_length):
        if request_id in self.active or self.closed or self.quarantined:
            raise ValueError("invalid or duplicate PP owner")
        lease = Admission(request_id, self.epoch + 1, capacity, prompt_length)
        self.epoch = lease.epoch
        self.active[request_id] = lease
        self.admitting.append(lease)
        return lease

    def _command(self, command, pending):
        wire = self.wire
        # Reserve all reply slots before posting the first forward. The
        # coordinator alone receives them in monotonically increasing order.
        replies = tuple(wire.post(edge) for edge in wire.acks)
        for edge in wire.controls:
            wire.send(edge, command, pending)
        return replies

    def _responses(self, replies, deadline):
        for edge, posted in zip(self.wire.acks, replies, strict=True):
            yield edge.source_rank, self.wire.receive(edge, deadline, posted=posted)

    def _control(self, op, leases=()):
        if self.pending or self.closed or self.quarantined:
            raise RuntimeError("PP control attempted before a proven window boundary")
        self.first.check()
        command = dict(op=op, leases=[asdict(x) for x in leases], step=self.step,
                       next_microbatch=self.next_microbatch)
        deadline = monotonic() + self.timeout_seconds
        if self.wire is not None:
            pending = Pending()
            replies = self._command(command, pending)
        for stage in self.stages:
            if op == "install":
                stage.install(leases, local=stage is self.first)
            elif op == "release":
                stage.release(leases, self.timeout_seconds, local=stage is self.first)
            elif op == "drain":
                stage.drain(self.timeout_seconds)
            else:
                raise ValueError("unknown PP control")
        if self.wire is not None:
            for _, response in self._responses(replies, deadline):
                _same(response, dict(completed=fingerprint(command)), "control completion")
            self.wire.finish(pending, deadline)

    def flush_admissions(self):
        if self.admitting:
            leases = tuple(self.admitting)
            self._control("install", leases)
            del self.admitting[:len(leases)]

    def release_all(self, leases):
        if (len({lease.request_id for lease in leases}) != len(leases)
                or any(self.active.get(lease.request_id) is not lease for lease in leases)):
            raise ValueError("PP release cannot consume a stale or foreign generation")
        self._control("release", leases)
        for lease in leases:
            del self.active[lease.request_id]

    def terminal(self, item):
        self.trace("terminal", id=item.request_id, epoch=item.remote_admission_receipt.epoch,
                   status=item.status, generated=len(item.generated),
                   free_pages=self.kv_runtime.page_pool.free_pages)

    def begin_step(self):
        if self.closed or self.quarantined or self.pending or self.admitting:
            raise RuntimeError("PP window cannot start with unverified work")
        self.step += 1

    def submit(self, cache, tokens, positions):
        if len(self.pending) >= self.max_inflight or self.closed or self.quarantined:
            raise RuntimeError("PP window cannot reserve another slot")
        meta = cache.work_item_meta
        meta.check_live(cache.states)
        meta.check_positions(positions)
        if any(set(meta.request_ids).intersection(flight.ticket.ids) for flight in self.pending):
            raise RuntimeError("cannot dispatch a dependent token before commit")
        ticket = Ticket.create(self.step, self.next_microbatch, meta, self.active, self.first.diagnostic)
        deadline = monotonic() + self.timeout_seconds
        self.trace.point("before_compute", ticket)
        intent = ticket.intent()
        self.first.reconstruct(intent, original=cache)
        payload = self.first.compute(ticket, cache, deadline, tokens=tokens)
        pending = Pending()
        replies = ()
        incoming = Pending()
        if self.wire is not None:
            # Both return tensors have exact bounded shapes known to the
            # scheduler. Receive into private slots before issuing a forward,
            # independent of when the commit owner validates each ACK.
            incoming, candidates = self.wire.post_candidates((len(ticket.valid_rows), self.first.k))
            replies = self._command(dict(op="work", intent=intent), pending)
            self.wire.activate(self.wire.forwards[self.first.index],
                               ticket.activation(self.first.engine), payload, pending)
            self.trace("forward_posted", step=ticket.step, microbatch=ticket.microbatch,
                       reserved_replies=len(replies),
                       reserved_reply_bytes=sum(buf.numel() for _,buf in replies),
                       reserved_return_bytes=sum(t.numel() * t.element_size() for t in candidates))
        else:
            for stage in self.stages[1:]:
                _, remote_cache = stage.reconstruct(intent)
                payload = stage.compute(ticket, remote_cache, deadline, activation=payload)
            candidates = payload
        self.pending.append(_Flight(ticket, pending, replies, deadline, candidates, incoming))
        self.next_microbatch += 1
        self.trace("inflight", step=ticket.step, microbatch=ticket.microbatch,
                   count=len(self.pending), capacity=self.max_inflight)
        self.trace.point("posted", ticket)

    def collect(self):
        if self.before_collect is not None:
            self.before_collect()
        if self.pending:
            self.trace.point("before_collect", self.pending[-1].ticket)
        results = []
        for flight in self.pending:
            ticket, deadline = flight.ticket, flight.deadline
            values, indices = flight.candidates
            if self.wire is not None:
                for rank, ack in self._responses(flight.replies, deadline):
                    final = rank == self.topology[-1].rank
                    _same(ack, ticket.reply(final, self.first.k), "stage completion")
                    self.trace("ack", microbatch=ticket.microbatch, source_rank=rank, reply=ack)
                self.wire.finish(flight.incoming, deadline)
                self.wire.finish(flight.pending, deadline)
                self.trace("transfer_complete", microbatch=ticket.microbatch, direction="forward")
            self.first.check()
            vocab = self.plan.geometry.vocab_size
            if (not torch.isfinite(values).all().item() or (indices < 0).any().item()
                    or (indices >= vocab).any().item()
                    or values.shape != (len(ticket.valid_rows), self.first.k)
                    or indices.shape != values.shape):
                raise ValueError("PP invalid returned candidates")
            values, indices = values.to(self.device), indices.to(self.device)
            outputs = {rid: (values[i], indices[i]) for i, rid in enumerate(ticket.result_ids())}
            if monotonic() >= deadline:
                raise TimeoutError("PP result arrived after its deadline")
            self.trace("result", microbatch=ticket.microbatch, ids=ticket.result_ids(),
                       outcome="candidates" if outputs else "no_output")
            results.append((ticket, outputs))
        self.pending.clear()
        return results

    def committed(self, ticket, emitted, items):
        tokens = [emitted.get(i) for i in ticket.ids]
        delivered = [row for row, token in zip(ticket.input_end_rows, tokens) if token is not None]
        self.trace("commit", **asdict(ticket), delivered_rows=delivered, tokens=tokens,
                   cancelled=[i for i in ticket.ids if i not in emitted])
        for item, epoch, stop, token in zip(items, ticket.epochs, ticket.lengths_after(), tokens):
            if token is not None:
                self.trace("token", id=item.request_id, epoch=epoch, position=stop - 1,
                           token=token, next_input=item.pending_token, microbatch=ticket.microbatch)
        self.trace("last_consume", microbatch=ticket.microbatch, source="candidates")

    def close(self):
        if self.closed:
            return
        if self.active or self.admitting:
            raise RuntimeError("PP scheduler still owns admissions")
        self._control("drain")
        self.closed = True


class _ForwardQueue:
    """Own forwarded activations through send completion and ordered acknowledgements.

    Only this rank's compute owner posts activations. A single completion
    worker may wait for the downstream receiver while that owner computes
    more independent work. Release and drain must join it first.
    """
    def __init__(self, stage, wire, ack):
        self.stage, self.wire, self.ack = stage, wire, ack
        self.capacity = stage.limits["max_inflight"]
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="pp-forward")
        self.owned = deque()

    def _retire(self, ticket, pending, deadline):
        self.wire.finish(pending, deadline)
        self.stage.trace("transfer_complete", microbatch=ticket.microbatch, direction="forward")
        self.stage.trace.point("before_return", ticket)
        self.wire.send(self.ack, ticket.reply(False, self.stage.k), pending)
        self.wire.finish(pending, deadline)
        self.stage.trace("transfer_complete", microbatch=ticket.microbatch, direction="reply")

    def reap(self, *, drain=False):
        while self.owned:
            future, deadline = self.owned[0]
            if not drain and len(self.owned)<self.capacity and not future.done():
                return
            future.result(timeout=max(0,deadline-monotonic()))
            self.owned.popleft()

    def submit(self, ticket, pending, deadline):
        if len(self.owned)>=self.capacity:
            raise RuntimeError("PP forward queue overflow")
        self.stage.trace("middle_forward_posted", microbatch=ticket.microbatch,
                         count=len(self.owned)+1, capacity=self.capacity)
        self.owned.append((self.pool.submit(self._retire, ticket, pending, deadline),deadline))

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)


def serve_window_stage(stage, wire, *, idle_timeout):
    """Each worker consumes exactly one control and one predecessor activation per work item."""
    index = stage.index
    if index != wire.rank or stage.topology != wire.topology or index == stage.topology[0].rank:
        raise ValueError("worker is not bound to this topology")
    control = next(e for e in wire.controls if e.target_rank == index)
    ack = next(e for e in wire.acks if e.source_rank == index)
    incoming = next(e for e in wire.forwards if e.target_rank == index)
    outgoing = next((e for e in wire.forwards if e.source_rank == index), None)
    if stage.final != (outgoing is None):
        raise ValueError("PP successor and result path disagree")
    queue = None if stage.final else _ForwardQueue(stage, wire, ack)
    try:
        _serve_stage(stage, wire, control, ack, incoming, outgoing, queue, idle_timeout)
    finally:
        if queue is not None:
            queue.close()


def _serve_stage(stage, wire, control, ack, incoming, outgoing, queue, idle_timeout):
    while True:
        command = wire.receive(control, monotonic() + idle_timeout)
        stage.check()
        deadline = monotonic() + wire.timeout
        pending = Pending()
        op = command["op"]
        if queue is not None:
            queue.reap(drain=op!="work" or command["intent"]["step"]!=stage.last_step)
        if op != "work":
            leases = tuple(Admission(**values) for values in command["leases"])
            _same(command, dict(op=op, leases=[asdict(x) for x in leases], step=stage.last_step,
                                next_microbatch=stage.last_microbatch + 1), "control step")
            if op == "install" and leases:
                stage.install(leases)
            elif op == "release" and leases:
                stage.release(leases, wire.timeout)
            elif op == "drain" and not leases:
                stage.drain(wire.timeout)
            else:
                raise ValueError("invalid PP worker control")
            wire.send(ack, dict(completed=fingerprint(command)), pending)
            wire.finish(pending, deadline)
            if op == "drain":
                return
            continue

        ticket, cache = stage.reconstruct(command["intent"])
        _same(command, dict(op="work", intent=ticket.intent()), "work envelope")
        binding = ticket.activation(stage.engine)
        activation = wire.activation(incoming, binding, binding["shape"], stage.kv.dtype, deadline)
        stage.trace("transfer_complete", microbatch=ticket.microbatch, direction="recv")
        payload = stage.compute(ticket, cache, deadline, activation=activation)
        del activation
        if outgoing is not None:
            wire.activate(outgoing, binding, payload, pending)
            queue.submit(ticket, pending, deadline)
            del payload
            continue
        stage.trace.point("before_return", ticket)
        wire.send(ack, ticket.reply(stage.final, stage.k), pending)
        if stage.final:
            wire.candidates(payload, pending)
            stage.trace("return_posted", microbatch=ticket.microbatch)
            stage.trace.point("return_posted", ticket)
        wire.finish(pending, deadline)
        stage.trace("transfer_complete", microbatch=ticket.microbatch, direction="reply")
        del payload
