"""Stable public adapters over the batch-first PagedKVRuntime API."""

import torch

from .types import host_index


def _check_kv_groups(runtime, groups):
    """A count supplied by the executor must match the validated GQA geometry."""
    if host_index(groups, "kv_groups") != runtime.num_query_heads // runtime.num_kv_heads:
        raise ValueError("executor KV group count does not match runtime")


def _legacy_phase(runtime, starts, lengths):
    """Only backends without a scheduled phase contract may infer from shapes."""
    require_phase = getattr(getattr(runtime, "dispatcher", None), "require_phase", None)
    if callable(require_phase):
        require_phase(None)
    return ("prefill" if any(p == 0 or q > 1 for p, q in zip(starts, lengths))
            else "decode")


class _ScheduledKVStep:
    """Keep one scheduled append and its reads tied to the same live history."""

    def __init__(self, meta, states):
        from ..batch_schedule import WorkItemMeta
        if type(meta) is not WorkItemMeta:
            raise ValueError("scheduled work item requires exact typed metadata")
        meta.check_live(states)
        self.meta = meta
        self.states = tuple(states)
        self.layer = None
        self._positions = None
        self._positions_version = None
        self._cpu_positions = None
        self._save()

    def _save(self):
        self.snapshot = tuple(
            (s.sequence_length, getattr(s, "version", None), s.pending_append,
             frozenset(s.pending_append.completed_layers) if s.pending_append is not None else None)
            for s in self.states
        )

    def check(self, meta, states):
        if meta is not self.meta or len(states) != len(self.states):
            raise ValueError("missing or replaced scheduled work item")
        meta.check_owners(states)
        for state, original, (length, version, tx, layers) in zip(states, self.states, self.snapshot):
            if (state is not original or state.sequence_length != length
                    or getattr(state, "version", None) != version or state.pending_append is not tx
                    or (tx is not None and tx.completed_layers != layers)):
                raise ValueError("stale work item: KV history or pending transaction changed")

    def _modified(self):
        # Host aliases (e.g. numpy views) can mutate a CPU tensor without
        # advancing its PyTorch version. Never synchronize a device tensor here.
        return (self._positions._version != self._positions_version
                or (self._cpu_positions is not None and not torch.equal(self._positions, self._cpu_positions)))

    def check_before_append(self, device):
        if self._positions is None:
            if device.type != "cpu":
                raise ValueError("bind scheduled device positions before KV append")
        elif self._positions.device != device or self._modified():
            raise ValueError("packed positions modified before KV append or wrong device")

    def check_positions(self, positions, device):
        if (not isinstance(positions, torch.Tensor) or positions.dtype != torch.long
                or positions.device != device or positions.shape != (1, sum(self.meta.query_lengths))):
            raise ValueError("invalid scheduled packed positions")
        if self._positions is not None:
            if positions is not self._positions or self._modified():
                raise ValueError("packed positions replaced or modified after scheduler binding")
        elif device.type == "cpu":
            # Low-level CPU callers may supply positions without a scheduler tensor.
            self.meta.check_positions(tuple(row.tolist() for row in positions[0].split(self.meta.query_lengths)))
        else:
            raise ValueError("unbound device positions")

    def positions(self, device, supplied=None):
        """One canonical position tensor for all layers. Never read device values back."""
        device = torch.device(device)
        if supplied is not None:
            self.check_positions(supplied, device)
        if self._positions is None:
            # A regular Long tensor keeps its version counter inside inference_mode.
            with torch.inference_mode(False):
                starts, ends = self.meta.starts, self.meta.sequence_lengths
                if len(starts) == 1:
                    self._positions = torch.arange(starts[0], ends[0], dtype=torch.long,
                                                   device=device).unsqueeze(0)
                else:
                    flat = [i for a, b in zip(starts, ends) for i in range(a, b)]
                    self._positions = torch.tensor([flat], dtype=torch.long, device=device)
            self._positions_version = self._positions._version
            if device.type == "cpu":
                self._cpu_positions = self._positions.clone()
        self.check_before_append(device)
        return self._positions

    def appended(self, layer):
        # The final layer legitimately increments version and clears the transaction.
        self._save()
        self.layer = layer

    def check_read(self, meta, states, layer):
        self.check(meta, states)
        if self.layer is None or self.layer != layer:
            raise ValueError("scheduled work item has no matching layer write")


class RequestKVCacheV1:
    """Single-request executor adapter over the batch-first runtime ABI."""

    supports_query_readiness = True

    def __init__(self, runtime, state):
        self.runtime = runtime
        self.state = state
        self.manager = runtime
        self._pending_phase = None
        self.work_item_meta = None
        self._step = None
        self._session_phase = None

    def scheduled_step(self):
        if self._step is None or self._step.meta is not self.work_item_meta:
            self._step = _ScheduledKVStep(self.work_item_meta, (self.state,))
        self._step.check(self.work_item_meta, (self.state,))
        return self._step

    def create_work_positions(self, device):
        return self.scheduled_step().positions(device)

    @property
    def max_length(self):
        return self.state.block_table.max_length

    @property
    def nbytes(self):
        return self.runtime.store.nbytes

    @property
    def policy(self):
        return self.runtime.policy

    def sequence_length(self):
        return self.state.sequence_length

    def append_only(self, layer_index, key, value):
        token_count = int(key.shape[2])
        pending = self.state.pending_append
        past = self.state.sequence_length if pending is None else pending.start
        if self.work_item_meta is not None:
            if self._session_phase is not None and self.work_item_meta.phase != self._session_phase:
                raise ValueError("session and scheduled KV phase disagree")
            self.scheduled_step().check_before_append(key.device)
            if self.work_item_meta.starts != (past,) or self.work_item_meta.query_lengths != (token_count,):
                raise ValueError("single request changed before phased KV append")
            self._pending_phase = self.work_item_meta.phase
        else:
            if self._step is not None and pending is not None:
                raise ValueError("scheduled work item removed during KV append")
            self._step = None
            # Unplanned sessions also know their phase. Only the old raw
            # adapter has to infer it from the query shape.
            self._pending_phase = self._session_phase
            if self._pending_phase is None:
                self._pending_phase = _legacy_phase(self.runtime, (past,), (token_count,))
        result = self.runtime.append(
            (self.state,),
            layer_index,
            key,
            value,
            (token_count,),
        )[0]
        if self._step is not None:
            self._step.appended(layer_index)
        return result

    def attend(self, layer_index, query, kv_groups=1, position_ids=None,
               query_ready=None, causal_window=None):
        _check_kv_groups(self.runtime, kv_groups)
        token_count = int(query.shape[2])
        positions = None
        meta = self.work_item_meta
        if meta is not None or self._step is not None:
            if self._step is None:
                raise ValueError("missing scheduled KV append")
            self._step.check_read(meta, (self.state,), layer_index)
            if meta.query_lengths != (token_count,) or self._pending_phase != meta.phase:
                raise ValueError("single-request scheduled phase or query length changed")
            self._step.check_positions(position_ids, query.device)
        if position_ids is not None:
            positions = (position_ids.detach().reshape(-1),)
        result = self.runtime.attend(
            (self.state,),
            layer_index,
            query,
            (token_count,),
            query_positions=positions,
            causal=True,
            phase=self._pending_phase,
            query_ready=query_ready,
            causal_window=causal_window,
        )
        return result.output.transpose(0, 1).unsqueeze(0)

    def clear(self):
        self.runtime.reset(self.state)
        self._step = self.work_item_meta = None

    def close(self):
        self.runtime.release(self.state)
        self._step = self.work_item_meta = None

    def profile_stats(self):
        return self.runtime.profile_stats()


class FixedBatchKVCache:
    """Equal-length request adapter for one shared Transformer work item."""

    supports_query_readiness = True

    def __init__(self, runtime, states):
        self.runtime = runtime
        self.states = tuple(states)
        if not self.states or len({state.request_id for state in self.states}) != len(self.states):
            raise ValueError("fixed batch requires distinct requests")
        self._pending_phase = None

    def sequence_length(self):
        lengths = {state.sequence_length for state in self.states}
        if len(lengths) != 1:
            raise ValueError("fixed batch requests have different sequence lengths")
        return lengths.pop()

    @staticmethod
    def _flatten(tensor, batch_size, heads):
        if tensor.ndim != 4 or tensor.shape[0] != batch_size or tensor.shape[1] != heads:
            raise ValueError("fixed batch tensor must be [batch, head, token, dim]")
        return tensor.permute(0, 2, 1, 3).reshape(-1, heads, tensor.shape[-1])

    def append_only(self, layer_index, key, value):
        batch_size = len(self.states)
        token_count = int(key.shape[2])
        past = self.sequence_length()
        if self.states[0].pending_append is not None:
            past = self.states[0].pending_append.start
        self._pending_phase = _legacy_phase(self.runtime, (past,), (token_count,))
        lengths = (token_count,) * batch_size
        return self.runtime.append(
            self.states, layer_index,
            self._flatten(key, batch_size, self.runtime.num_kv_heads),
            self._flatten(value, batch_size, self.runtime.num_kv_heads),
            lengths,
        )

    def attend(self, layer_index, query, kv_groups=1, position_ids=None,
               query_ready=None, causal_window=None):
        _check_kv_groups(self.runtime, kv_groups)
        if query_ready is not None and query.device.type == "cuda":
            from .ready import order_query_readiness
            order_query_readiness(
                query_ready, query, torch.cuda.current_stream(query.device))
        batch_size = len(self.states)
        token_count = int(query.shape[2])
        positions = None
        if position_ids is not None:
            if tuple(position_ids.shape) != (batch_size, token_count):
                raise ValueError("fixed batch positions must be [batch, token]")
            positions = tuple(position_ids[index] for index in range(batch_size))
        result = self.runtime.attend(
            self.states, layer_index,
            self._flatten(query, batch_size, self.runtime.num_query_heads),
            (token_count,) * batch_size,
            query_positions=positions, causal=True, phase=self._pending_phase,
            causal_window=causal_window,
        )
        return result.output.reshape(
            batch_size, token_count, self.runtime.num_query_heads, self.runtime.head_dim
        ).permute(0, 2, 1, 3).contiguous()

    def clear(self):
        for state in self.states:
            self.runtime.reset(state)

    def close(self):
        for state in self.states:
            self.runtime.release(state)
