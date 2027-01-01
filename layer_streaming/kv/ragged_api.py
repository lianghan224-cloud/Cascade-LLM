"""Packed KV adapter: scheduled phase and row ownership, or explicit legacy replay."""

import torch

from .api import _ScheduledKVStep, _check_kv_groups, _legacy_phase
from .batch_state import snapshot_host_lengths


def is_ragged_adapter(cache):
    """Only the actual packed ABI or the exact, checked rank-local translator."""
    if isinstance(cache, RaggedBatchKVCache):
        return True
    from ..parallel_topology import LocalLayerKVCache
    return type(cache) is LocalLayerKVCache and type(cache.cache) is RaggedBatchKVCache


class RaggedBatchKVCache:
    """Map one packed [1, head, total_token, dim] work item to KV requests."""

    supports_query_readiness = True

    def __init__(self, runtime, states):
        self.runtime = runtime
        self.states = tuple(states)
        if not self.states or len({state.request_id for state in self.states}) != len(self.states):
            raise ValueError("ragged batch requires distinct requests")
        self.query_lengths = None
        self._phase = None
        self.work_item_meta = None
        self.prompt_lengths = None
        self.output_request_indices = None
        self._bound_item = None
        self._step = None
        self._legacy_shape_phase = False

    @classmethod
    def legacy(cls, runtime, states):
        """Explicit legacy mixed-work adapter without per-row phase metadata."""
        obj = cls(runtime, states)
        obj._legacy_shape_phase = True
        return obj

    def set_work_item(self, query_lengths):
        lengths = snapshot_host_lengths(query_lengths)
        if len(lengths) != len(self.states) or any(length <= 0 for length in lengths):
            raise ValueError("ragged query lengths must be positive per request")
        step = None
        if self.work_item_meta is not None:
            step = _ScheduledKVStep(self.work_item_meta, self.states)
            if self.work_item_meta.query_lengths != lengths:
                raise ValueError("packed lengths differ from scheduled work item")
        self._step = step
        self._bound_item = self.work_item_meta
        self._phase = None
        self.query_lengths = lengths
        return self

    def check_partition(self):
        """The same packed row order must survive the final layer commit."""
        meta = self.work_item_meta
        if meta is not self._bound_item:
            raise ValueError("missing or replaced scheduled work item")
        if meta is not None:
            if self.query_lengths != meta.query_lengths:
                raise ValueError("packed lengths differ from scheduled work item")
            meta.check_owners(self.states)

    def scheduled_step(self):
        self.check_partition()
        if self._step is None:
            raise ValueError("missing scheduled work item")
        self._step.check(self.work_item_meta, self.states)
        return self._step

    def create_work_positions(self, device):
        return self.scheduled_step().positions(device)

    def sequence_length(self):
        # The executor receives explicit packed positions for every work item.
        return max(state.sequence_length for state in self.states)

    def _flatten(self, tensor, heads, *, preserve_stride=False):
        total = sum(self.query_lengths)
        if tuple(tensor.shape) != (1, heads, total, self.runtime.head_dim):
            raise ValueError("packed tensor shape does not match ragged lengths")
        flat = tensor.squeeze(0).transpose(0, 1)
        return flat if preserve_stride else flat.contiguous()

    def append_only(self, layer_index, key, value, *, _rotary=None):
        if self.query_lengths is None:
            raise RuntimeError("set_work_item is required before ragged append")
        starts = tuple(
            state.pending_append.start
            if state.pending_append is not None else state.sequence_length
            for state in self.states
        )
        if self.work_item_meta is not None:
            self.scheduled_step().check_before_append(key.device)
            if starts != self.work_item_meta.starts:
                raise ValueError("scheduled request lengths differ before KV append")
            self._phase = self.work_item_meta.phase
        elif self._legacy_shape_phase and self._step is None:
            self._phase = _legacy_phase(self.runtime, starts, self.query_lengths)
        else:
            raise ValueError("missing scheduled work item before ragged append")
        result = self.runtime.append(
            self.states, layer_index,
            self._flatten(key, self.runtime.num_kv_heads, preserve_stride=_rotary is not None),
            self._flatten(value, self.runtime.num_kv_heads, preserve_stride=_rotary is not None),
            self.query_lengths,
            **({"_rotary": _rotary} if _rotary is not None else {}),
        )

        if self._step is not None:
            self._step.appended(layer_index)
        return result

    def attend(self, layer_index, query, kv_groups=1, position_ids=None,
               query_ready=None, causal_window=None):
        self.check_partition()
        if not self._legacy_shape_phase or self._step is not None:
            if self.work_item_meta is None or self._phase != self.work_item_meta.phase:
                raise ValueError("missing or inconsistent scheduled work item before ragged attention")
            self._step.check_read(self.work_item_meta, self.states, layer_index)
        _check_kv_groups(self.runtime, kv_groups)
        if query_ready is not None and query.device.type == "cuda":
            from .ready import order_query_readiness
            order_query_readiness(
                query_ready, query, torch.cuda.current_stream(query.device))
        if self.query_lengths is None:
            raise RuntimeError("set_work_item is required before ragged attention")
        if not isinstance(position_ids, torch.Tensor) or tuple(position_ids.shape) != (1, sum(self.query_lengths)):
            raise ValueError("ragged attention requires explicit packed positions")
        if self._step is not None:
            self._step.check_positions(position_ids, query.device)
        positions = position_ids.reshape(-1).split(self.query_lengths)
        result = self.runtime.attend(
            self.states, layer_index,
            self._flatten(query, self.runtime.num_query_heads),
            self.query_lengths,
            query_positions=positions, causal=True, phase=self._phase,
            causal_window=causal_window,
            **({"prompt_lengths": self.prompt_lengths}
               if self.prompt_lengths is not None and query.device.type == "cpu" else {}),
        )
        return result.output.transpose(0, 1).unsqueeze(0)

    def clear(self):
        for state in self.states:
            self.runtime.reset(state)

    def close(self):
        for state in self.states:
            self.runtime.release(state)
