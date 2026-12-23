"""Packed KV adapter: scheduled phase and row ownership, or explicit legacy replay."""

import torch

from .batch_state import snapshot_host_lengths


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
        self._bound_item = None
        self._appended_layer = None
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
        if self.work_item_meta is not None:
            from ..batch_schedule import WorkItemMeta
            if type(self.work_item_meta) is not WorkItemMeta:
                raise ValueError("scheduled work item requires exact typed metadata")
            self.work_item_meta.check_live(self.states)
            if self.work_item_meta.query_lengths != lengths:
                raise ValueError("packed lengths differ from scheduled work item")
        self._bound_positions = None
        self._bound_positions_version = None
        self._bound_item = self.work_item_meta
        self._appended_layer = None
        self._phase = None
        self.query_lengths = lengths
        return self

    def create_work_positions(self, device):
        """Build from checked scheduler facts; a CUDA layer never reads positions back."""
        meta = self.work_item_meta
        if meta is None or meta is not self._bound_item:
            raise ValueError("scheduled work item is required to build positions")
        meta.check_live(self.states)
        device = torch.device(device)
        if self._bound_positions is None:
            values = [i for start, length in zip(meta.starts, meta.query_lengths)
                      for i in range(start, start + length)]
            # A normal Long tensor keeps its mutation counter even in inference_mode.
            with torch.inference_mode(False):
                self._bound_positions = torch.tensor([values], dtype=torch.long, device=device)
            self._bound_positions_version = self._bound_positions._version
        elif self._bound_positions.device != device:
            raise ValueError("scheduled packed positions cannot change device")
        return self._bound_positions

    def _check_position_tensor(self, position_ids):
        ref = self._bound_positions
        meta = self.work_item_meta
        if ref is not None:
            if position_ids is not ref or ref._version != self._bound_positions_version:
                raise ValueError("packed positions replaced or modified after scheduler binding")
        elif position_ids.device.type == "cpu" and position_ids.dtype == torch.long:
            # CPU low-level calls may provide an independent host tensor, not GPU data.
            flat = position_ids.reshape(-1).tolist()
            ends = [0]
            for n in meta.query_lengths:
                ends.append(ends[-1] + n)
            meta.check_positions(tuple(flat[a:b] for a,b in zip(ends,ends[1:])))
        else:
            raise ValueError("unbound device positions are not evidence of scheduler positions")

    def sequence_length(self):
        # The executor receives explicit packed positions for every work item.
        return max(state.sequence_length for state in self.states)

    def _flatten(self, tensor, heads):
        total = sum(self.query_lengths)
        if tuple(tensor.shape) != (1, heads, total, self.runtime.head_dim):
            raise ValueError("packed tensor shape does not match ragged lengths")
        return tensor.squeeze(0).transpose(0, 1).contiguous()

    def append_only(self, layer_index, key, value):
        if self.query_lengths is None:
            raise RuntimeError("set_work_item is required before ragged append")
        if not self._legacy_shape_phase and (self.work_item_meta is None or self.work_item_meta is not self._bound_item):
            raise ValueError("missing or replaced scheduled work item before ragged append")
        if not self._legacy_shape_phase:
            ref = self._bound_positions
            if key.device.type != "cpu" and ref is None:
                raise ValueError("bind canonical work positions before device append")
            if ref is not None and ref._version != self._bound_positions_version:
                raise ValueError("packed positions modified before KV append")
        self._appended_layer = None
        starts = tuple(
            state.pending_append.start
            if state.pending_append is not None else state.sequence_length
            for state in self.states
        )
        if self.work_item_meta is not None:
            self.work_item_meta.check_owners(self.states)
            if starts != self.work_item_meta.starts or self.query_lengths != self.work_item_meta.query_lengths:
                raise ValueError("scheduled request lengths differ before KV append")
            self._phase = self.work_item_meta.phase
        elif self._legacy_shape_phase:
            self._phase = (
                "prefill"
                if any(start == 0 or length > 1 for start, length in zip(starts, self.query_lengths))
                else "decode"
            )
        else:
            raise ValueError("missing scheduled work item before ragged append")
        result = self.runtime.append(
            self.states, layer_index,
            self._flatten(key, self.runtime.num_kv_heads),
            self._flatten(value, self.runtime.num_kv_heads),
            self.query_lengths,
        )

        self._appended_layer = layer_index
        return result

    def attend(self, layer_index, query, kv_groups=1, position_ids=None,
               query_ready=None):
        if not self._legacy_shape_phase:
            if (self.work_item_meta is None or self.work_item_meta is not self._bound_item
                    or self._phase != self.work_item_meta.phase or layer_index != self._appended_layer):
                raise ValueError("missing or inconsistent scheduled work item before ragged attention")
            self.work_item_meta.check_owners(self.states)
        if query_ready is not None and query.device.type == "cuda":
            from .ready import order_query_readiness
            order_query_readiness(
                query_ready, query, torch.cuda.current_stream(query.device))
        if self.query_lengths is None:
            raise RuntimeError("set_work_item is required before ragged attention")
        if int(kv_groups) != self.runtime.num_query_heads // self.runtime.num_kv_heads:
            raise ValueError("executor KV group count does not match runtime")
        if position_ids is None or tuple(position_ids.shape) != (1, sum(self.query_lengths)):
            raise ValueError("ragged attention requires explicit packed positions")
        if not self._legacy_shape_phase:
            if position_ids.device != query.device:
                raise ValueError("packed positions and query devices differ")
            self._check_position_tensor(position_ids)
        positions = position_ids.reshape(-1).split(self.query_lengths)
        result = self.runtime.attend(
            self.states, layer_index,
            self._flatten(query, self.runtime.num_query_heads),
            self.query_lengths,
            query_positions=positions, causal=True, phase=self._phase,
        )
        return result.output.transpose(0, 1).unsqueeze(0)

    def clear(self):
        for state in self.states:
            self.runtime.reset(state)

    def close(self):
        for state in self.states:
            self.runtime.release(state)
