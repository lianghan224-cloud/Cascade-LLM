"""Stable public adapters over the batch-first PagedKVRuntime API."""

import torch


class RequestKVCacheV1:
    """Single-request executor adapter over the batch-first runtime ABI."""

    supports_query_readiness = True

    def __init__(self, runtime, state):
        self.runtime = runtime
        self.state = state
        self.manager = runtime
        self._pending_phase = None
        self.work_item_meta = None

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
            self.work_item_meta.check_owners((self.state,))
            if self.work_item_meta.starts != (past,) or self.work_item_meta.query_lengths != (token_count,):
                raise ValueError("single request changed before phased KV append")
            self._pending_phase = self.work_item_meta.phase
        else:
            self._pending_phase = "prefill" if past == 0 or token_count > 1 else "decode"
        return self.runtime.append(
            (self.state,),
            layer_index,
            key,
            value,
            (token_count,),
        )[0]

    def attend(self, layer_index, query, kv_groups=1, position_ids=None,
               query_ready=None):
        groups = self.runtime.num_query_heads // self.runtime.num_kv_heads
        if int(kv_groups) != groups:
            raise ValueError("executor KV group count does not match runtime")
        token_count = int(query.shape[2])
        positions = None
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
        )
        return result.output.transpose(0, 1).unsqueeze(0)

    def clear(self):
        self.runtime.reset(self.state)

    def close(self):
        self.runtime.release(self.state)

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
        self._pending_phase = "prefill" if past == 0 or token_count > 1 else "decode"
        lengths = (token_count,) * batch_size
        return self.runtime.append(
            self.states, layer_index,
            self._flatten(key, batch_size, self.runtime.num_kv_heads),
            self._flatten(value, batch_size, self.runtime.num_kv_heads),
            lengths,
        )

    def attend(self, layer_index, query, kv_groups=1, position_ids=None,
               query_ready=None):
        if query_ready is not None and query.device.type == "cuda":
            from .ready import order_query_readiness
            order_query_readiness(
                query_ready, query, torch.cuda.current_stream(query.device))
        batch_size = len(self.states)
        if int(kv_groups) != self.runtime.num_query_heads // self.runtime.num_kv_heads:
            raise ValueError("executor KV group count does not match runtime")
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
