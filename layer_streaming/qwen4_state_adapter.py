"""Qwen4 CPU text research adapter. No CUDA, paged-copy, or packing claims."""
from dataclasses import dataclass
from types import MappingProxyType, SimpleNamespace

import torch

from .batch_schedule import BatchSchedule, BatchScheduleCapability
from .qwen4_text_cpu import _compute, _config
from .qwen4_text_weights import Qwen4TextTensorStore, qwen4_text_weight_specs
from .benchmarking import comparison_fingerprint
from .state_resources import BudgetGroup, StateCoordinator, StateSpec


def qwen4_cpu_persistent_specs(config_dict, *, dtype, page_size):
    """Maximum persistent + staged state for one request; workspace is a declared
    allowance, not a measured/certified bound on ATen or checkpoint allocations.
    paged_kv counts logical token pages only. CPU backing is contiguous (bytes).
    """
    c = _config(config_dict)
    if dtype not in (torch.float32, torch.bfloat16):
        raise ValueError("unsupported diagnostic dtype")
    b = 2 if dtype == torch.bfloat16 else 4
    lin = c["layer_types"].count("linear_attention")
    qsa = len(c["layer_types"]) - lin
    ple = len(c["ple_layer_ids"])
    hk, dk = c["linear_num_key_heads"], c["linear_key_head_dim"]
    hv, dv = c["linear_num_value_heads"], c["linear_value_head_dim"]
    n, g, di = c["ngram_size"], c["indexer_compress_ratio"], c["indexer_head_dim"]
    # _compute stages the whole new state before publishing; provision two copies.
    return (
        StateSpec("paged_kv", per_unit=qsa, unit_tokens=page_size, unit="pages"),
        StateSpec("kv_backing", per_unit=2*qsa*2*c["num_key_value_heads"]*c["head_dim"]*b),
        StateSpec("delta_recurrent", fixed=2*lin*hv*dk*dv*4),
        StateSpec("conv_history", fixed=2*lin*(c["linear_conv_kernel_dim"]-1)*(2*hk*dk+hv*dv)*b),
        StateSpec("sparse_index", per_unit=2*qsa*di*b, unit_tokens=g),
        StateSpec("tail", fixed=2*qsa*(g-1)*di*b),
        StateSpec("ngram_history", fixed=2*ple*(n-1)*8),
        StateSpec("ple_conv", fixed=2*ple*(c["ple_conv_kernel_size"]-1)*n*c["hc_count"]*c["hidden_size"]*b),
    )


def qwen4_cpu_state_specs(config_dict, *, dtype, page_size, workspace_bytes):
    if type(workspace_bytes) is not int or workspace_bytes <= 0:
        raise ValueError("supply a positive workspace allowance")
    return qwen4_cpu_persistent_specs(config_dict, dtype=dtype, page_size=page_size) + (
        StateSpec("workspace", fixed=workspace_bytes),
    )


@dataclass(frozen=True)
class _RequestState:
    owner: object
    lease: object

    @property
    def sequence_length(self):
        return self.owner.position(self.lease)



class Qwen4ResearchCPU:
    """One verified interface to the existing CPU math; never selected by default."""
    state_layout_abi = 1

    def __init__(self, config, weights, *, dtype, capacity, workspace_bytes, state_host_bytes, page_size=16, top_k=1):
        self._c = _config(config)
        if type(weights) is Qwen4TextTensorStore:
            if not weights._active or _config(weights.config) != self._c:
                raise ValueError("expected an open, geometry-matched checkpoint store")
            self._w = weights
            self._store_open = weights._stack
        else:
            # Only bounded, in-process fixtures may use a tensor dictionary.
            # Copy them to prevent external mutation, never duplicate a checkpoint.
            if type(weights) is not dict or len(weights) > 4096:
                raise ValueError("use the lazy Qwen4 checkpoint store for real weights")
            specs = qwen4_text_weight_specs(config)
            if set(specs) != set(weights):
                raise ValueError("wrong research fixture inventory")
            byte_count = 0
            for key,(shape,dtype_name) in specs.items():
                t = weights[key]
                if (type(t) is not torch.Tensor or t.device.type != "cpu"
                        or t.dtype != getattr(torch, dtype_name) or tuple(t.shape) != tuple(shape)):
                    raise ValueError("wrong research fixture tensor: " + key)
                byte_count += t.numel() * t.element_size()
            if byte_count > 16*1024**2:
                raise ValueError("research fixture too large; use the lazy Qwen4 checkpoint store")
            self._w = MappingProxyType({k:v.detach().clone() for k,v in weights.items()})
        self._dtype = dtype
        self.coordinator = StateCoordinator(qwen4_cpu_state_specs(config, dtype=dtype,
            page_size=page_size, workspace_bytes=workspace_bytes), capacity,
            groups=(BudgetGroup("cpu_state_and_declared_workspace",
                                tuple(k for k in capacity if k != "paged_kv"), state_host_bytes),))
        self.device = torch.device("cpu")
        self.config = SimpleNamespace(vocab_size=self._c["vocab_size"],
                                      max_position_embeddings=min(128, self._c["max_position_embeddings"]))
        if type(top_k) is not int or not 1 <= top_k <= self.config.vocab_size:
            raise ValueError("invalid research sampling top-k")
        self.top_k = top_k
        self._closed = False
        self._claimed = False
        self._binding = (self.coordinator, self.coordinator.specs, self.coordinator.capacity,
                         self.coordinator.groups, self._w, self._dtype, self.device, self.top_k,
                         self.config.vocab_size, self.config.max_position_embeddings, comparison_fingerprint(self._c))

    def check_contract(self):
        live = (self.coordinator, self.coordinator.specs, self.coordinator.capacity,
                self.coordinator.groups, self._w, self._dtype, self.device, self.top_k,
                self.config.vocab_size, self.config.max_position_embeddings, comparison_fingerprint(self._c))
        if (self._closed or any(actual is not expected for actual,expected in zip(live[:5],self._binding[:5]))
                or live[5:] != self._binding[5:]):
            raise ValueError("hybrid runtime geometry, budget, or weight binding changed")
        if type(self._w) is Qwen4TextTensorStore and (
                not self._w._active or self._w._stack is not self._store_open or _config(self._w.config) != self._c):
            raise ValueError("hybrid checkpoint store changed or closed")

    def build_schedule(self, kv, executor, runtime, *, max_queued, max_active, max_batch_size,
                       prefill_chunk_tokens, max_context_tokens, binding):
        self.check_contract()
        if self._claimed:
            raise ValueError('hybrid backend already belongs to a scheduler')
        if (kv is not None or executor is not self or runtime is not self or binding is not None
                or type(self) is not Qwen4ResearchCPU or self._closed
                or type(max_active) is not int or max_active != 1
                or type(max_batch_size) is not int or max_batch_size != 1):
            raise ValueError("research CPU backend requires its bound B1 executor; no KV override")
        if any(type(n) is not int or n < 1 for n in (max_queued, prefill_chunk_tokens)):
            raise ValueError("invalid research queue controls")
        ceiling = self.config.max_position_embeddings
        if max_context_tokens is None:
            max_context_tokens = ceiling
        if type(max_context_tokens) is not int or not 2 <= max_context_tokens <= ceiling:
            raise ValueError("research context exceeds CPU diagnostic contract")
        self._claimed = True
        return BatchSchedule(BatchScheduleCapability(), max_queued, 1, 1,
                             prefill_chunk_tokens, max_context_tokens, prefill_chunk_tokens, 1)

    def create_request(self, limit, request_id):
        lease = self.coordinator.reserve(request_id, limit)
        try:
            return _RequestState(self.coordinator, lease)
        except BaseException:
            self.coordinator.release(lease)
            raise

    def quiesce(self):
        # All accepted work returns CPU tensors synchronously. No GPU event is synthesized.
        if self.coordinator.snapshot()["quarantined"]:
            raise RuntimeError("unproven hybrid completion")

    def verify_request(self, state, request_id):
        if (type(state) is not _RequestState or state.owner is not self.coordinator
                or type(request_id) is not int or state.lease.request_id != request_id):
            raise ValueError("hybrid request ownership mismatch")
        self.coordinator.position(state.lease)  # also rejects stale/forged generation

    def release(self, state):
        self.coordinator.release(state.lease)

    @torch.inference_mode()
    def run_hybrid_work_item(self, chosen, tokens, positions):
        if self._closed or len(chosen) != 1 or len(tokens) != 1 or len(positions) != 1:
            raise ValueError("unqualified hybrid batch width")
        item = chosen[0]
        self.check_contract()
        self.verify_request(item.state, item.request_id)
        pos = item.state.sequence_length
        if tuple(positions[0]) != tuple(range(pos, pos + len(tokens[0]))):
            raise ValueError("noncontiguous hybrid positions")
        tx, old = self.coordinator.begin(item.state.lease, pos, len(tokens[0]))
        try:
            ids = torch.tensor([tokens[0]], dtype=torch.long, device="cpu")
            logits, payload = _compute(ids, self._c, self._w, old or {}, pos, self._dtype)
            result = logits[0,-1].topk(self.top_k)
        except BaseException:
            self.coordinator.abort_staged(tx)
            raise
        self.coordinator.publish(tx, payload, wait=self.quiesce)
        return {item.request_id: result}

    def close(self):
        if self.coordinator.snapshot()["owners"]:
            raise RuntimeError("live hybrid state at close")
        self._closed = True
        self._binding = ()
        self._store_open = None
        self._w = None
