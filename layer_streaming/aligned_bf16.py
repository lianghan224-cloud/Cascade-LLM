"""Explicit, request-shape-stable Llama 3.1 BF16 path for the streaming engine.

Only primitive CUDA operators and a rotary table come from the pinned operator
package. Weights, attention ownership, admission, streaming and sampling stay
inside Cascade. No vLLM model, executor, request queue or sampler is created.
"""

from importlib.metadata import version

import torch

from .attention.paged.flash2_physical import DIRECT_FA2_TARGET, TORCH_CUDA, VLLM
from .attention.paged.flash2_bf16 import Flash2PagedBF16, flash2_kernel
from .kv.api import RequestKVCacheV1
from .llama31 import Llama31DecodeExecutor


def check_plan(plan, rank, config, *, page_size, requestwise_linear, max_batch_tokens):
    if (config.model_type != "llama" or config.num_hidden_layers != 32
            or config.hidden_size != 4096 or config.intermediate_size != 14336
            or config.num_attention_heads != 32 or config.num_key_value_heads != 8
            or config.vocab_size != 128256 or config.hidden_act != "silu"
            or getattr(config, "quantization_config", None) is not None
            or not config.rope_scaling or config.rope_scaling.get("rope_type") != "llama3"):
        raise ValueError("aligned_bf16 supports only unquantized Llama 3.1 8B")
    if ((rank is not None and (rank.layer_start != 0 or rank.layer_stop != 32)) or not requestwise_linear
            or page_size != 16 or not 1 <= max_batch_tokens <= 8192):
        raise ValueError("aligned_bf16 requires a single rank, request-wise linear and 16-token pages")
    if ((rank is not None and not plan.vocab.stream_embedding) or config.tie_word_embeddings
            or any(spec.quantization is not None or spec.storage_dtype != "bfloat16"
                   or spec.compute_dtype != "bfloat16" for spec in plan.weights.values())):
        raise ValueError("aligned_bf16 requires streamed BF16 matrices, embeddings and an untied head")
    expected = [(layer, op) for layer in range(32)
                for op in ("qkv", "o_proj", "gate_up", "down_proj")]
    if [(u.layer_index, u.operation) for u in plan.units] != expected:
        raise ValueError("aligned_bf16 needs the ordered 128-unit streaming plan")
    for unit in plan.units:
        offset = 0
        for tensor in unit.tensors:
            if tensor.device_offset != offset:
                raise ValueError("aligned_bf16 requires adjacent projections")
            offset += tensor.storage_bytes


def packed_projection(weights):
    """Join adjacent raw views without allocating or retaining an extra model copy."""
    first = weights[0]
    if first.ndim != 2:
        raise ValueError("expected a matrix")
    width = first.shape[1]
    offset = first.storage_offset()
    origin = first.untyped_storage().data_ptr()
    for w in weights:
        if (w.ndim != 2 or w.shape[1] != width or w.device != first.device
                or not w.is_contiguous() or w.untyped_storage().data_ptr() != origin
                or w.dtype != torch.bfloat16 or w.storage_offset() != offset):
            raise ValueError("projections must be consecutive BF16 matrices in one transfer slot")
        offset += w.numel()
    return first.as_strided((sum(w.shape[0] for w in weights), width), (width, 1))


class AlignedLlamaBF16(Llama31DecodeExecutor):
    max_context_tokens = 16384

    def __init__(self, config, resident, **kwargs):
        if (version("vllm") != VLLM or torch.__version__ not in TORCH_CUDA
                or not DIRECT_FA2_TARGET.matches(torch.cuda.get_device_capability(resident.device))):
            raise RuntimeError("unqualified CUDA operator environment for aligned_bf16")
        super().__init__(config, resident, **kwargs)
        cache = self.kv_cache
        owner = cache.runtime if isinstance(cache, RequestKVCacheV1) else cache
        if (owner.attention_backend.name != Flash2PagedBF16.name
                or owner.dtype != torch.bfloat16 or not self.requestwise_linear):
            raise ValueError("aligned_bf16 requires BF16 dense FlashAttention2 and request-wise GEMMs")
        if torch.__version__ == "2.7.1+cu126":
            flash2_kernel()
            self.ops = torch.ops._C
            positions = torch.arange(self.max_context_tokens, device=resident.device).float()
            angles = torch.outer(positions, self.rotary.inv_freq.float())
            self.rotation_table = torch.cat((angles.cos(), angles.sin()), dim=-1).bfloat16()
            if self.vocab_runtime is not None:
                self.vocab_runtime.requestwise_projection = True
            return
        from vllm import _custom_ops
        from vllm.model_executor.layers.rotary_embedding import get_rope

        flash2_kernel()
        self.ops = _custom_ops
        with torch.device(resident.device):
            rope = get_rope(self.head_dim, rotary_dim=self.head_dim,
                            max_position=config.max_position_embeddings,
                            base=config.rope_theta, is_neox_style=True,
                            rope_scaling=config.rope_scaling, dtype=torch.bfloat16)
        self.rotation_table = rope.cos_sin_cache.to(device=resident.device, dtype=torch.bfloat16)
        self.vocab_runtime.requestwise_projection = True

    def _norm(self, x, residual, key):
        weight = self.resident[key]
        size = x.shape
        flat = x.view(-1, self.config.hidden_size)
        lengths = ((flat.shape[0],) if isinstance(self.kv_cache, RequestKVCacheV1)
                   else self.kv_cache.query_lengths)
        if not lengths or sum(lengths) != flat.shape[0]:
            raise ValueError("missing or inconsistent request boundaries for RMSNorm")
        # vLLM 0.10.1's fused kernel changes the FP32 reduction tree at
        # 256 rows. A request must not cross this threshold just because
        # another request shares its weight slot.
        parts = flat.split(lengths)
        if residual is None:
            norm = torch.empty_like(flat)
            for output, value in zip(norm.split(lengths), parts):
                self.ops.rms_norm(output, value, weight, self.config.rms_norm_eps)
            return norm.view(size), x.clone()
        # Both buffers are owned by this work item. The fused operator writes
        # the rounded residual and the normalized input in the same kernel.
        for value, skip in zip(parts, residual.view_as(flat).split(lengths)):
            self.ops.fused_add_rms_norm(value, skip, weight, self.config.rms_norm_eps)
        return x, residual

    def _rotate(self, state, query, key, value):
        del value
        q = state.layer_values["q"]
        k = state.layer_values["k"]
        ids = state.position_ids
        if (ids.dtype not in (torch.int32, torch.int64) or ids.device != q.device
                or ids.shape not in ((1, q.shape[1]), q.shape[:2])
                or k.shape[:2] != q.shape[:2]):
            raise ValueError("invalid RoPE position layout")
        limit = min(self.max_context_tokens, self.rotation_table.shape[0])
        if ((ids < 0) | (ids >= limit)).any().item():
            raise ValueError("RoPE position outside rotation table")
        positions = ids.expand(q.shape[:2]).reshape(-1).to(torch.long).contiguous()
        self.ops.rotary_embedding(positions, q.view(-1, q.shape[-1]),
                                  k.view(-1, k.shape[-1]), self.head_dim, self.rotation_table, True)
        return query, key

    def _matrix_key(self, layer_index, operation):
        if operation == "qkv":
            return f"model.layers.{layer_index}.self_attn.qkv.weight"
        return super()._matrix_key(layer_index, operation)

    def __call__(self, unit, weights, state):
        layer = unit.layer_index
        op = unit.operation
        values = state.layer_values
        prefix = f"model.layers.{layer}."

        def project(x, *operations):
            matrices = [weights[self._matrix_key(layer, name)] for name in operations]
            matrix = matrices[0] if len(matrices) == 1 else packed_projection(matrices)
            return self._linear(layer, op, x, matrix)

        if op == "qkv":
            x, residual = self._norm(state.hidden_states, values.get("residual"),
                                     prefix + "input_layernorm.weight")
            qkv = project(x, "q_proj", "k_proj", "v_proj")
            q, k, v = qkv.split([4096, 1024, 1024], dim=-1)
            state.layer_values = dict(q=q, k=k, v=v, residual=residual)
        elif op == "o_proj":
            self._profile_stage("start", "attention", layer)
            attention = self._attention_output(layer, state)
            self._profile_stage("end", "attention", layer)
            state.hidden_states = project(attention, "o_proj")
            self._trace("attention", layer, state.hidden_states)
            state.layer_values = dict(residual=values["residual"])
        elif op == "gate_up":
            self._profile_stage("start", "mlp", layer)
            x, residual = self._norm(state.hidden_states, values["residual"],
                                     prefix + "post_attention_layernorm.weight")
            gate_up = project(x, "gate_proj", "up_proj")
            width = self.config.intermediate_size
            intermediate = gate_up.new_empty((*gate_up.shape[:-1], width))
            torch.ops._C.silu_and_mul(intermediate.view(-1, width), gate_up.view(-1, 2 * width))
            state.layer_values = dict(residual=residual, intermediate=intermediate)
        elif op == "down_proj":
            state.hidden_states = project(values["intermediate"], "down_proj")
            self._trace("mlp", layer, state.hidden_states)
            state.layer_values = dict(residual=values["residual"])
            self._profile_stage("end", "mlp", layer)
        else:
            raise ValueError("unsupported operator in aligned_bf16")
        return state

    def _final_norm(self, state):
        normalized, _ = self._norm(state.hidden_states, state.layer_values.pop("residual"),
                                   "model.norm.weight")
        return normalized

    def _resident_logits(self, hidden):
        # For exact comparison the projection's N dimension is the complete
        # vocabulary. Reuse the same head across requests, one input row at a time.
        weight = self.resident["lm_head.weight"]
        rows = hidden.reshape(-1, weight.shape[1])
        logits = torch.cat([torch.nn.functional.linear(row, weight) for row in rows.split(1)])
        return logits.view(*hidden.shape[:-1], weight.shape[0])
