"""Llama-3.1 8B/70B matrix-wise decode executor."""

from collections.abc import Mapping
from itertools import accumulate
from .dense_state import DenseExecutionState as DecodeState

import torch
import torch.nn.functional as F

from . import diagnostic_taps as taps
from . import dense_fusion
from .dense_compute import (rms_order, gate_tiles, gemm_receiver, grouped_projection, input_projection, linear_shape, output_bmm,
                            output_projection, packed_mode, tiled_gate, use_output_bmm)
from .kv.allocator import pages_for_tokens
from .kv.api import RequestKVCacheV1
from .kv.ready import capture_query_readiness
from .kv.ragged_api import is_ragged_adapter
from .kv.runtime import PagedKVRuntime
from .providers.generic_cuda import deterministic_lm_head
from .vocab import deterministic_topk, ordered_vocab_topk


MATRIX_ORDER = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


def _rms_norm(hidden_states, weight, epsilon):
    input_dtype = hidden_states.dtype
    variance = hidden_states.float().pow(2).mean(-1, keepdim=True)
    normalized = hidden_states.float() * torch.rsqrt(variance + epsilon)
    return weight.to(input_dtype) * normalized.to(input_dtype)


def _linear(hidden_states, weight):
    return F.linear(hidden_states.to(weight.dtype), weight)


def _selected_positions(cache):
    """Map scheduler-selected owners to their final packed rows on the host."""
    meta = cache.work_item_meta
    if getattr(cache, "_pipeline_head_rows", None) is not None:
        from .parallel_topology import pipeline_head_selection
        rows, expected = pipeline_head_selection(meta, cache._pipeline_head_rows)
        if cache.output_request_indices != expected:
            raise ValueError("changed rank-local output owners")
        return rows
    owners = getattr(cache, "output_request_indices", tuple(range(meta.width)))
    if (type(owners) is not tuple or any(type(i) is not int or not 0 <= i < meta.width
                                         for i in owners)
            or any(a >= b for a, b in zip(owners, owners[1:]))
            or (meta.phase == "decode" and len(owners) != meta.width)):
        raise ValueError("invalid output owner selection")
    ends = tuple(accumulate(meta.query_lengths))
    return tuple(ends[i] - 1 for i in owners)


def _repeat_kv(hidden_states, groups):
    if groups == 1:
        return hidden_states
    return hidden_states.repeat_interleave(groups, dim=1)




class Llama31DecodeExecutor:
    """Stateful callbacks consumed by :class:`DoubleBufferRuntime`.

    This implementation supports single requests, equal-length batches
    and packed ragged work items. It supports an initial prefill, paged chunked/suffix
    prefill, and subsequent one-token decode calls.
    """

    # Q heads need not span hidden_size for executors admitting an explicit
    # projection width. Model subclasses own the semantic differences.
    _independent_attention_width = False
    _host_llama3_rope = True
    causal_window = None
    dense_compute_mode = None

    def __init__(
        self,
        config,
        resident,
        kv_cache=None,
        vocab_runtime=None,
        top_k=10,
        return_full_logits=False,
        max_cache_length=None,
        kv_block_size=16,
        max_batch_size=1,
        trace_callback=None,
        kv_dtype=None,
        kv_policy=None,
        allow_kv_reference=False,
        linear_trace_callback=None,
        kv_prefill_backend="reference_paged_exact",
        kv_prefetch_timeout_ms=10000,
        requestwise_linear=False,
        logits_observer=None,
        dense_compute_mode=None,
        dense_decode_bytes=0,
        prompt_projection=None,
    ):
        if prompt_projection is not None:
            from .grouped_projection import PromptProjection
            if (type(prompt_projection) is not PromptProjection or kv_cache is None
                    or dense_compute_mode is not None or requestwise_linear):
                raise ValueError("incompatible prompt projection binding")
        self._prompt_projection = prompt_projection
        packed_mode(dense_compute_mode, requestwise_linear)
        self.dense_compute_mode = dense_compute_mode
        try:
            from transformers.models.llama.modeling_llama import (
                LlamaRotaryEmbedding,
                apply_rotary_pos_emb,
            )
        except ImportError as error:
            raise RuntimeError(
                "transformers is required for the Llama executor"
            ) from error

        from .model_registry import registered_family
        from .model_contracts import LLAMA_DENSE
        family = registered_family(getattr(config, "model_type", None))
        if family and family.dense_math is LLAMA_DENSE:
            config = LLAMA_DENSE.normalize(config)
        if (
            not self._independent_attention_width
            and config.hidden_size % config.num_attention_heads
        ):
            raise ValueError("hidden size is not divisible by attention heads")
        if config.num_attention_heads % config.num_key_value_heads:
            raise ValueError("attention heads are not divisible by KV heads")
        # All subclasses use these bias-free projection operations. An external
        # family name cannot change what the shared executor actually computes.
        if getattr(config, "attention_bias", False) or getattr(config, "mlp_bias", False):
            raise ValueError("projection bias is unsupported by this executor")
        self.config = config
        try:
            from transformers.activations import ACT2FN

            self.activation = ACT2FN[str(getattr(config, "hidden_act", "silu"))]
        except KeyError as error:
            raise ValueError(
                "unsupported Llama hidden_act {!r}".format(config.hidden_act)
            ) from error
        self.resident = resident
        self.vocab_runtime = vocab_runtime
        self.top_k = int(top_k)
        self.return_full_logits = bool(return_full_logits)
        if logits_observer is not None and not callable(logits_observer):
            raise TypeError("logits_observer must be callable")
        self.logits_observer = logits_observer
        if self.top_k < 1:
            raise ValueError("top_k must be positive")
        self._owned_kv_manager = None
        if kv_cache is None:
            if max_cache_length is None:
                raise ValueError(
                    "max_cache_length is required when kv_cache is omitted"
                )
            block_count = pages_for_tokens(max_cache_length, kv_block_size)
            cache_dtype = kv_dtype or getattr(config, "torch_dtype", None)
            if cache_dtype not in {torch.bfloat16, torch.float16}:
                cache_dtype = torch.bfloat16
            if int(max_batch_size) != 1:
                raise ValueError(
                    "Llama31DecodeExecutor is a single-request adapter; "
                    "use PagedKVRuntime directly for ragged request batches"
                )
            self._owned_kv_manager = PagedKVRuntime(
                layer_count=config.num_hidden_layers,
                num_query_heads=config.num_attention_heads,
                num_kv_heads=config.num_key_value_heads,
                head_dim=getattr(
                    config, "head_dim", config.hidden_size // config.num_attention_heads
                ),
                page_count=block_count,
                page_size=kv_block_size,
                dtype=cache_dtype,
                device=resident.device,
                policy=kv_policy,
                allow_reference=allow_kv_reference,
                prefill_backend=kv_prefill_backend,
                dense_decode_bytes=dense_decode_bytes,
                prefetch_timeout_seconds=(
                    10.0
                    if int(kv_prefetch_timeout_ms) == 0
                    else int(kv_prefetch_timeout_ms) / 1000.0
                ),
            )
            request_state = self._owned_kv_manager.create_request(
                max_cache_length
            )
            kv_cache = RequestKVCacheV1(
                self._owned_kv_manager,
                request_state,
            )
        self.kv_cache = kv_cache
        self.requestwise_linear = bool(requestwise_linear)
        self.trace_callback = trace_callback
        self.linear_trace_callback = linear_trace_callback
        self._diagnostic_weight_consumer = None
        self._diagnostic_head_projection = None
        self.linear_profile_callback = None
        self.stage_profile_callback = None
        self.head_dim = getattr(
            config, "head_dim", config.hidden_size // config.num_attention_heads
        )
        self.kv_groups = (
            config.num_attention_heads // config.num_key_value_heads
        )
        device = resident.device
        self.rotary = self._build_rotary_embedding(LlamaRotaryEmbedding, device)
        self._apply_rotary_pos_emb = apply_rotary_pos_emb

    def _build_rotary_embedding(self, factory, device):
        scaling = getattr(self.config, "rope_scaling", None)
        if (self._host_llama3_rope
                and isinstance(scaling, Mapping)
                and scaling.get("rope_type", scaling.get("type")) == "llama3"):
            # HF initializes the static Llama 3 frequencies in FP32 on the
            # host; constructing them on CUDA may change rounding before RoPE.
            return self._build_host_rotary_embedding(factory, device)
        return factory(config=self.config, device=device)

    def _build_host_rotary_embedding(self, factory, device):
        rotary = factory(config=self.config, device=torch.device("cpu"))
        rotary.to(device=device)
        # Module.to moves the buffer, but not its ordinary Python alias.
        rotary.original_inv_freq = rotary.inv_freq
        return rotary

    def set_weight_consumer_observer(self, observer):
        self._weight_consumer_observer = observer

    def set_linear_contract(self, callback):
        self._linear_contract = callback

    def set_linear_profiler(self, callback):
        """Install a runtime-owned CUDA event recorder for Transformer GEMMs."""

        self.linear_profile_callback = callback

    def set_stage_profiler(self, callback):
        """Install a runtime-owned CUDA event recorder for non-GEMM stages."""

        self.stage_profile_callback = callback

    def _profile_stage(self, phase, stage, layer_index=None):
        if self.stage_profile_callback is not None:
            self.stage_profile_callback(phase, stage, layer_index)

    def _packed_compute(self):
        if self.dense_compute_mode is None:
            return False
        packed_mode(self.dense_compute_mode, self.requestwise_linear)
        cache = self.kv_cache
        if (not is_ragged_adapter(cache) or cache.work_item_meta is None
                or getattr(cache, "use_sdpa_projection", False) is not True):
            raise ValueError("packed_live_rows requires scheduled compact ragged execution")
        cache.check_partition()
        return True

    def _request_chunks(self, value, *, with_heads=False):
        """Validate the same owner partition before consuming any resident or streamed weight."""
        cache = self.kv_cache
        packed = self._packed_compute()
        if not packed and (not self.requestwise_linear or not is_ragged_adapter(cache)):
            return (value,)
        lengths = cache.query_lengths
        if (type(lengths) is not tuple or not lengths or len(lengths) != len(cache.states)
                or any(type(n) is not int or n < 1 for n in lengths)
                or value.ndim not in ((3, 4) if with_heads else (3,))
                or value.shape[:2] != (1, sum(lengths))):
            raise ValueError("request-wise math needs positive packed token lengths per request")
        if packed:
            return (value,)
        cache.check_partition()
        # [1,T,D] for each GEMM and ordinary norm; [1,T,H,D] for per-head norms.
        return (value,) if len(lengths) == 1 else value.split(lengths, dim=1)

    def _requestwise_rms_norm(self, value, weight, epsilon):
        chunks = self._request_chunks(value, with_heads=True)
        if len(chunks) == 1:
            return _rms_norm(value, weight, epsilon)
        return torch.cat([_rms_norm(chunk, weight, epsilon) for chunk in chunks], dim=1)

    def _linear(self, layer_index, operation, hidden_states, weight):
        key = self._matrix_key(layer_index, operation)
        chunks = self._request_chunks(hidden_states)
        if self.linear_profile_callback is not None:
            self.linear_profile_callback("start", key)
        execute = getattr(weight, "execute", None)
        capture = gemm_receiver() if not callable(execute) else None
        receipt = {}
        # Preserve an explicitly admitted Gate/Up tile. Only the original
        # dense input path can select a complete-owner graph.
        tiles = None if callable(execute) else gate_tiles(self, operation, hidden_states, weight.size(0))
        grouped = grouped_projection(self, operation) if tiles is None else None
        if grouped is not None and (callable(execute) or len(chunks) != 1 or not self._packed_compute()
                                    or hidden_states.size(1) != sum(grouped[1])):
            raise ValueError("grouped projection requires one complete live matrix")
        incoming = input_projection(self, operation)
        use_bmm = grouped is None and use_output_bmm(self, operation)
        outgoing = output_projection(self, operation) if grouped is None else None
        if outgoing is not None and not use_bmm:
            raise ValueError("Decode output policy and projection binding disagree")
        if (use_bmm or incoming is not None) and (
                callable(execute) or not self._packed_compute() or not hidden_states.is_cuda
                or hidden_states.size(1) != self.kv_cache.work_item_meta.width):
            raise ValueError("Decode BMM requires packed CUDA weights and one row per owner")
        projection_plan = getattr(self, "_prompt_projection", None)
        if projection_plan is not None and (callable(execute) or len(chunks) != 1 or grouped is not None
                                            or incoming is not None or use_bmm or tiles is not None):
            raise ValueError("incompatible logical projection or execution layout")
        if not callable(execute):
            def execute(value):
                if projection_plan is not None:
                    projected = projection_plan.project(self.kv_cache, value, weight)
                    if projected is not None:
                        output, detail = projected
                        receipt.update(detail)
                        return output
                if grouped is not None:
                    projection, lengths, *prompts = grouped
                    if prompts and operation == "down_proj":
                        output, detail = projection.down_slice(value, weight, lengths, prompts[0])
                    elif prompts:
                        output, detail = projection.input_slice(value, weight, lengths, prompts[0])
                    elif operation != "down_proj":
                        output, detail = projection.input_group(value, weight, lengths)
                    else:
                        output, detail = projection.project(value, weight, lengths)
                    receipt.update(detail)
                    return output
                if incoming is not None:
                    output, detail = incoming.project(operation, value, weight)
                    receipt.update(detail)
                    return output
                if outgoing is not None:
                    output, detail = outgoing.project(value, weight)
                    receipt.update(detail)
                    return output
                if use_bmm or tiles is not None:
                    output, detail = output_bmm(value, weight) if use_bmm else tiled_gate(value, weight, tiles)
                    receipt.update(detail)
                    return output
                return _linear(value, weight)

        checker = getattr(self, "_linear_contract", None)
        if checker is not None:
            perform = execute
            def execute(value):
                checker(key, value, weight)
                return perform(value)

        cache = self.kv_cache
        observer = getattr(self, "_weight_consumer_observer", None)
        diagnostic = getattr(self, "_diagnostic_weight_consumer", None)
        outputs = []
        for i, chunk in enumerate(chunks):
            rows = chunk.numel() // chunk.shape[-1]
            outputs.append(execute(chunk))
            if observer is not None or diagnostic is not None or capture is not None:
                if len(chunks) > 1:
                    owners = (cache.states[i].request_id,)
                else:
                    base = getattr(cache, "cache", cache)
                    states = getattr(base, "states", ()) or ((base.state,) if hasattr(base, "state") else ())
                    owners = tuple(s.request_id for s in states)
                if capture is not None:
                    meta = getattr(cache, "work_item_meta", None)
                    if meta is None:
                        raise ValueError("GEMM capture requires scheduled work metadata")
                    lengths = (meta.query_lengths[i],) if len(chunks) > 1 else meta.query_lengths
                    shape = linear_shape(chunk, weight, outputs[-1], meta=meta, owners=owners,
                                         lengths=lengths, layer=layer_index, operation=operation,
                                         mode=self.dense_compute_mode or
                                         ("requestwise" if self.requestwise_linear else "native"))
                    capture({**shape, **receipt})
                if observer is not None:
                    observer(key, owners, rows)
                if diagnostic is not None:
                    diagnostic(key, owners, rows)
        output = outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=1)
        if self.linear_profile_callback is not None:
            self.linear_profile_callback("end", key)
        if self.linear_trace_callback is not None:
            # The weight may reference a reusable device slot.  Diagnostics
            # must consume it synchronously and must not retain the view.
            self.linear_trace_callback(
                key, hidden_states, weight, output
            )
        return output

    def _trace(self, stage, layer_index, tensor):
        if self.trace_callback is not None:
            self.trace_callback(stage, layer_index, tensor)

    def begin(self, input_ids, position_ids=None, output_positions=None):
        if input_ids.ndim != 2 or input_ids.shape[0] < 1:
            raise ValueError(
                "runtime expects a non-empty [batch, sequence] tensor"
            )
        packed = self._packed_compute()
        if dense_fusion.selected() and not packed:
            raise ValueError("Dense fusion requires explicit packed_live_rows")
        if dense_fusion.enabled("silu_mul") and getattr(self.config, "hidden_act", "silu") != "silu":
            raise ValueError("silu_mul requires the SiLU activation")
        if packed and tuple(input_ids.shape) != (1, sum(self.kv_cache.query_lengths)):
            raise ValueError("packed input rows disagree with scheduled owners")
        past = self.kv_cache.sequence_length()
        batch = input_ids.shape[0]
        sequence = input_ids.shape[1]
        if (
            past
            and sequence != 1
            and not callable(getattr(self.kv_cache, "attend", None))
        ):
            raise ValueError(
                "multi-token continuation requires the paged KV runtime"
            )
        if ((isinstance(self.kv_cache, RequestKVCacheV1) or is_ragged_adapter(self.kv_cache))
                and self.kv_cache.work_item_meta is not None):
            position_ids = self.kv_cache.scheduled_step().positions(input_ids.device, position_ids)
        if position_ids is None:
            position_ids = torch.arange(
                past,
                past + sequence,
                dtype=torch.long,
                device=input_ids.device,
            ).unsqueeze(0).expand(batch, -1)
        elif position_ids.shape not in {
            (1, sequence),
            (batch, sequence),
        }:
            raise ValueError(
                "position_ids must have shape [1, sequence] or "
                "[batch, sequence]"
            )
        head_version = None
        if output_positions is not None:
            if self.return_full_logits or batch != 1:
                raise ValueError(
                    "selected output positions require packed batch and top-k output"
                )
            output_positions = torch.as_tensor(
                output_positions, dtype=torch.long, device="cpu"
            )
            practical = getattr(self.kv_cache, "use_sdpa_projection", False)
            if practical and (output_positions.ndim != 1 or
                              tuple(output_positions.tolist()) != _selected_positions(self.kv_cache)):
                raise ValueError("selected output positions differ from scheduled owners")
            if (
                output_positions.ndim != 1
                or (not practical and output_positions.numel() == 0)
                or bool((output_positions < 0).any())
                or bool((output_positions >= sequence).any())
            ):
                raise ValueError(
                    "selected output positions must index packed tokens"
                )
            if dense_fusion.enabled("final_head"):
                # Own a regular Long tensor with a version counter, including
                # under inference_mode. Avoid reading positions back from CUDA.
                with torch.inference_mode(False):
                    output_positions = output_positions.to(
                        input_ids.device, copy=True, memory_format=torch.contiguous_format)
                head_version = output_positions._version
            else:
                output_positions = output_positions.to(input_ids.device)
        if (
            self.vocab_runtime is None
            or not self.vocab_runtime.vocab.stream_embedding
        ):
            hidden = F.embedding(
                input_ids,
                self.resident["model.embed_tokens.weight"],
            )
        else:
            hidden = self.vocab_runtime.embedding(input_ids)
        self._trace("embedding", None, hidden)
        state = DecodeState(
            hidden_states=hidden,
            position_ids=position_ids,
            output_positions=output_positions,
        )
        if dense_fusion.selected():
            state._dense_fusion = dense_fusion.current()
        if dense_fusion.enabled("final_head"):
            state._head_binding = (self.kv_cache.work_item_meta, output_positions, head_version,
                                   _selected_positions(self.kv_cache) if output_positions is not None else ())
        return state

    @staticmethod
    def _check_fusion(state):
        expected = dense_fusion.current() if dense_fusion.selected() else None
        if getattr(state, "_dense_fusion", None) is not expected:
            raise ValueError("Dense fusion scope changed during work item")

    def _matrix_key(self, layer_index, operation):
        block = "self_attn" if operation in {
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "qkv",
        } else "mlp"
        return "model.layers.{}.{}.{}.weight".format(
            layer_index,
            block,
            operation,
        )

    def _start_attention(self, layer_index, state):
        prefix = "model.layers.{}".format(layer_index)
        if dense_fusion.enabled("residual_rms") and layer_index and layer_index != getattr(state, "_rank_start", 0):
            if state.layer_values.get("next_layer") != layer_index:
                raise ValueError("missing previous residual/RMS result")
            normalized = state.layer_values["next_input"]
        else:
            normalized = self._requestwise_rms_norm(
                state.hidden_states, self.resident[prefix+".input_layernorm.weight"], self.config.rms_norm_eps)
        state.layer_values = dict(residual=state.hidden_states, normalized=normalized)

    def _start_mlp(self, layer_index, state):
        self._profile_stage("start", "mlp", layer_index)
        if dense_fusion.enabled("residual_rms"):
            if state.layer_values.get("post_layer") != layer_index:
                raise ValueError("missing post-attention residual/RMS result")
            normalized = state.layer_values["post_attention"]
        else:
            normalized = self._requestwise_rms_norm(
                state.hidden_states, self.resident[f"model.layers.{layer_index}.post_attention_layernorm.weight"],
                self.config.rms_norm_eps)
        state.layer_values = dict(residual=state.hidden_states, normalized=normalized)

    def _rotate(self, state, query, key, value):
        cos, sin = self.rotary(value, state.position_ids)
        return self._apply_rotary_pos_emb(query, key, cos, sin)

    def _attention_output(self, layer_index, state):
        values = state.layer_values
        query = values["q"]
        key = values["k"]
        value = values["v"]
        batch, query_length, _ = query.shape
        query = query.view(
            batch,
            query_length,
            self.config.num_attention_heads,
            self.head_dim,
        ).transpose(1, 2)
        key = key.view(
            batch,
            query_length,
            self.config.num_key_value_heads,
            self.head_dim,
        ).transpose(1, 2)
        value = value.view(
            batch,
            query_length,
            self.config.num_key_value_heads,
            self.head_dim,
        ).transpose(1, 2)
        if ((isinstance(self.kv_cache, RequestKVCacheV1) or is_ragged_adapter(self.kv_cache))
                and self.kv_cache.work_item_meta is not None):
            # Reject replaced positions before RoPE can contaminate even one committed layer.
            self.kv_cache.scheduled_step().check_positions(state.position_ids, query.device)
        if taps.enabled():
            taps.begin_layer(self.kv_cache.work_item_meta, layer_index)
            taps.tensor_point("q_pre_rope", query, layout="BHTD")
            taps.tensor_point("k_pre_rope", key, layout="BHTD")
            taps.tensor_point("v", value, layout="BHTD")
        rotary_append = dense_fusion.enabled("rope_kv")
        if rotary_append:
            if not is_ragged_adapter(self.kv_cache):
                raise ValueError("rope_kv requires scheduled paged KV")
            from .kv.rope_kv import append_rotary
            self._profile_stage("start", "kv_append", layer_index)
            try:
                query, key = append_rotary(self.kv_cache, layer_index, query, key, value,
                                            self.rotary, state.position_ids)
            finally:
                self._profile_stage("end", "kv_append", layer_index)
        else:
            query, key = self._rotate(state, query, key, value)
        if taps.enabled():
            taps.tensor_point("q_post_rope", query, layout="BHTD")
            taps.tensor_point("k_post_rope", key, layout="BHTD")
        had_past = self.kv_cache.sequence_length() > 0
        if callable(getattr(self.kv_cache, "attend", None)):
            if not rotary_append:
                self._profile_stage("start", "kv_append", layer_index)
                try:
                    self.kv_cache.append_only(layer_index, key, value)
                finally:
                    self._profile_stage("end", "kv_append", layer_index)
            self._profile_stage("start", "kv_attention", layer_index)
            try:
                # R6.8 U-1: capture ready-Q at the actual Q-producing site.
                # A view/tensor carries no producing-stream provenance, so the
                # producer declares the current compute stream here; optional
                # keyword forwarding keeps legacy attend callables compatible.
                query_ready = capture_query_readiness(query)
                attend_kwargs = {
                    "kv_groups": self.kv_groups,
                    "position_ids": state.position_ids,
                }
                if self.causal_window is not None:
                    attend_kwargs["causal_window"] = self.causal_window
                # Narrow capability check (no per-layer signature introspection).
                # Legacy cache callables without the capability keep their old
                # signature and receive no ticket (Dense stays ineligible).
                if (query_ready is not None
                        and getattr(self.kv_cache,
                                    "supports_query_readiness", False)):
                    attend_kwargs["query_ready"] = query_ready
                attention = self.kv_cache.attend(
                    layer_index, query, **attend_kwargs)
            finally:
                self._profile_stage("end", "kv_attention", layer_index)
        else:
            if self.causal_window is not None and self.kv_cache.sequence_length() + query_length > self.causal_window:
                raise ValueError("windowed attention requires the paged KV runtime")
            if had_past and query_length != 1:
                raise ValueError(
                    "multi-token continuation requires the paged KV runtime"
                )
            key, value = self.kv_cache.append(
                layer_index,
                key,
                value,
            )
            key = _repeat_kv(key, self.kv_groups)
            value = _repeat_kv(value, self.kv_groups)
            attention = F.scaled_dot_product_attention(
                query,
                key,
                value,
                dropout_p=0.0,
                is_causal=(not had_past and query_length > 1),
            )
        if taps.enabled():
            taps.tensor_point("attention_out", attention, layout="BHTD")
        return attention.transpose(1, 2).contiguous().view(
            batch,
            query_length,
            self.config.num_attention_heads * self.head_dim,
        )

    def _execute_matrix(self, layer_index, operation, weight, state):
        values = state.layer_values
        if operation == "q_proj":
            self._start_attention(layer_index, state)
            values = state.layer_values
            values["q"] = self._linear(
                layer_index, operation, values["normalized"], weight
            )
        elif operation == "k_proj":
            values["k"] = self._linear(
                layer_index, operation, values["normalized"], weight
            )
        elif operation == "v_proj":
            values["v"] = self._linear(
                layer_index, operation, values["normalized"], weight
            )
        elif operation == "o_proj":
            self._profile_stage("start", "attention", layer_index)
            attention = self._attention_output(layer_index, state)
            self._profile_stage("end", "attention", layer_index)
            attention_output = self._linear(
                layer_index, operation, attention, weight
            )
            self._trace("attention", layer_index, attention_output)
            if dense_fusion.enabled("residual_rms"):
                from .fusion_math import residual_rms
                weight = self.resident[f"model.layers.{layer_index}.post_attention_layernorm.weight"]
                state.hidden_states, normalized = residual_rms(
                    values["residual"], attention_output, weight, self.config.rms_norm_eps,
                    layer=layer_index, site="post_attention", order=rms_order(self))
                state.layer_values = dict(post_layer=layer_index, post_attention=normalized)
            else:
                state.hidden_states = values["residual"].to(attention_output.dtype) + attention_output
            self._trace("attention_hidden", layer_index, state.hidden_states)
        elif operation == "gate_proj":
            self._start_mlp(layer_index, state)
            gate = self._linear(layer_index, operation, state.layer_values["normalized"], weight)
            state.layer_values["gate"] = gate if dense_fusion.enabled("silu_mul") else self.activation(gate)
        elif operation == "up_proj":
            state.layer_values["up"] = self._linear(
                layer_index,
                operation,
                state.layer_values["normalized"],
                weight,
            )
        elif operation == "down_proj":
            if dense_fusion.enabled("silu_mul"):
                from .fusion_math import silu_mul
                intermediate = silu_mul(values["gate"], values["up"], layer=layer_index)
            else:
                intermediate = values["gate"] * values["up"]
            mlp_output = self._linear(
                layer_index, operation, intermediate, weight
            )
            self._trace("mlp", layer_index, mlp_output)
            if (dense_fusion.enabled("residual_rms")
                    and layer_index+1 < getattr(state, "_rank_stop", self.config.num_hidden_layers)):
                from .fusion_math import residual_rms
                weight = self.resident[f"model.layers.{layer_index+1}.input_layernorm.weight"]
                state.hidden_states, normalized = residual_rms(
                    values["residual"], mlp_output, weight, self.config.rms_norm_eps,
                    layer=layer_index, site="next_input", order=rms_order(self))
                state.layer_values = dict(next_layer=layer_index+1, next_input=normalized)
            else:
                state.hidden_states = values["residual"].to(mlp_output.dtype) + mlp_output
                state.layer_values = {}
            self._trace("hidden", layer_index, state.hidden_states)
            if taps.enabled():
                taps.tensor_point("hidden", state.hidden_states.squeeze(0), layout="TH")
            self._profile_stage("end", "mlp", layer_index)
        else:
            raise ValueError("unknown Llama operation {}".format(operation))
        return state

    def __call__(self, unit, weights, state):
        self._check_fusion(state)
        layer, op = unit.layer_index, unit.operation
        groups = ("qkv", "o_proj", "gate_up", "down_proj") if op == "layer" else (op,)
        for group in groups:
            if group in ("qkv", "gate_up") and dense_fusion.enabled(group):
                from .projection_fusion import project_group
                if group == "qkv":
                    self._start_attention(layer, state)
                    values = state.layer_values
                    values["q"], values["k"], values["v"] = project_group(
                        self, layer, group, weights, values["normalized"])
                else:
                    self._start_mlp(layer, state)
                    values = state.layer_values
                    gate, values["up"] = project_group(self, layer, group, weights, values["normalized"])
                    values["gate"] = gate if dense_fusion.enabled("silu_mul") else self.activation(gate)
                continue
            if ((group in MATRIX_ORDER[:3] and dense_fusion.enabled("qkv"))
                    or (group in MATRIX_ORDER[4:6] and dense_fusion.enabled("gate_up"))):
                raise ValueError("fused projections require a grouped or full-layer transfer unit")
            members = MATRIX_ORDER[:3] if group == "qkv" else MATRIX_ORDER[4:6] if group == "gate_up" else (group,)
            for operation in members:
                state = self._execute_matrix(layer, operation, weights[self._matrix_key(layer, operation)], state)
        return state

    def _final_norm(self, state):
        return self._requestwise_rms_norm(
            state.hidden_states,
            self.resident["model.norm.weight"],
            self.config.rms_norm_eps,
        )

    def _resident_logits(self, hidden, geometry=None, **projection_options):
        weight = self.resident["lm_head.weight"]
        if geometry is not None:
            from .mixed_vocab import project_by_request
            return project_by_request(hidden, weight, geometry, "resident", 0, len(weight),
                                      getattr(self, "_diagnostic_head_projection", None),
                                      **projection_options)
        if hidden.is_cuda:
            logits = deterministic_lm_head(hidden, weight)
            backend = "deterministic_cuda_fp32_accum_native_output"
        else:
            logits = _linear(hidden, weight).float()
            backend = "torch_linear_cpu"
        observer = getattr(self, "_diagnostic_head_projection", None)
        if observer is not None:
            observer(dict(storage="resident", backend=backend,
                          row_start=0, row_end=hidden.numel() // hidden.shape[-1],
                          vocab_start=0, vocab_end=weight.shape[0]))
        return logits

    def _practical_head_input(self, state):
        cache = self.kv_cache
        if is_ragged_adapter(cache):
            cache.check_partition()
        lengths = cache.work_item_meta.query_lengths
        positions = state.output_positions
        if positions is None and not self.return_full_logits:
            raise ValueError("packed head needs scheduled output positions")
        if positions is None or positions.numel() == sum(lengths):
            # Diagnostics may widen the ordinary selection to all packed rows.
            return self._final_norm(state), lengths
        if positions.numel() != len(_selected_positions(cache)):
            raise ValueError("output count differs from scheduled owners")
        if not positions.numel():
            return None, ()
        x = state.hidden_states.index_select(1, positions)
        weight = self.resident["model.norm.weight"]
        if self._packed_compute():
            return _rms_norm(x, weight, self.config.rms_norm_eps), (1,) * x.size(1)
        rows = [_rms_norm(row, weight, self.config.rms_norm_eps) for row in x.split(1, dim=1)]
        return (rows[0] if len(rows) == 1 else torch.cat(rows, dim=1)), (1,) * len(rows)

    def _finish_without_output(self, state):
        # All owners continue Prefill. The Transformer and KV commits completed
        # normally, but there is no next-token consumer or LM head transfer.
        device = state.hidden_states.device
        k = min(self.top_k, self.config.vocab_size)
        state.topk_values = torch.empty((1, 0, k), device=device, dtype=torch.float32)
        state.topk_indices = torch.empty((1, 0, k), device=device, dtype=torch.long)
        state.logits = None
        if self.vocab_runtime is not None and self.vocab_runtime.vocab.stream_lm_head:
            self.vocab_runtime.last_profile = None
        if self.logits_observer is not None:
            self.logits_observer(torch.empty((1, 0, self.config.vocab_size), device=device,
                                             dtype=torch.float32))
        return state

    def finish(self, state):
        self._check_fusion(state)
        selected = state.output_positions is not None
        geometry = None
        packed = self._packed_compute()
        projection_options = {}
        final_work = None
        if getattr(getattr(self, "kv_cache", None), "use_sdpa_projection", False):
            if dense_fusion.enabled("final_head"):
                from .final_fusion import selected_input
                if state._head_binding is None:
                    raise ValueError("final projection already consumed")
                meta, positions, version, endpoints = state._head_binding
                if (not packed or meta is not self.kv_cache.work_item_meta or positions is not state.output_positions
                        or (positions is None and not self.return_full_logits)
                        or (positions is not None and (positions._version != version
                                                       or endpoints != _selected_positions(self.kv_cache)))):
                    raise ValueError("changed scheduled final rows")
                state._head_binding = None
                lm_head_input, counts, final_work = selected_input(
                    state.hidden_states, positions, self.resident["model.norm.weight"], self.config.rms_norm_eps,
                    meta.query_lengths, endpoints, self.config.vocab_size)
            else:
                lm_head_input, counts = self._practical_head_input(state)
            if not counts:
                return self._finish_without_output(state)
            if final_work is not None:
                from .dense_compute import prefill_head, vector_head
                final_work.rms_order = rms_order(self, head=True)
                final_work.prefill = prefill_head(self, tuple(counts), final_work.rms_order)
                final_work.vector_handle = vector_head(self, tuple(counts))
                if final_work.prefill is not None and final_work.prefill[1].interior is not None:
                    from .final_fusion import EndpointRows
                    selection = EndpointRows(self.kv_cache._pipeline_ticket, self.kv_cache._pipeline_prompts,
                                             state.hidden_states.size(-1),
                                             self._pipeline_binding.spec.preparation.selection_bytes,
                                             state.hidden_states.device)
                    state._head_selection = final_work.selection = selection
                projection_options["final_work"] = final_work
            else:
                self._trace("final_norm", None, lm_head_input)
            geometry = tuple((n, n) for n in counts)
            if packed:
                projection_options["packed_rows"] = True
            binding = getattr(self, "_pipeline_binding", None)
            head = grouped_projection(self, "lm_head", head_counts=tuple(counts))
            if head is not None:
                projection_options["head_graph"] = (*head, self.config.vocab_size)
            if (getattr(getattr(binding, "spec", None), "decode_head_bmm", False) is True
                    and self.kv_cache.work_item_meta.phase == "decode" and lm_head_input.size(1) > 1):
                if (not packed or final_work is not None or getattr(binding, "head_bmm", None) is None
                        or any(n != 1 for n in counts)):
                    raise ValueError("missing or incompatible Decode head BMM binding")
                projection_options["head_bmm"] = binding.head_bmm
            if gemm_receiver() is not None:
                meta = self.kv_cache.work_item_meta
                owners = (meta.request_ids if counts == meta.query_lengths else
                          tuple(meta.request_ids[i] for i in self.kv_cache.output_request_indices))
                projection_options["projection_capture"] = (meta, owners)
        else:
            normalized = self._final_norm(state)
            self._trace("final_norm", None, normalized)
            lm_head_input = (
                normalized.index_select(1, state.output_positions)
                if selected
                else normalized if self.return_full_logits
                else normalized[:, -1:, :]
            )
        self._profile_stage("start", "lm_head", None)
        try:
            if (
                self.vocab_runtime is None
                or not self.vocab_runtime.vocab.stream_lm_head
            ):
                state.logits = (self._resident_logits(lm_head_input) if geometry is None
                                else self._resident_logits(lm_head_input, geometry, **projection_options))
                select = ordered_vocab_topk if geometry is not None else deterministic_topk
                state.topk_values, state.topk_indices = select(
                    state.logits if selected else state.logits[:, -1:, :],
                    min(self.top_k, self.config.vocab_size),
                )
            else:
                observer = getattr(self, "_diagnostic_head_projection", None)
                options = dict(top_k=self.top_k, return_full_logits=(
                    self.return_full_logits or self.logits_observer is not None
                    or getattr(self, "_pipeline_return_logits", False)))
                if observer is not None:
                    options["projection_observer"] = observer
                if geometry is not None:
                    options.update(projection_options)
                    options["projection_geometry"] = geometry
                    options["projection_phase"] = self.kv_cache.work_item_meta.phase
                result = self.vocab_runtime.lm_head_topk(lm_head_input, **options)
                state.topk_values = (
                    result["values"] if selected else result["values"][:, -1:, :]
                )
                state.topk_indices = (
                    result["indices"] if selected else result["indices"][:, -1:, :]
                )
                state.logits = result["logits"]
        finally:
            self._profile_stage("end", "lm_head", None)
        if final_work is not None:
            final_work.verify()
            self._trace("final_norm", None, lm_head_input)
        if taps.enabled() and state.logits is not None:
            meta = self.kv_cache.work_item_meta
            rows = state.logits.squeeze(0)
            selection = None
            if rows.shape[0] != sum(meta.query_lengths):
                selection = getattr(self.kv_cache, "output_request_indices", None)
                if selection is None:
                    selection = tuple(range(meta.width))
                if len(selection) != rows.shape[0]:
                    raise ValueError("logit rows disagree with scheduled output owners")
            taps.tensor_point("logits", rows, layout="TH", meta=meta, selection=selection)
        if self.logits_observer is not None:
            if state.logits is None:
                raise RuntimeError("selected logits missing from projection")
            self.logits_observer(state.logits.detach())
            if (not self.return_full_logits and not getattr(self, "_pipeline_return_logits", False)
                    and self.vocab_runtime is not None and self.vocab_runtime.vocab.stream_lm_head):
                state.logits = None
        if state.logits is not None:
            self._trace("logits", None, state.logits)
        return state

    def close(self):
        if self._owned_kv_manager is not None:
            self._owned_kv_manager.close()
            self._owned_kv_manager = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
        return False
