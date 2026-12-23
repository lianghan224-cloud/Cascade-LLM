"""Llama-3.1 8B/70B matrix-wise decode executor."""

from collections.abc import Mapping
from .dense_state import DenseExecutionState as DecodeState
import math

import torch
import torch.nn.functional as F

from .kv.api import RequestKVCacheV1
from .kv.ready import capture_query_readiness
from .kv.ragged_api import RaggedBatchKVCache
from .kv.runtime import PagedKVRuntime
from .providers.generic_cuda import deterministic_lm_head
from .vocab import deterministic_topk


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


def _repeat_kv(hidden_states, groups):
    if groups == 1:
        return hidden_states
    return hidden_states.repeat_interleave(groups, dim=1)




class Llama31DecodeExecutor:
    """Stateful callbacks consumed by :class:`DoubleBufferRuntime`.

    This implementation targets an unpadded batch whose requests have the
    same sequence length. It supports an initial prefill, paged chunked/suffix
    prefill, and subsequent one-token decode calls.
    """

    # Q heads need not span hidden_size for executors admitting an explicit
    # projection width. Model subclasses own the semantic differences.
    _independent_attention_width = False
    _host_llama3_rope = True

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
    ):
        try:
            from transformers.models.llama.modeling_llama import (
                LlamaRotaryEmbedding,
                apply_rotary_pos_emb,
            )
        except ImportError as error:
            raise RuntimeError(
                "transformers is required for the Llama executor"
            ) from error

        if (
            not self._independent_attention_width
            and config.hidden_size % config.num_attention_heads
        ):
            raise ValueError("hidden size is not divisible by attention heads")
        if config.num_attention_heads % config.num_key_value_heads:
            raise ValueError("attention heads are not divisible by KV heads")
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
            block_count = int(
                math.ceil(int(max_cache_length) / float(kv_block_size))
            )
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

    def _requestwise_rms_norm(self, value, weight, epsilon):
        """Use the same RMS reduction shape as one request without slicing heads."""
        cache = self.kv_cache
        if not self.requestwise_linear or not isinstance(cache, RaggedBatchKVCache):
            return _rms_norm(value, weight, epsilon)
        lengths = cache.query_lengths
        if (lengths is None or len(lengths) != len(cache.states)
                or any(type(n) is not int or n < 1 for n in lengths)
                or value.ndim not in (3, 4) or value.shape[:2] != (1, sum(lengths))):
            raise ValueError("request-wise RMSNorm needs positive packed token lengths per request")
        if len(lengths) == 1:
            return _rms_norm(value, weight, epsilon)
        # Input is [1,T,D] or [1,T,H,D]. Keep the resident weight and original
        # FP32 reduction/BF16 cast; CUDA may otherwise pick a width-dependent reduction.
        return torch.cat([_rms_norm(chunk, weight, epsilon)
                          for chunk in value.split(lengths, dim=1)], dim=1)

    def _linear(self, layer_index, operation, hidden_states, weight):
        key = self._matrix_key(layer_index, operation)
        if self.linear_profile_callback is not None:
            self.linear_profile_callback("start", key)
        execute = getattr(weight, "execute", None)
        if not callable(execute):
            def execute(value):
                return _linear(value, weight)

        checker = getattr(self, "_linear_contract", None)
        if checker is not None:
            perform = execute
            def execute(value):
                checker(key, value, weight)
                return perform(value)

        cache = self.kv_cache
        lengths = (cache.query_lengths
                   if self.requestwise_linear and isinstance(cache, RaggedBatchKVCache)
                   else None)
        if lengths is not None and len(lengths) > 1:
            # Keep each request's GEMM shape independent of the other requests.
            # The current streaming slot holds the weights for all these calls.
            if hidden_states.ndim != 3 or hidden_states.shape[:2] != (1, sum(lengths)):
                raise ValueError("request-wise GEMM needs packed ragged activations")
            observer = getattr(self, "_weight_consumer_observer", None)
            chunks = hidden_states.split(lengths, dim=-2)
            outputs = []
            for i, chunk in enumerate(chunks):
                outputs.append(execute(chunk))
                if observer is not None:
                    observer(key, (cache.states[i].request_id,), chunk.numel() // chunk.shape[-1])
            output = torch.cat(outputs, dim=-2)
        else:
            output = execute(hidden_states)
            observer = getattr(self, "_weight_consumer_observer", None)
            if observer is not None:
                base = getattr(cache, "cache", cache)
                states = getattr(base, "states", ()) or ((base.state,) if hasattr(base, "state") else ())
                observer(key, tuple(s.request_id for s in states), hidden_states.numel() // hidden_states.shape[-1])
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
        if output_positions is not None:
            if self.return_full_logits or batch != 1:
                raise ValueError(
                    "selected output positions require packed batch and top-k output"
                )
            output_positions = torch.as_tensor(
                output_positions, dtype=torch.long, device="cpu"
            )
            if (
                output_positions.ndim != 1
                or output_positions.numel() == 0
                or bool((output_positions < 0).any())
                or bool((output_positions >= sequence).any())
            ):
                raise ValueError(
                    "selected output positions must index packed tokens"
                )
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
        return DecodeState(
            hidden_states=hidden,
            position_ids=position_ids,
            output_positions=output_positions,
        )

    def _matrix_key(self, layer_index, operation):
        block = "self_attn" if operation in {
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
        } else "mlp"
        return "model.layers.{}.{}.{}.weight".format(
            layer_index,
            block,
            operation,
        )

    def _start_attention(self, layer_index, state):
        prefix = "model.layers.{}".format(layer_index)
        state.layer_values = {
            "residual": state.hidden_states,
            "normalized": self._requestwise_rms_norm(
                state.hidden_states,
                self.resident[
                    "{}.input_layernorm.weight".format(prefix)
                ],
                self.config.rms_norm_eps,
            ),
        }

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
        query, key = self._rotate(state, query, key, value)
        had_past = self.kv_cache.sequence_length() > 0
        if callable(getattr(self.kv_cache, "attend", None)):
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
            state.hidden_states = (
                values["residual"].to(attention_output.dtype) + attention_output
            )
            self._trace("attention_hidden", layer_index, state.hidden_states)
        elif operation == "gate_proj":
            self._profile_stage("start", "mlp", layer_index)
            prefix = "model.layers.{}".format(layer_index)
            state.layer_values = {
                "residual": state.hidden_states,
                "normalized": self._requestwise_rms_norm(
                    state.hidden_states,
                    self.resident[
                        "{}.post_attention_layernorm.weight".format(prefix)
                    ],
                    self.config.rms_norm_eps,
                ),
            }
            state.layer_values["gate"] = self.activation(
                self._linear(
                    layer_index,
                    operation,
                    state.layer_values["normalized"],
                    weight,
                )
            )
        elif operation == "up_proj":
            state.layer_values["up"] = self._linear(
                layer_index,
                operation,
                state.layer_values["normalized"],
                weight,
            )
        elif operation == "down_proj":
            intermediate = (
                state.layer_values["gate"] * state.layer_values["up"]
            )
            mlp_output = self._linear(
                layer_index, operation, intermediate, weight
            )
            self._trace("mlp", layer_index, mlp_output)
            state.hidden_states = (
                state.layer_values["residual"].to(mlp_output.dtype)
                + mlp_output
            )
            self._trace("hidden", layer_index, state.hidden_states)
            state.layer_values = {}
            self._profile_stage("end", "mlp", layer_index)
        else:
            raise ValueError("unknown Llama operation {}".format(operation))
        return state

    def __call__(self, unit, weights, state):
        if unit.operation == "layer":
            for operation in MATRIX_ORDER:
                key = self._matrix_key(unit.layer_index, operation)
                state = self._execute_matrix(
                    unit.layer_index,
                    operation,
                    weights[key],
                    state,
                )
            return state
        if unit.operation == "qkv":
            for operation in ("q_proj", "k_proj", "v_proj"):
                key = self._matrix_key(unit.layer_index, operation)
                state = self._execute_matrix(
                    unit.layer_index,
                    operation,
                    weights[key],
                    state,
                )
            return state
        if unit.operation == "gate_up":
            for operation in ("gate_proj", "up_proj"):
                key = self._matrix_key(unit.layer_index, operation)
                state = self._execute_matrix(
                    unit.layer_index,
                    operation,
                    weights[key],
                    state,
                )
            return state
        key = self._matrix_key(unit.layer_index, unit.operation)
        return self._execute_matrix(
            unit.layer_index,
            unit.operation,
            weights[key],
            state,
        )

    def _final_norm(self, state):
        return self._requestwise_rms_norm(
            state.hidden_states,
            self.resident["model.norm.weight"],
            self.config.rms_norm_eps,
        )

    def _resident_logits(self, hidden):
        weight = self.resident["lm_head.weight"]
        if hidden.is_cuda:
            return deterministic_lm_head(hidden, weight)
        return _linear(hidden, weight).float()

    def finish(self, state):
        normalized = self._final_norm(state)
        self._trace("final_norm", None, normalized)
        selected = state.output_positions is not None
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
                state.logits = self._resident_logits(lm_head_input)
                state.topk_values, state.topk_indices = deterministic_topk(
                    state.logits if selected else state.logits[:, -1:, :],
                    min(self.top_k, self.config.vocab_size),
                )
            else:
                result = self.vocab_runtime.lm_head_topk(
                    lm_head_input,
                    top_k=self.top_k,
                    return_full_logits=(self.return_full_logits or self.logits_observer is not None),
                )
                state.topk_values = (
                    result["values"] if selected else result["values"][:, -1:, :]
                )
                state.topk_indices = (
                    result["indices"] if selected else result["indices"][:, -1:, :]
                )
                state.logits = result["logits"]
        finally:
            self._profile_stage("end", "lm_head", None)
        if self.logits_observer is not None:
            if state.logits is None:
                raise RuntimeError("selected logits missing from projection")
            self.logits_observer(state.logits.detach())
            if not self.return_full_logits and self.vocab_runtime is not None and self.vocab_runtime.vocab.stream_lm_head:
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
