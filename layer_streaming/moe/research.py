"""Sparse model research entries. No production admission or automatic fallback."""
import torch

from ..adapter import ExecutionPolicy, WeightFormat, _config_value
from ..attention.paged.reference import ReferencePagedExactBackend
from ..attention.paged.workspace import PagedWorkspaceShape
from ..checkpoint import CheckpointManifest
from ..kv.errors import KVUnsupportedError
from ..kv.policy import KVPolicy
from ..kv.ragged_api import RaggedBatchKVCache
from ..kv.runtime import PagedKVRuntime
from ..llama31 import Llama31DecodeExecutor
from ..qwen3 import Qwen3DecodeExecutor
from .adapters import Qwen3MoeModelAdapter
from .backends import ExpertWeights, NaiveExpertBackend
from .cpu_eager_reference import TinyCPUEagerReference, registry as eager_registry
from .dispatch import ExpertDispatcher
from .olmoe_engine import SparseMoEStreamingEngine, execute_sparse_layers
from .routing import Router

REFERENCE = ReferencePagedExactBackend.name
MAX_CPU_BYTES = 128 << 20


def geometry(config):
    g = Qwen3MoeModelAdapter().build_geometry(config)
    if (g.hidden_act != "silu" or g.head_dim % 2 or g.num_attention_heads % g.num_key_value_heads
            or _config_value(config, "partial_rotary_factor", 1.0) != 1.0
            or _config_value(config, "attention_dropout", 0) or _config_value(config, "mlp_bias", False)
            or _config_value(config, "quantization_config", None) is not None
            or any(x != "full_attention" for x in (_config_value(config, "layer_types", ()) or ()))):
        raise ValueError("unsupported Qwen3-MoE semantics or geometry")
    rope = _config_value(config, "rope_parameters", None)
    if rope is not None and (not isinstance(rope, dict) or set(rope) - {"rope_type", "rope_theta"}
            or rope.get("rope_type") != "default" or rope.get("rope_theta") != g.rope_theta):
        raise ValueError("unsupported or inconsistent Qwen3-MoE RoPE parameters")
    return g


def require_bf16(policy):
    if (policy.quantization is not None or policy.weight_format != WeightFormat.BF16
            or any(x != "bfloat16" for x in (policy.embedding_dtype, policy.lm_head_dtype, policy.norm_dtype))):
        raise KVUnsupportedError("Qwen3-MoE research requires unquantized BF16")


class Qwen3MoeAttentionExecutor(Qwen3DecodeExecutor):
    """Same per-head Q/K norm, CPU-formed RoPE and paged attention as dense Qwen3."""

    def __init__(self, config, resident, **kwargs):
        # Validate the actual family, never spoof model_type to enter the dense path.
        geometry(config)
        Llama31DecodeExecutor.__init__(self, config, resident, **kwargs)


    def _build_rotary_embedding(self, factory, device):
        # HF 5 removed the device keyword and moved theta into rope_parameters.
        # Normalize default RoPE on a private copy and keep construction on CPU
        # exactly as in the pre-5 Qwen3 implementation.
        import copy
        import inspect
        if "device" in inspect.signature(factory).parameters:
            return super()._build_rotary_embedding(factory, device)
        cfg = copy.copy(self.config)
        cfg.rope_parameters = {"rope_type": "default", "rope_theta": geometry(cfg).rope_theta}
        with torch.device("cpu"):
            rotary = factory(config=cfg)
        return rotary.to(device=device)


class Qwen3MoeResearchStreamingEngine(SparseMoEStreamingEngine):
    """Unqualified single-request GPU assembly with explicit reference attention.

    Weight slots, expert transfer, cache, scheduler, dispatch, and layer execution
    use exactly the existing sparse engine. Not selectable by production services.
    """
    # Keep strong owners when a device/stream fence fails. Never replay the tick or
    # return unproven slots to any pool. The explicit caller can retry close.
    _quarantined = set()
    adapter_type = Qwen3MoeModelAdapter
    attention_executor_type = Qwen3MoeAttentionExecutor
    research_reference = True

    @staticmethod
    def _attention_plan(config, policy, max_context_tokens, attention_backend, prefill_backend):
        g = geometry(config)
        if (attention_backend, prefill_backend) != (REFERENCE, REFERENCE):
            raise KVUnsupportedError("explicit reference_paged_exact required for both phases; Native is not qualified")
        require_bf16(policy)
        shape = PagedWorkspaceShape(1, max_context_tokens, g.num_attention_heads,
                                    g.num_key_value_heads, g.head_dim, 16, "bf16", 2)
        reserve = ReferencePagedExactBackend().estimate_workspace_shape(shape).bytes
        return KVPolicy(attention_backend=REFERENCE, page_size=16), int(reserve)

    @classmethod
    def _bounded_attention_plan(cls, config, policy, context, prefill_tokens, decode, prefill):
        kv, provider = cls._attention_plan(config, policy, context, decode, prefill)
        if type(prefill_tokens) is not int or not 1 <= prefill_tokens <= context:
            raise ValueError("Prefill token budget must fit the private request context")
        g = geometry(config)
        # The provider reports zero *persistent* scratch. Its reference loops retain
        # the output for every query, two FP32 page tiles and a reduction accumulator.
        # Full-vocab traces and streamed head conversion are live at finish as well.
        output = prefill_tokens * g.num_attention_heads * g.head_dim * 2
        page_scratch = (4 * 16 * g.head_dim + 4 * g.head_dim + 4 * 16) * 4
        head = prefill_tokens * g.vocab_size * (2 + 4 + 4)
        return kv, provider + output + page_scratch + head

    def __init__(self, *args, **kwargs):
        if kwargs.get("phased_service") is not None or kwargs.get("kv_runtime") is not None:
            raise KVUnsupportedError("Qwen3-MoE GPU research supports only private B1 reference KV")
        super().__init__(*args, **kwargs)


    def close(self):
        if self.closed:
            return
        try:
            torch.cuda.synchronize(self.device)
        except BaseException:
            self._quarantined.add(self)
            self.run = self._reject_quarantined
            raise
        super().close()
        self._quarantined.discard(self)

    @staticmethod
    def _reject_quarantined(*args, **kwargs):
        raise RuntimeError("quarantined research engine cannot submit another model step")


class _CPUBlock:
    def __init__(self, layer, sidecar, weights, observer):
        self.router = Router(sidecar.moe_config, weights[sidecar.router_names_by_layer[layer]])
        self.dispatcher = ExpertDispatcher(sidecar.moe_config.num_experts)
        self.backend = NaiveExpertBackend()
        self.experts = {}
        roles = sidecar.execution_plan.weights
        for i in range(sidecar.moe_config.num_experts):
            params = {roles[t.weight_name].role: weights[t.weight_name]
                      for t in sidecar.expert_unit(layer, i).tensors}
            self.experts[i] = ExpertWeights(params["mlp_gate"], params["mlp_up"], params["mlp_down"])
        self.layer = layer
        self.observer = observer

    def __call__(self, hidden, *, requestwise_decode=False):
        routed = self.router(hidden, singleton_matmuls=requestwise_decode)
        plan = self.dispatcher(routed)
        rows = self.dispatcher.dispatch_hidden(hidden, plan)
        outputs = self.backend.execute(rows, plan, self.experts)
        mixed = self.dispatcher.combine_olmoe_ordered(outputs, plan, routed.expert_ids.flatten().tolist(),
                                                      output_dtype=hidden.dtype).reshape_as(hidden)
        if self.observer is not None:
            self.observer(self.layer, "ids", routed.expert_ids)
            self.observer(self.layer, "weights", routed.expert_weights)
            self.observer(self.layer, "experts", mixed)
        return mixed, routed.router_logits


class TinyQwen3MoeReference:
    """Bounded BF16 CPU research runner. Each step is one packed tick, not a service.

    A failed tick poisons the session; the caller must close it, never replay it.
    """
    def __init__(self, checkpoint, *, max_context_tokens=32, max_requests=2, observer=None,
                 attention_backend=TinyCPUEagerReference.name):
        from safetensors import safe_open
        from ..model_config import load_local_model_config
        if attention_backend not in (TinyCPUEagerReference.name, REFERENCE):
            raise ValueError("unsupported explicit tiny CPU reference provider")
        config = load_local_model_config(checkpoint)
        g = geometry(config)
        if not 1 <= max_context_tokens <= min(256, g.max_position_embeddings) or not 1 <= max_requests <= 4:
            raise ValueError("tiny research request/context limit exceeded")
        policy = ExecutionPolicy.from_config(config)
        require_bf16(policy)
        adapter = Qwen3MoeModelAdapter()
        moe = adapter.build_moe_config(config, policy)
        e, h, d = moe.num_experts, g.hidden_size, g.head_dim
        weight_lower_bound = 2 * (g.vocab_size * h + g.num_hidden_layers * (
            3 * e * h * moe.expert_intermediate_size + 2 * h * d * (g.num_attention_heads + g.num_key_value_heads)))
        kv_bytes = 4 * g.num_hidden_layers * max_requests * ((max_context_tokens + 15) // 16) * 16 * g.num_key_value_heads * d
        if weight_lower_bound > MAX_CPU_BYTES or kv_bytes > MAX_CPU_BYTES:
            raise ValueError("tiny CPU research limited to 128 MiB each for weights and KV")
        sidecar = adapter.build_moe_plan(config, policy)
        plan = sidecar.execution_plan
        if plan.host_arena_bytes > MAX_CPU_BYTES:
            raise ValueError("tiny CPU research weights exceed 128 MiB")
        adapter.validate_checkpoint(checkpoint, config, policy).raise_for_error()
        manifest = CheckpointManifest.from_path(checkpoint, aliases=plan.aliases)

        class Weights(dict):
            device = torch.device("cpu")

        self.weights = Weights()
        for name, spec in plan.weights.items():
            if spec.alias_of is None:
                with safe_open(manifest.tensors[name].file, framework="pt", device="cpu") as f:
                    self.weights[name] = f.get_tensor(name)
        for name, spec in plan.weights.items():
            if spec.alias_of:
                self.weights[name] = self.weights[spec.alias_of]
        by_id = {u.unit_id: u for u in plan.units}
        self.units = tuple(tuple(by_id[u] for u in sidecar.attention_unit_ids_by_layer[layer])
                           for layer in range(g.num_hidden_layers))
        self.blocks = tuple(_CPUBlock(i, sidecar, self.weights, observer) for i in range(g.num_hidden_layers))
        self.manager = PagedKVRuntime(g.num_hidden_layers, g.num_attention_heads, g.num_key_value_heads, d,
                                     max_requests * ((max_context_tokens + 15) // 16), page_size=16,
                                     dtype=torch.bfloat16, device="cpu", allow_reference=True,
                                     policy=KVPolicy(attention_backend=attention_backend), prefill_backend=attention_backend,
                                     provider_registry=eager_registry() if attention_backend==TinyCPUEagerReference.name else None)
        self.context, self.width = max_context_tokens, max_requests
        self.config = config
        self.observer = observer
        self.states = {}
        self.failed = False

    @torch.inference_mode()
    def step(self, rows):
        if self.failed:
            raise RuntimeError("closed or failed tiny MoE session")
        if not rows or any(type(key) is not int or type(ids) not in (list, tuple) or not ids
                           or any(type(t) is not int or not 0 <= t < self.config.vocab_size for t in ids)
                           for key, ids in rows.items()):
            raise ValueError("expected nonempty request ID to token sequence mapping")
        if len(self.states.keys() | rows.keys()) > self.width:
            raise ValueError("tiny research request budget exceeded")
        starts = [self.states[k].sequence_length if k in self.states else 0 for k in rows]
        lengths = tuple(map(len, rows.values()))
        if any(s+n > self.context for s, n in zip(starts, lengths)):
            raise ValueError("context budget exceeded")
        try:
            for k in rows:
                if k not in self.states:
                    self.states[k] = self.manager.create_request(self.context, request_id=k)
            cache = RaggedBatchKVCache.legacy(self.manager, tuple(self.states[k] for k in rows)).set_work_item(lengths)
            tokens = torch.tensor([[t for ids in rows.values() for t in ids]], dtype=torch.long)
            positions = torch.tensor([[p for s,n in zip(starts,lengths) for p in range(s,s+n)]], dtype=torch.long)
            with Qwen3MoeAttentionExecutor(self.config, self.weights, kv_cache=cache,
                                           return_full_logits=True, requestwise_linear=True,
                                           trace_callback=(None if self.observer is None else
                                               lambda stage, layer, value: self.observer(layer, stage, value)
                                               if stage == "attention" else None)) as executor:
                state = executor.begin(tokens, position_ids=positions)
                def run_units(executor, state, *, units):
                    for unit in units:
                        state = executor(unit, self.weights, state)
                    return state
                state = execute_sparse_layers(executor, state, self.units, run_units, self.weights,
                                              self.blocks, len(rows)>1 and all(starts) and all(n == 1 for n in lengths))
                logits = executor.finish(state).logits[0]
                return dict(zip(rows, logits.split(lengths)))
        except BaseException:
            self.failed = True
            raise

    def close(self):
        self.failed = True
        for state in tuple(self.states.values()):
            self.manager.release(state)
        self.states.clear()
        self.manager.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def main():
    import argparse
    import json
    parser = argparse.ArgumentParser(description="Qwen3-MoE tiny BF16 paged CPU reference, not GPU acceptance")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--tokens", type=int, nargs="+", required=True)
    parser.add_argument("--decode", type=int, nargs="*", default=[])
    parser.add_argument("--attention", choices=(REFERENCE, TinyCPUEagerReference.name), default=TinyCPUEagerReference.name)
    options = parser.parse_args()
    with TinyQwen3MoeReference(options.checkpoint, max_requests=1,
                               max_context_tokens=len(options.tokens)+len(options.decode), attention_backend=options.attention) as model:
        logits = [model.step({1: options.tokens})[1][-1]]
        logits.extend(model.step({1: [token]})[1][-1] for token in options.decode)
        print(json.dumps({"device": "cpu", "provider": options.attention, "greedy": [int(x.argmax()) for x in logits],
                          "gpu_qualified": False}))


if __name__ == "__main__":
    main()
