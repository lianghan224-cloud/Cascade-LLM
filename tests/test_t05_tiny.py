"""Two Tiny Dense executors, four physical compute/attention combinations.

The local CPU registry supplies a Torch page writer. All four arms call the
actual budgeted Gather, model executor and PyTorch attention implementation.
This does not establish the CUDA kernel choice or a production entitlement.
"""
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import torch
from torch.nn import functional as F
from transformers import LlamaConfig, LlamaForCausalLM

from layer_streaming import Llama31DecodeExecutor, Qwen3DecodeExecutor, run_batch_work_item
from layer_streaming.attention.paged.bucketed_sdpa import capture_bucketed_sdpa
from layer_streaming.attention.paged.dispatcher import PagedAttentionRegistry
from layer_streaming.attention.paged.native_varlen_research import NativeVarlenResearchPlan, SDPA
from layer_streaming.attention.paged.reference import GatherSDPAPrefillBackend, LegacyGatherSDPAReferenceBackend
from layer_streaming.attention_target import AttentionTarget
from layer_streaming.batch_schedule import WorkItemMeta
from layer_streaming.dense_compute import PACKED_LIVE_ROWS, capture_gemm_shapes
from layer_streaming.diagnostic_taps import diagnostic_taps
from layer_streaming.kv import PagedKVRuntime, RaggedBatchKVCache
from layer_streaming.kv.kernel_backend import TorchPagedKVKernelBackend
from layer_streaming.kv_policy import KVPolicy
from layer_streaming.providers.base import PagedProviderBundle
from layer_streaming.qwen3 import Qwen3ModelAdapter
from tests.test_phased_qwen import CONFIG
from tests.test_tiny_ragged_batch_e2e import ResidentCPUModelRuntime, ResidentWeights


# phase, request order, submitted rows, emitting indices, actual bucket indices.
# Owner 7 finishes its prompt early. All other owners have a single-token
# Prefill suffix. The short owner's Decode later shares a step with long ones.
STEPS = (
    ("prefill", (41,7,93,11), (15,5,16,17), (), ((1,), (0,2,3))),
    ("prefill", (11,7,41,93), (6,3,5,6), (1,), ((1,), (0,2,3))),
    ("prefill", (93,11,41), (1,1,1), (0,1,2), ((0,1,2),)),
    ("decode", (41,93,7,11), (1,1,1,1), (0,1,2,3), ((2,), (0,1,3))),
    ("decode", (11,93,41), (1,1,1), (0,1,2), ((0,1,2),)),
)


class _CPUGather(LegacyGatherSDPAReferenceBackend):
    """Private CPU bridge to both implementations of the Dense provider."""
    name = "tiny_test_gather"

    def __init__(self, bucketed):
        self.receipts = []
        self.execution = NativeVarlenResearchPlan(
            target=AttentionTarget("sm89"), provider=SDPA, device_index=0, geometry=(4,2,8),
            page_size=16, max_batch_requests=4, max_visible_length=48, max_prefill_tokens=17,
            max_prefill_batch_tokens=68, workspace_bytes=16 << 20,
            attention_mode="bucketed_sdpa" if bucketed else "requestwise").execution

    def _execute(self, request, phase):
        budget = (self.execution.prefill_required_bytes if phase == "prefill"
                  else self.execution.decode_reserved_bytes)
        run = GatherSDPAPrefillBackend().prepare_budgeted_dense(
            request, budget, phase=phase, execution=self.execution)
        result = run()
        self.receipts.append((request.query_positions.tolist(), result.provider_metrics))
        return result


def model(cls):
    dims = dict(num_attention_heads=4, num_key_value_heads=2, head_dim=8, num_hidden_layers=2,
                intermediate_size=64, vocab_size=64, max_position_embeddings=64, tie_word_embeddings=False)
    if cls is Llama31DecodeExecutor:
        cfg = LlamaConfig(hidden_size=32, **dims)
        return cfg, ResidentWeights(LlamaForCausalLM(cfg).bfloat16().eval().state_dict())
    cfg = SimpleNamespace(**(CONFIG | dims | dict(hidden_size=48)))
    weights = ResidentWeights()
    for spec in Qwen3ModelAdapter().enumerate_weights(cfg):
        data = torch.ones(spec.logical_shape) if spec.role == "norm" else .06*torch.randn(spec.logical_shape)
        if spec.key.endswith("q_norm.weight"):
            data = torch.linspace(.6, 1.3, cfg.head_dim)
        elif spec.key.endswith("k_norm.weight"):
            data = torch.linspace(1.2, .65, cfg.head_dim)
        weights[spec.key] = data.bfloat16()
    return cfg, weights


class TinyFourArms(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def check_rotary(self, ex, layer, linear, points, positions):
        # Build Q/K directly from the GEMM output, including the Qwen per-head
        # normalization. Independent positions come from the submitted tokens.
        angles = torch.tensor(positions, dtype=torch.float32)[:, None]*ex.rotary.inv_freq[None]
        angles = torch.cat((angles, angles), dim=-1)
        prefix = f"model.layers.{layer}.self_attn."
        for name, heads in (("q",4), ("k",2)):
            x = linear[prefix+name+"_proj.weight"].view(1, -1, heads, 8).transpose(1, 2)
            if isinstance(ex, Qwen3DecodeExecutor):
                rms = torch.rsqrt(x.float().square().mean(-1, keepdim=True)+ex.config.rms_norm_eps)
                x = (x.float()*rms).bfloat16()*ex.resident[prefix+name+"_norm.weight"]
            self.assertTrue(torch.equal(points[layer, name+"_pre_rope"], x))
            rotated = torch.cat((-x[...,4:], x[...,:4]), dim=-1)
            expected = x*angles.cos().bfloat16()+rotated*angles.sin().bfloat16()
            self.assertTrue(torch.equal(points[layer, name+"_post_rope"], expected))

    def step(self, ex, runtime, backend, states, history, cursors, item, packed, bucketed):
        phase, owners, lengths, selected, physical = item
        if not bucketed:
            physical = tuple((i,) for i in range(len(owners)))
        cache = ex.kv_cache = RaggedBatchKVCache(self.kv, [states[i] for i in owners])
        cache.use_sdpa_projection = True
        cache.output_request_indices = selected
        positions = [range(cursors[i], cursors[i]+q) for i,q in zip(owners, lengths)]
        tokens = [tuple((i*7+pos*13)%64 for pos in pp) for i,pp in zip(owners, positions)]
        flat = [p for pp in positions for p in pp]
        meta = cache.work_item_meta = WorkItemMeta.capture(phase, cache.states, lengths, positions)
        points, linear, visible = {}, {}, {}
        observer, calls, gemms, head, logits, hidden = [], [], [], [], [], []
        real_sdpa, real_linear = F.scaled_dot_product_attention, F.linear

        def sdpa(q, k, v, **options):
            y = real_sdpa(q, k, v, **options)
            calls.append((q,k,v,y))
            return y

        def project(x, w, *args, **kwargs):
            y = real_linear(x, w, *args, **kwargs)
            if w is ex.resident["lm_head.weight"]:
                head.append(y.clone())
            return y

        def tensor_point(name, *, tensor=None, **info):
            if name in ("q_pre_rope","k_pre_rope","q_post_rope","k_post_rope","v","attention_out"):
                self.assertEqual(info["start_positions"], meta.starts)
                points[info["layer"],name] = tensor.clone()
            if name in ("kv_visible_k", "kv_visible_v"):
                visible[info["layer"],info["owner_ids"][0],name[-1]] = tensor.clone()

        ex.linear_trace_callback = lambda name,x,w,y: linear.update({name:y.clone()})
        ex.trace_callback = lambda stage,layer,x: hidden.append(x.clone()) if stage == "final_norm" else None
        ex.logits_observer = logits.append
        backend.receipts.clear()
        with (patch.object(F, "scaled_dot_product_attention", sdpa), patch.object(F, "linear", project),
              capture_bucketed_sdpa(lambda row,*args: observer.append(row)), diagnostic_taps(tensor_point),
              capture_gemm_shapes(gemms.append)):
            outputs = run_batch_work_item(ex, runtime, owners, tokens, positions)

        layers = ex.config.num_hidden_layers
        self.assertEqual(len(calls), len(physical)*layers)
        self.assertEqual(len(observer), len(calls) if bucketed else 0)
        self.assertEqual(len(backend.receipts), layers)
        self.assertEqual([r["m"] for r in gemms if r["operation"] == "q_proj"],
                         ([sum(lengths)] if packed else list(lengths))*layers)
        self.assertEqual(len(head), int(bool(selected)) if packed else len(selected))
        for layer, (observed_positions, receipt) in enumerate(backend.receipts):
            self.assertEqual(observed_positions, flat)
            self.assertEqual(receipt["phase"], phase)
            self.assertEqual(receipt["attention_operator_calls"], len(physical))
            if bucketed:
                self.assertEqual(receipt["attention_batch_sizes"], tuple(map(len, physical)))
            self.check_rotary(ex, layer, linear, points, flat)
            for i, rid in enumerate(owners):
                start = sum(lengths[:i])
                for name, point in (("k","k_post_rope"), ("v","v")):
                    chunk = points[layer,point][:,:,start:start+lengths[i]]
                    key = layer,rid,name
                    history[key] = torch.cat([history[key], chunk], 2) if key in history else chunk
                    self.assertTrue(torch.equal(visible[key], history[key]))
            for slot, indices in enumerate(physical):
                call = layer*len(physical)+slot
                q,k,v,y = calls[call]
                self.assertEqual(q.shape, (len(indices),4,max(lengths[i] for i in indices),8))
                self.assertEqual(k.shape, (len(indices),4,max(meta.sequence_lengths[i] for i in indices),8))
                self.assertEqual(v.shape, k.shape)
                if bucketed:
                    self.assertEqual(observer[call]["owner_ids"], tuple(owners[i] for i in indices))
                    self.assertEqual(observer[call]["positions"], tuple(cursors[owners[i]] for i in indices))
                    self.assertEqual(observer[call]["phase"], phase)
                for row, i in enumerate(indices):
                    start = sum(lengths[:i])
                    part = slice(start, start+lengths[i])
                    self.assertTrue(torch.equal(q[row,:,:lengths[i]], points[layer,"q_post_rope"][0,:,part]))
                    self.assertTrue(torch.equal(y[row,:,:lengths[i]], points[layer,"attention_out"][0,:,part]))
                    for name, data in (("k",k), ("v",v)):
                        expected = history[layer,owners[i],name][0].repeat_interleave(2, dim=0)
                        self.assertTrue(torch.equal(data[row,:,:meta.sequence_lengths[i]], expected))
        for rid, length in zip(owners, lengths):
            cursors[rid] += length
            self.assertEqual(states[rid].sequence_length, cursors[rid])
        self.assertEqual([r for r in outputs if outputs[r] is not None], [owners[i] for i in selected])
        self.assertEqual(len(logits), 1)
        actual = logits[0]
        self.assertEqual(actual.shape, (1,len(selected),64))
        self.assertEqual(actual.dtype, torch.float32)
        if selected:
            bf16 = torch.cat(head, dim=0)
            self.assertEqual(bf16.dtype, torch.bfloat16)
            self.assertTrue(torch.equal(actual[0], bf16.float()))
            fp32 = real_linear(hidden[0].float(), ex.resident["lm_head.weight"].float())
            torch.testing.assert_close(actual, fp32, rtol=.004, atol=.0001)
            for row, i in enumerate(selected):
                self.assertEqual(int(outputs[owners[i]][1][0]), int(actual[0,row].argmax()))
        return actual.clone()

    def arm(self, cls, config, weights, packed, bucketed):
        registry = PagedAttentionRegistry()
        backend = _CPUGather(bucketed)
        registry.register(PagedProviderBundle(backend.name, backend, TorchPagedKVKernelBackend()))
        with PagedKVRuntime(layer_count=2, num_query_heads=4, num_kv_heads=2, head_dim=8,
                page_count=16, page_size=16, dtype=torch.bfloat16, device="cpu", allow_reference=True,
                provider_registry=registry, policy=KVPolicy(attention_backend=backend.name),
                prefill_backend=backend.name) as kv:
            self.kv = kv
            states = {rid:kv.create_request(48, request_id=rid) for rid in STEPS[0][1]}
            runtime = ResidentCPUModelRuntime(weights)
            history, cursors = {}, dict.fromkeys(states, 0)
            with cls(config, weights, top_k=3, kv_cache=kv, requestwise_linear=not packed,
                     dense_compute_mode=PACKED_LIVE_ROWS if packed else None) as ex:
                rows = [self.step(ex, runtime, backend, states, history, cursors, item, packed, bucketed)
                        for item in STEPS]
            routing = kv.dispatcher.routing_summary()
            self.assertEqual((routing["total_calls"], routing["fallback_calls"]), (2*len(STEPS),0))
            for state in states.values():
                kv.release(state)
            self.assertEqual(kv.page_pool.allocated_pages, 0)
        return torch.cat(rows, dim=1)

    def test_both_families_all_four_arms(self):
        for cls in (Llama31DecodeExecutor, Qwen3DecodeExecutor):
            with torch.random.fork_rng(devices=[]), torch.inference_mode():
                torch.random.default_generator.manual_seed(502)
                config, weights = model(cls)
                for arm, packed, bucketed in (("A",False,False), ("B",True,False),
                                               ("C",False,True), ("D",True,True)):
                    with self.subTest(executor=cls.__name__, arm=arm):
                        rows = self.arm(cls, config, weights, packed, bucketed)
                        self.assertEqual(rows.shape, (1,11,64))
                        if arm == "A":
                            baseline = rows
                        else:
                            torch.testing.assert_close(rows, baseline, atol=.025, rtol=.02)
