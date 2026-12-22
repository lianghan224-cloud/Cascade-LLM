"""Research-only observer for a single, isolated B1 Generic correctness process.

No CUDA query at import/construction. On an assigned GPU we deliberately read back
small page metadata and resolve unique CUDA events. This is NOT a timing path.
No changes to kernels, dispatch policies, or production metrics.
"""
from contextlib import ExitStack, contextmanager
import hashlib
import math
import threading
from unittest.mock import patch

import torch

from layer_streaming.attention_target import AttentionTarget
from layer_streaming.attention.paged.abi import DevicePagedAttentionInput
from layer_streaming.attention.paged.dispatcher import PagedAttentionDispatcher
from layer_streaming.attention.paged.reference import GatherSDPAPrefillBackend, ReferencePagedExactBackend
from layer_streaming.providers.generic_cuda.cuda_source import PAGED_ATTENTION_CUDA_SOURCE
from layer_streaming.providers.generic_cuda.nvrtc import CUDAKernelModule
from layer_streaming.providers.generic_cuda.paged_attention import GenericCUDAPagedAttentionBackend

from collections import Counter
from torch.utils._python_dispatch import TorchDispatchMode


class _LeafOps(TorchDispatchMode):
    """Counts ATen ops reached by original Prefill, not inferred GPU instructions."""
    def __init__(self):
        super().__init__()
        self.counts = Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        self.counts[str(func)] += 1
        return out


PREFILLS = {"gather_sdpa_prefill": GatherSDPAPrefillBackend, "reference_paged_exact": ReferencePagedExactBackend}
SOURCE_SHA256 = hashlib.sha256(PAGED_ATTENTION_CUDA_SOURCE.encode()).hexdigest()
_PROCESS_HOOK = threading.Lock()


def _check(ok, msg):
    if not ok:
        raise ValueError("Generic route evidence: " + msg)


def _ints(t, label):
    _check(t.dtype == torch.int32 and t.ndim == 1 and t.is_contiguous(), label + " requires contiguous int32")
    return t.detach().cpu().tolist()


def inspect_request(req, *, phase, query_len, sequence_len):
    """Explicit host-side *diagnostic* audit, never the production ABI validator."""
    b, s = req.batch_view, req.selected_pages
    _check(b.batch_size == 1 and req.page_size == b.page_size == 16, "B1, page 16 only")
    _check(req.kv_dtype == req.output_dtype == "bf16" and req.query.dtype == torch.bfloat16, "BF16 only")
    _check(req.causal is True and type(req.num_query_heads) is int and type(req.num_kv_heads) is int
           and req.num_kv_heads > 0 and req.num_query_heads % req.num_kv_heads == 0, "causal MHA/GQA")
    _check(0 < req.head_dim <= 256 and req.num_query_heads > 0 and math.isfinite(req.softmax_scale)
           and req.softmax_scale > 0, "invalid head geometry or scaling")
    _check(phase in ("prefill", "decode") and type(query_len) is int and type(sequence_len) is int and
           0 < query_len <= sequence_len and ((phase == "prefill" and query_len == sequence_len)
           or (phase == "decode" and query_len == 1 and sequence_len > 1)), "wrong phase/length geometry")
    _check(tuple(req.query.shape) == (query_len, req.num_query_heads, req.head_dim), "wrong query geometry")
    _check(b.host_query_lengths == (query_len,) and b.host_sequence_lengths == (sequence_len,)
           and _ints(b.query_lengths, "query lengths") == [query_len]
           and _ints(b.sequence_lengths, "sequence lengths") == [sequence_len], "length snapshot mismatch")
    _check(_ints(b.query_indptr, "query indptr") == [0, query_len] and
           _ints(b.query_positions, "positions") == list(range(sequence_len - query_len, sequence_len)), "wrong absolute positions")
    _check(s.exact is True, "approximate selection is outside this dense qualification")
    full = (sequence_len + 15) // 16
    counts = [min(16, sequence_len - i*16) for i in range(full)]
    _check(_ints(s.block_table_indptr, "selected indptr") == [0, full] and
           _ints(b.block_table_indptr, "original indptr") == [0, full], "incomplete block coverage")
    logical = _ints(s.logical_block_ids, "logical IDs")
    physical_ids = _ints(s.flat_page_ids, "selected physical IDs")
    valid = _ints(s.page_valid_tokens, "page valid tokens")
    owner_logical = _ints(b.flat_logical_block_ids, "original logical IDs")
    owner_physical = _ints(b.flat_block_table, "original page table")
    owner_valid = _ints(b.flat_page_valid_tokens, "original valid tokens")
    _check(sorted(logical) == sorted(owner_logical) == list(range(full)) and
           len(physical_ids) == len(owner_physical) == len(valid) == len(owner_valid) == full and
           len(set(physical_ids)) == full and min(physical_ids) >= 0,
           "incomplete or aliased dense logical/physical page table")
    _check(dict(zip(logical, physical_ids)) == dict(zip(owner_logical, owner_physical)), "selected pages differ from batch mapping")
    _check([dict(zip(logical, valid))[i] for i in range(full)] == counts and
           [dict(zip(owner_logical, owner_valid))[i] for i in range(full)] == counts and
           _ints(b.tail_valid_tokens, "tail") == [counts[-1]], "invalid tail or visible length")
    device_view = isinstance(req, DevicePagedAttentionInput)
    blocks = s.physical_slot_tensor if device_view else s.flat_page_ids
    slots = _ints(blocks, "physical slots")
    shape = tuple(req.key_pool_view.shape)
    _check(len(shape) == 4 and shape[1:] == (req.num_kv_heads, 16, req.head_dim)
           and tuple(req.value_pool_view.shape) == shape and req.key_pool_view.is_contiguous()
           and req.value_pool_view.is_contiguous() and req.key_pool_view.dtype == req.value_pool_view.dtype == torch.bfloat16,
           "invalid packed HND pool")
    _check(len(slots) == full and len(set(slots)) == full and min(slots) >= 0 and max(slots) < shape[0],
           "invalid executable physical slot")
    if device_view:
        _check(s.selection_count == full and bool(torch.all(s.valid_mask)) and bool(torch.all(s.location_flags == 1)) and not bool(torch.any(s.error_state_tensor))
               and torch.equal(s.expected_generations, s.current_generations)
               and torch.equal(s.expected_epochs, s.current_epochs), "stale or invalid device-selected pages")
    return dict(layer=b.layer, view="device" if device_view else "host_v1",
                query_len=query_len, sequence_len=sequence_len, kv_heads=req.num_kv_heads,
                query_heads=req.num_query_heads, head_dim=req.head_dim, softmax_scale=req.softmax_scale,
                logical_blocks=logical, page_ids=physical_ids, physical_slots=slots, valid_tokens=valid)



def _visible_layer0_inputs(req, meta):
    """Snapshot only live tokens, never materialize padded/repeated heads on device.

    meta must come from inspect_request for this very request. The provider sees
    packed Q, and physical KV slots not necessarily equal to descriptor page IDs.
    Sort by logical block for comparison with chronological HF cache contents.
    Returned independent CPU tensors cannot influence later execution.
    """
    _check(meta["layer"] == 0, "post-RoPE diagnostic is scope-limited to layer 0")
    blocks = sorted(zip(meta["logical_blocks"], meta["physical_slots"], meta["valid_tokens"]))
    def host(x):
        return x.detach().to(device="cpu", copy=True).contiguous()
    q = host(req.query.transpose(0, 1)).unsqueeze(0)
    def gather(pool):
        chunks = [host(pool[slot, :, :valid, :]) for _, slot, valid in blocks]
        return torch.cat(chunks, dim=1).unsqueeze(0)
    k, v = gather(req.key_pool_view), gather(req.value_pool_view)
    _check(tuple(k.shape) == tuple(v.shape) ==
           (1, req.num_kv_heads, meta["sequence_len"], req.head_dim), "visible K/V snapshot shape")
    return q, k, v


def _route_ok(decision, metrics, phase, prefill_provider, target=AttentionTarget()):
    provider = prefill_provider if phase == "prefill" else "generic_cuda"
    workload = "full_prefill" if phase == "prefill" else "decode"
    expected_ref = phase == "prefill" and provider == "reference_paged_exact"
    _check(decision.get("requested") == "generic_cuda" and decision.get("selected") == provider
           and decision.get("attention_backend") == provider and decision.get("architecture") == target.sm
           and decision.get("workload") == workload and decision.get("supported") is True
           and decision.get("is_reference") is expected_ref and metrics.get("provider") == provider
           and metrics.get("phase") == phase, "requested/selected/returned route or phase mismatch")
    _check(decision.get("unsupported_reason", "missing") is None, "unsupported route")
    if phase == "decode":
        _check(decision.get("selection_mode", "direct") == "direct" and decision.get("fallback_reason", "missing") is None
               and metrics.get("actual_attention_provider", provider) == provider and metrics.get("compiler") == "nvrtc",
               "Decode substitution/fallback or missing NVRTC")
    else:
        why = "correctness prefill fallback" if expected_ref else "configured prefill provider"
        _check(decision.get("selection_mode") == "fallback" and decision.get("fallback_reason") ==
               f"generic_cuda has no full_prefill kernel; using {why} {provider}", "unplanned prefill switch")


class GenericDecodeWitness:
    """For a fresh, single-threaded qualification process, never live serving."""
    def __init__(self, *, prefill_provider, layer_count, layer0_inputs=None, target=AttentionTarget()):
        self.target = target
        _check(layer0_inputs is None or callable(layer0_inputs), "layer0_inputs must be callable or absent")
        self.layer0_inputs = layer0_inputs
        _check(prefill_provider in PREFILLS and type(layer_count) is int and layer_count > 0, "unknown profile")
        self.prefill_provider = prefill_provider
        self.layers = layer_count
        self.steps = []
        self.rows = []
        self.events = []
        self.active = self.call = self.stack = None
        self._failed = self._sealed = False

    def __enter__(self):
        _check(self.stack is None and not self.steps and not self._failed, "witness is single use")
        _check(_PROCESS_HOOK.acquire(blocking=False), "another qualification owns process hooks")
        self.owner = threading.get_ident()
        stack = self.stack = ExitStack()
        stack.callback(_PROCESS_HOOK.release)
        try:
            for method in ("execute", "execute_device"):
                orig = getattr(PagedAttentionDispatcher, method)
                def dispatch(d, req, *a, _orig=orig, **kw):
                    return self._dispatch(_orig, d, req, *a, **kw)
                stack.enter_context(patch.object(PagedAttentionDispatcher, method, dispatch))
            orig_launch = CUDAKernelModule.launch
            def launch(module, name, grid, block, stream, arguments, shared_memory=0):
                if name not in ("paged_attention_fp16", "paged_attention_bf16"):
                    return orig_launch(module, name, grid, block, stream, arguments, shared_memory)
                return self._launch(orig_launch, module, name, grid, block, stream, arguments, shared_memory)
            stack.enter_context(patch.object(CUDAKernelModule, "launch", launch))
            for provider in PREFILLS.values():
                orig_prefill = provider.prefill
                def prefill(instance, req, _orig=orig_prefill):
                    _check(self.call is not None and type(instance) is PREFILLS[self.prefill_provider]
                           and self.call["req"] is req and self.active["phase"] == "prefill", "unexpected Prefill leaf")
                    self.call["prefill_calls"] += 1
                    with _LeafOps() as ops:
                        result = _orig(instance, req)
                    self.call["leaf_ops"] = dict(sorted(ops.counts.items()))
                    self.call["prefill_output"] = result
                    return result
                stack.enter_context(patch.object(provider, "prefill", prefill))
            return self
        except BaseException:
            stack.close()
            self.stack = None
            self._failed = True
            raise

    def __exit__(self, typ, value, tb):
        self._failed |= typ is not None
        self.stack.close()
        self.stack = None

    @contextmanager
    def step(self, phase, step_index, query_len, sequence_len):
        _check(self.stack is not None and self.active is None and not self._failed and not self._sealed
               and threading.get_ident() == self.owner, "invalid step lifecycle")
        _check(type(step_index) is int and step_index == len(self.steps), "missing or repeated step")
        ok = (phase == "prefill" and step_index == 0 and type(query_len) is int and query_len > 0 and query_len == sequence_len)
        ok |= (phase == "decode" and step_index > 0 and query_len == 1 and sequence_len == self.steps[-1]["sequence_len"]+1) if self.steps else False
        _check(ok and type(sequence_len) is int and type(query_len) is int, "unsupported step progression")
        st = dict(step_index=step_index, phase=phase, query_len=query_len, sequence_len=sequence_len)
        self.active = st
        start = len(self.rows)
        try:
            yield
            seen = [r["layer"] for r in self.rows[start:]]
            _check(seen == list(range(self.layers)), "missing/duplicate/out-of-order layer calls")
            self.steps.append(st)
        except BaseException:
            self._failed = True
            raise
        finally:
            self.active = None

    def _dispatch(self, original, dispatcher, req, *args, **kwargs):
        st = self.active
        _check(st is not None and threading.get_ident() == self.owner and self.call is None, "dispatch outside owned step")
        _check(type(dispatcher) is PagedAttentionDispatcher and type(dispatcher.attention_backend) is GenericCUDAPagedAttentionBackend
               and dispatcher.provider_name == "generic_cuda" and dispatcher.prefill_provider_name == self.prefill_provider
               and type(dispatcher.registry.get(self.prefill_provider).attention_backend) is PREFILLS[self.prefill_provider],
               "unexpected dispatcher or selected engine class")
        _check(req.query.device.type == "cuda" and self.target.matches(torch.cuda.get_device_capability(req.query.device)),
               f"real {self.target.sm.upper()} CUDA tensors required")
        meta = inspect_request(req, phase=st["phase"], query_len=st["query_len"], sequence_len=st["sequence_len"])
        _check(req.query.device == req.key_pool_view.device == req.value_pool_view.device, "mixed devices")
        launch_stream = torch.cuda.current_stream(req.query.device)
        call = self.call = dict(req=req, launch=None, prefill_calls=0, stream=launch_stream.cuda_stream)
        try:
            if self.layer0_inputs is not None and meta["layer"] == 0:
                self.layer0_inputs(st["step_index"], st["phase"], *_visible_layer0_inputs(req, meta))
            result = original(dispatcher, req, *args, **kwargs)
            d, pm = dict(dispatcher.last_decision or {}), result.provider_metrics
            _route_ok(d, pm, st["phase"], self.prefill_provider, self.target)
            _check(result.output.device == req.query.device and tuple(result.output.shape) == tuple(req.query.shape)
                   and result.output.dtype == torch.bfloat16, "wrong result geometry or device")
            if st["phase"] == "decode":
                _check(call["launch"] is not None and call["prefill_calls"] == 0 and call["out"] == result.output.data_ptr()
                       and pm.get("selected_view") == meta["view"], "missing original dispatch output/launch")
                physical = call["launch"]
            else:
                _check(call["launch"] is None and call["prefill_calls"] == 1 and call.get("prefill_output") is result and call.get("leaf_ops"), "missing original Prefill or unexpected decode")
                physical = {"kind": "prefill_provider_call",
                            "provider_class": PREFILLS[self.prefill_provider].__name__,
                            "aten_operator_counts": call["leaf_ops"], "compiled_kernel": "NOT_ATTRIBUTED_FOR_PREFILL"}
            _check(torch.cuda.current_stream(req.query.device).cuda_stream == call["stream"], "caller stream changed")
            ev = torch.cuda.Event(enable_timing=False)
            ev.record(launch_stream)
            self.events.append(ev)
            self.rows.append(dict(**meta, phase=st["phase"], step_index=st["step_index"], requested=d["requested"],
                                  selected=d["selected"], returned=pm["provider"], workload=d["workload"],
                                  selection_mode=d.get("selection_mode", "direct"), fallback_reason=d.get("fallback_reason"),
                                  physical=physical, device=str(req.query.device), stream=call["stream"]))
            return result
        except BaseException:
            self._failed = True
            raise
        finally:
            self.call = None

    def _launch(self, original, module, name, grid, block, stream, arguments, shared_memory):
        call = self.call
        _check(call is not None and self.active["phase"] == "decode" and call["launch"] is None
               and threading.get_ident() == self.owner, "out-of-phase or duplicate physical launch")
        req = call["req"]
        _check(type(module) is CUDAKernelModule and name == "paged_attention_bf16" and module.architecture == self.target.sm
               and module.source == PAGED_ATTENTION_CUDA_SOURCE and module._functions[name].value and module._module.value,
               "wrong module, source, function or SM")
        _check(int(stream) == call["stream"] and tuple(grid) == (1, 1, req.num_query_heads)
               and tuple(block) == (GenericCUDAPagedAttentionBackend._threads(req.head_dim), 1, 1) and shared_memory == 0,
               "wrong launch geometry/stream")
        physical = (req.selected_pages.physical_slot_tensor if isinstance(req, DevicePagedAttentionInput)
                    else req.flat_block_table)
        a = [v for _, v in arguments]
        expected = [x.data_ptr() for x in (req.key_pool_view, req.value_pool_view, physical, req.logical_block_ids,
                                           req.page_valid_tokens, req.block_table_indptr, req.sequence_lengths,
                                           req.query_indptr, req.query_positions)]
        _check(len(a) == 20 and a[1:10] == expected and (not req.query.is_contiguous() or req.query.data_ptr() == a[0])
               and a[10] and a[11] and a[12:] == [1, req.num_query_heads, req.num_kv_heads, 16, req.head_dim,
                                                   req.softmax_scale, 1, int(req.return_logsumexp)], "wrong dispatch arguments")
        # Only mark submission if the original checked Driver call returned normally.
        out = original(module, name, grid, block, stream, arguments, shared_memory)
        call["out"] = a[10]
        call["launch"] = dict(kind="nvrtc_driver_launch", symbol=name, source_sha256=SOURCE_SHA256,
                              retained_ptx_buffer_sha256=hashlib.sha256(module._ptx_buffer.raw).hexdigest(),
                              architecture=module.architecture, grid=list(grid), block=list(block))
        return out

    def finish(self):
        _check(not self._failed and not self._sealed and self.active is None and self.call is None and len(self.steps) >= 2
               and len(self.rows) == len(self.events) == len(self.steps)*self.layers, "incomplete step/dispatch/event sequence")
        try:
            for ev, row in zip(self.events, self.rows):
                ev.synchronize()
                _check(ev.query(), "completion not proven")
                row["completion"] = "cuda_event_on_observed_stream"
        except BaseException:
            self._failed = True
            raise
        self._sealed = True
        return dict(schema="generic-decode-route-v1", scope="process-local instrumented real model calls; not timing",
                    prefill_provider=self.prefill_provider, layer_count=self.layers, steps=list(self.steps),
                    rows=list(self.rows), observed_decode_launches=sum(x["phase"] == "decode" for x in self.rows))


def validate_witness_receipt(receipt, *, prefill_provider, layer_count, steps, target=AttentionTarget()):
    """Reconcile persisted rows with *independent* model steps; not proof of file origin."""
    import re
    _check(prefill_provider in PREFILLS and type(layer_count) is int and layer_count > 0
           and isinstance(receipt, dict) and receipt.get("schema") == "generic-decode-route-v1"
           and receipt.get("layer_count") == layer_count and receipt.get("prefill_provider") == prefill_provider,
           "wrong receipt profile")
    _check(isinstance(steps, list) and len(steps) >= 2, "need Prefill and Decode model steps")
    rows = receipt.get("rows")
    _check(isinstance(rows, list) and len(rows) == len(steps)*layer_count, "inconsistent call count")
    prev_stop, expected_steps, observed = 0, [], 0
    geometry, device, ptx = set(), set(), set()
    for i, s in enumerate(steps):
        phase = "prefill" if i == 0 else "decode"
        _check(isinstance(s, dict) and type(s.get("index")) is int and s["index"] == i
               and s.get("phase") == phase and type(s.get("start")) is int and s["start"] == prev_stop
               and type(s.get("stop")) is int and s["stop"] > prev_stop and isinstance(s.get("input_ids"), list)
               and len(s["input_ids"]) == s["stop"] - prev_stop and (not i or len(s["input_ids"]) == 1),
               "model step order/length")
        stop, qlen = s["stop"], len(s["input_ids"])
        expected_steps.append(dict(step_index=i,phase=phase,query_len=qlen,sequence_len=stop))
        n = (stop + 15)//16
        for layer in range(layer_count):
            r = rows[i*layer_count+layer]
            _check(isinstance(r, dict) and type(r.get("layer")) is int and r["layer"] == layer
                   and type(r.get("step_index")) is int and r["step_index"] == i and r.get("phase") == phase
                   and r.get("query_len") == qlen and r.get("sequence_len") == stop and r.get("requested") == "generic_cuda"
                   and r.get("workload") == ("full_prefill" if not i else "decode")
                   and r.get("completion") == "cuda_event_on_observed_stream" and r.get("view") in ("host_v1","device")
                   and type(r.get("stream")) is int and r["stream"] >= 0 and re.fullmatch(r"cuda:[0-9]+",str(r.get("device"))),
                   "missing, forged or incomplete layer receipt")
            h,k,d = r.get("query_heads"),r.get("kv_heads"),r.get("head_dim")
            _check(all(type(x) is int and x > 0 for x in (h,k,d)) and d <= 256 and h%k == 0
                   and type(r.get("softmax_scale")) in (float,int) and math.isfinite(r["softmax_scale"]) and r["softmax_scale"]>0,
                   "wrong stored geometry")
            geometry.add((h,k,d,r["softmax_scale"])); device.add(r["device"])
            logical, ids, slots, valid = (r.get(key) for key in ("logical_blocks","page_ids","physical_slots","valid_tokens"))
            _check(all(isinstance(v,list) and len(v)==n and all(type(x)is int for x in v) for v in (logical,ids,slots,valid)) and
                   sorted(logical)==list(range(n)) and len(set(ids))==len(set(slots))==n and min(ids)>=0 and min(slots)>=0 and
                   all(v==min(16,stop-j*16) for j,v in zip(logical,valid)) and (r["view"]=="device" or ids==slots),
                   "wrong serialized page evidence")
            phys = r.get("physical"); _check(isinstance(phys,dict), "no physical receipt")
            if phase == "decode":
                _check(r.get("selected") == r.get("returned") == "generic_cuda" and r.get("selection_mode")=="direct"
                       and r.get("fallback_reason","missing") is None and phys.get("kind")=="nvrtc_driver_launch"
                       and phys.get("source_sha256")==SOURCE_SHA256 and phys.get("architecture")==target.sm
                       and phys.get("symbol")=="paged_attention_bf16" and phys.get("grid")==[1,1,h]
                       and phys.get("block")==[GenericCUDAPagedAttentionBackend._threads(d),1,1]
                       and re.fullmatch(r"[0-9a-f]{64}",str(phys.get("retained_ptx_buffer_sha256"))), "non-Generic CUDA leaf")
                ptx.add(phys["retained_ptx_buffer_sha256"]); observed+=1
            else:
                wording = "correctness prefill fallback" if prefill_provider == "reference_paged_exact" else "configured prefill provider"
                _check(r.get("selected")==r.get("returned")==prefill_provider and r.get("selection_mode")=="fallback"
                       and r.get("fallback_reason")==f"generic_cuda has no full_prefill kernel; using {wording} {prefill_provider}"
                       and phys.get("kind")=="prefill_provider_call" and phys.get("provider_class")==PREFILLS[prefill_provider].__name__
                       and isinstance(phys.get("aten_operator_counts"),dict) and bool(phys["aten_operator_counts"])
                       and all(isinstance(op,str) and op.startswith("aten.") and type(count) is int and count > 0
                               for op,count in phys["aten_operator_counts"].items())
                       and phys.get("compiled_kernel")=="NOT_ATTRIBUTED_FOR_PREFILL", "wrong Prefill leaf")
        prev_stop = stop
    _check(receipt.get("steps") == expected_steps and receipt.get("observed_decode_launches")==observed
           and len(geometry)==len(device)==len(ptx)==1, "inconsistent schedule, geometry, device or PTX")
    return True
