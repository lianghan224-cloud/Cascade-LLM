"""D1 live work-item checks. Serialized diagnostics never authorize a soak."""
from collections import Counter
from contextlib import nullcontext
import hashlib
import os
import time
from unittest.mock import patch

from layer_streaming.entry_manifest import NATIVE, SDPA, Manifest
from .d3_capture import CudaCompletionWitnesses, diagnostic_profiler, physical_witness
from .d3_observe import digest, loaded_weights, runtime_id
from .d3_operand_proof import attach, finish_offsets, verify_tick, need
from .native_varlen_evidence import NAME, PREFILL, TICK, VARLEN_OP
from .over_vram_qualification import weight_inventory

PROVIDERS = {NATIVE: NAME, SDPA: SDPA}
OP = "aten::scaled_dot_product_attention"


def authorize(manifest):
    if manifest.profile == SDPA:
        from .practical_device import active, visible_identity
        binding = active(os.environ)
        need(binding["sm"] == dict(manifest.native)["sm"], "manifest differs from authorized SM")
        visible_identity(binding)
        return binding


def verify_weights(inv, loaded):
    n = inv["payload_bytes"]
    need(loaded.get("method") == "actual_loaded_cpu_tensors_sha256" and type(n) is int and n > 0
         and loaded["dtype_bytes"] == {"torch.bfloat16": n} and loaded["unique_weight_bytes"] == n
         and loaded["logical_tensors"] == inv["roles"] > 0 and loaded["unique_tensors"] == inv["tensors"] > 0
         and loaded["logical_content_sha256"] == inv["role_payload_sha256"]
         and loaded["binding_content_sha256"] == inv["named_bindings_sha256"]
         and loaded["unique_payload_multiset_sha256"] == inv["payload_multiset_sha256"],
         "actual loaded BF16 weight roles, aliasing or payload differ from checkpoint")


def verify_work(row, profile, layers, geometry, *, profiled):
    """Check real operator submissions for every layer, plus sampled ATen leaves."""
    provider = PROVIDERS[profile]
    phase, ids = row["phase"], row["request_ids"]
    qs, ss = row["input_lengths"], row["sequence_lengths"]
    w = len(ids)
    dec = phase == "decode"
    need(phase in ("prefill", "decode") and type(layers) is int and layers > 0
         and w == len(set(ids)) == len(qs) == len(ss) > 0
         and all(type(x) is int for x in ids)
         and all(type(q) is type(s) is int and 0 < q <= s for q, s in zip(qs, ss))
         and (not dec or (qs == [1]*w and min(ss) > 1)), "invalid phase or owners")
    actual = provider if dec else PREFILL
    workload = "decode" if dec else ("full_prefill" if qs == ss else
                                    "short_suffix" if max(qs) <= 4 else "chunked_prefill")
    packed = dec and profile == NATIVE
    width, calls = (w, 1) if packed else (1, w)
    leaf = VARLEN_OP if packed else OP
    tail = [TICK, VARLEN_OP, w, 1] if packed else (
        ["requestwise_gather_sdpa", OP, 1, w] if profile == SDPA else [None]*4)
    expected = [provider, actual, "native_decode" if dec else "configured_prefill", False,
                "cuda_event", actual, actual, phase, w, *tail]
    routes, submissions = row["routes"], row["operands"]
    need(len(routes) == layers and len(submissions) == layers*calls, "missing or extra layer or physical call")
    need(all(type(e["layer"]) is int and 0 <= e["layer"] < layers for e in row["leaf_events"])
         and bool(row["leaf_events"]) == profiled, "unattributed or missing profiler event")
    h, kv, d = geometry
    need(min(h, kv, d) > 0 and h % kv == 0, "invalid head geometry")
    fences = [r.get("fence") for r in routes]
    need(all(type(f) is str and f and f == f.strip() for f in fences)
         and len(set(fences)) == layers, "missing or duplicate completion fence")
    for layer, r in enumerate(routes):
        b = r["binding"]
        need(type(r["layer"]) is int and r["layer"] == layer and r["request_ids"] == ids
             and r["dispatcher_selected"] == r["dispatcher_backend"] == r["engine"] == actual
             and r["engine_invoked"] is True and r["execution_path"] == "paged_dispatcher"
             and r["status"] == "submitted" and r["error"] is None and r["fallback_reason"] is None
             and r["workload"] == workload and b == expected
             and all(type(a) is type(v) for a, v in zip(b, expected)), "D1 provider or phase binding mismatch")
        for i, x in enumerate(submissions[layer*calls:(layer+1)*calls]):
            q, s = (w, sum(ss)) if packed else (qs[i], ss[i])
            def shape(n):
                return [n, h, d] if packed else [1, h, n, d]
            need(x["layer"] == layer and x["owners"] == (ids if packed else [ids[i]])
                 and x["leaf"] == (VARLEN_OP if packed else "gather")
                 and x["qkv"] == [shape(q), shape(s), shape(s)]
                 and (not packed or x["offsets"] == [[w+1], [w+1]]), "D1 actual operand mismatch")
        if profiled:
            need(verify_tick(row, layer, geometry, leaf) == [width]*calls, "D1 physical ATen widths")
    return actual, leaf, width, calls


class SoakRouteProof:
    def __init__(self, svc, manifest, identity, binding, record, timeout):
        import torch
        need(type(manifest) is Manifest and manifest.profile in PROVIDERS, "live CUDA manifest required")
        self.svc, self.m, self.identity = svc, manifest, identity
        self.binding, self.emit, self.timeout = binding, record, timeout
        self.s = svc.scheduler
        self.kv, self.rt = self.s.kv_runtime, self.s.model_runtime
        self.device = torch.device(self.kv.device)
        self.layers = self.s.executor.config.num_hidden_layers
        self.geom = (self.kv.num_query_heads, self.kv.num_kv_heads, self.kv.head_dim)
        self.entry = svc.entry_identity
        self.check_setup()
        inv = weight_inventory(manifest.checkpoint, entry=self.entry)
        plan = self.rt.store.plan
        physical = (loaded_weights((plan.source_name(k), self.rt.store.view(k)) for k in plan.weights)
                    if plan.source_names else identity["weights"])
        verify_weights(inv, physical)
        self.setup = dict(inventory=inv, loaded=physical, runtime_digest=digest(identity),
                          session_id=binding["session_id"] if binding else None,
                          geometry=self.geom, layers=self.layers, execution=self.plan.execution.report())
        self.completed = self.owners = self.epoch = 0
        self.history = hashlib.sha256()
        self.counts, self.samples = Counter(), Counter()
        self.seen, self.work = set(), {}
        self.row = None
        self.next_check = 0
        self.events = CudaCompletionWitnesses(torch.cuda.Event, self.device)

    def check_setup(self):
        from layer_streaming.kv.cuda_writer import writer_identity
        m, e, kv = self.m, self.entry, self.kv
        m.verify()
        p = PROVIDERS[m.profile]
        n = dict(m.native)
        typ = lambda x: type(x).__module__ + "." + type(x).__qualname__
        plan = kv.attention_backend.plan
        plan.check_device(self.device)
        kv.attention_backend.verify_runtime_writer(kv)
        card = self.identity["card"]
        need(self.identity["device_type"] == self.device.type == "cuda"
             and e["profile"] == m.profile and e["checkpoint_sha256"] == m.sha256
             and e["weights_sha256"] == m.weights.weights_sha256 and e["tokenizer_sha256"] == m.tok
             and e["plan_sha256"] == digest({k:v for k,v in e.items() if k != "plan_sha256"})
             and e["runtime"] == typ(self.rt) and e["executor"] == typ(self.s.executor)
             and e["device"] == str(self.device) and e["dtype"] == str(kv.dtype) == "torch.bfloat16"
             and e["native"] == n and e["configured_limits"] == dict(m.limits)
             and e["phase_providers"] == {"decode": p, "prefill": PREFILL}
             and kv.dispatcher.provider_name == plan.provider == p and kv.dispatcher.prefill_provider_name == PREFILL
             and self.layers == kv.layer_count > 0 and plan.geometry == self.geom
             and self.s._schedule.capability.execution == plan.execution
             and plan.workspace_bytes == n["workspace_mib"]*2**20
             and plan.max_visible_length == n["max_context"]
             and plan.max_prefill_batch_tokens == n.get("prefill_batch_tokens")
             and e["writer"] == writer_identity(n["sm"]) and n["sm"] == plan.target.sm == "sm%d%d"%tuple(card["sm"]),
             "D1 runtime, CUDA device, writer or execution plan differs from manifest")
        if m.profile == SDPA:
            need(authorize(m) == self.binding and self.binding["uuid"] == card["uuid"],
                 "D1 physical card differs from live launch")
        self.plan = plan

    def record(self, event):
        # Enable full route_context without retaining the unbounded event history.
        if event["status"] != "failed":
            need(event["route_result"] == "engine_returned" and event["fence_pending"] is True
                 and not event["fallback"] and not event["unresolved_error"], "failed D1 dispatch")

    def install(self, stack):
        need(self.kv._metrics._route_event_sink is None, "D1 requires a fresh route observer")
        self.kv.enable_attention_route_events(self)
        stack.callback(setattr, self.kv._metrics, "_route_event_sink", None)
        attach(stack, self.kv, lambda: self.row, self.device)
        original = self.kv._metrics.record_attention_execution

        def capture(**kw):
            result = original(**kw)
            if kw["status"] == "failed":
                return result
            f = kw["completion_fence"]
            need(self.row is not None and f.submit_epoch > self.epoch
                 and f.operation_id == f"kv-attention_call-{f.submit_epoch}" and self.events.capture(f),
                 "missing, duplicate or wrong CUDA completion event")
            self.epoch = f.submit_epoch
            ctx = kw["route_context"]
            self.row["routes"].append(dict(
                **{k:ctx[k] for k in ("layer","request_ids","dispatcher_selected","dispatcher_backend","engine_invoked")},
                **{k:kw[k] for k in ("engine","workload","execution_path","status","error","fallback_reason")},
                binding=list(kw["native_phase_binding"]), fence=f.operation_id))
            return result
        stack.enter_context(patch.object(self.kv._metrics, "record_attention_execution", capture))

    def complete(self):
        deadline = time.monotonic() + self.timeout
        while self.events.records:
            self.kv.confirm_attention_execution()
            if not self.kv._metrics.pending_attention_fence_ids():
                break
            if time.monotonic() > deadline:
                raise TimeoutError("D1 missing CUDA event confirmation")
            time.sleep(.005)
        n = self.events.completed_count()
        need(n == len(self.events.records), "D1 CUDA event not completed")
        self.completed += n
        self.events.records.clear()
        self.events.event_ids.clear()

    def run(self, work, ex, rt, ids, tokens, positions):
        if self.binding and time.monotonic() >= self.next_check:
            from .practical_device import active
            need(active(os.environ) == self.binding, "D1 launch changed")
            self.next_check = time.monotonic()+5
        meta = ex.kv_cache.work_item_meta
        meta.check_positions(positions)
        meta.check_owners(ex.kv_cache.states)
        need(self.row is None and ex is self.s.executor and rt is self.rt
             and meta.request_ids == tuple(ids) and meta.query_lengths == tuple(map(len,tokens))
             and ex.kv_cache.batch_execution == self.plan.execution, "D1 work ownership changed")
        for rid, ts, start in zip(ids, tokens, meta.starts):
            pre, dec = self.work.setdefault(rid, ([], []))
            need(start == len(pre)+len(dec) and (meta.phase == "decode" or not dec), "wrong token positions")
            (pre if meta.phase == "prefill" else dec).extend(ts)
        row = self.row = dict(request_ids=list(ids), input_lengths=list(meta.query_lengths), phase=meta.phase,
                              sequence_lengths=[p[-1]+1 for p in positions], routes=[], operands=[], leaf_events=[])
        key = meta.phase, len(ids)
        sample = key not in self.seen
        try:
            with diagnostic_profiler("cuda") if sample else nullcontext() as prof:
                out = work(ex,rt,ids,tokens,positions)
            if sample:
                self.complete()
                finish_offsets([row])
                for event in prof.function_events:
                    witness = physical_witness(event, prof.function_events, row)
                    if witness is not None:
                        row["leaf_events"].append(witness)
            elif len(self.events.records) >= 1024:
                self.complete()
            receipt = verify_work(row, self.m.profile, self.layers, self.geom, profiled=sample)
            need(receipt[2:] == self.plan.execution.operator_shape(*key), "operator and reservation differ")
            self.counts[key + receipt] += 1
            self.history.update(bytes.fromhex(digest([row["routes"],receipt])))
            if sample:
                self.samples[key] += 1
                self.seen.add(key)
                self.emit(dict(event="aten_sample", **row))
            return out
        finally:
            self.row = None

    def finish_wave(self, output, requests):
        prompts = {r["id"]:r["input_ids"] for r in requests}
        self.complete()
        for item in output:
            rid = item["request_id"]
            need(self.work.pop(rid, None) == (prompts[item["sample_id"]], item["token_ids"][:-1]),
                 "D1 physical input or Decode trajectory differs from delivered stream")
        need(not self.work, "unattributed work during D1")
        self.owners += len(output)

    def snapshot(self):
        summary = self.kv._metrics.attention_execution_summary()
        dispatch = self.kv.dispatcher.routing_summary()
        prefill = sum(n for k,n in self.counts.items() if k[0] == "prefill")*self.layers
        need(not self.work and self.row is None and not self.events.records
             and summary["total_calls"] == dispatch["total_calls"] == self.completed == sum(self.counts.values())*self.layers
             and dispatch["configured_prefill_calls"] == summary["configured_prefill_calls"] == prefill
             and dispatch["fallback_calls"] == dispatch["reference_fallback_calls"] == 0
             and all(summary[k] == 0 for k in ("failed_calls","fallback_calls","pending_calls","unresolved_error_calls"))
             and {key[0] for key in self.samples} == {"prefill","decode"}, "D1 incomplete live coverage")
        self.seen.clear()
        return dict(setup=self.setup, owners=self.owners, completed_layer_events=self.completed,
                    dispatch=dispatch, completed_routes=summary["executions"],
                    binding_digest=self.history.hexdigest(), routes=[
                        dict(phase=phase, logical_width=w, provider=p, op=op, physical_width=width,
                             calls_per_layer=calls, work_items=n, physical_calls=n*self.layers*calls,
                             profiled_items=self.samples[phase,w])
                        for (phase,w,p,op,width,calls),n in sorted(self.counts.items())])

    def verify_live(self):
        self.check_setup()
        need(runtime_id(self.svc) == self.identity, "D1 loaded tensors, hardware or process changed")


def release_input(gate, workload):
    """Rebind the release observation to the qualified dynamic inputs."""
    from pathlib import Path
    from .practical_bench import read, sha, timing_input
    root = Path(gate["suite"])
    model = gate["model"]
    index = root/"inputs.json"
    need(gate["profile"] == SDPA and gate["practical_pass"] is True and gate["identity_pass"] is True
         and model in ("llama","qwen") and sha(index) == gate["suite_sha256"], "wrong release gate or suite")
    files = read(index)
    src = root/model/"dynamic"
    for name in ("case.json","entry.json"):
        need(sha(src/name) == files[f"{model}/dynamic/{name}"], "changed release input")
    cfg = read(src/"entry.json")
    spec = read(Path(workload))
    need(cfg["checkpoint_sha256"] == gate["checkpoint_sha256"] and cfg["profile"] == SDPA
         and spec == timing_input(root/model, "dynamic"), "release checkpoint or workload differs from gate")
    return cfg, spec


def finalize_evidence(log, *, gate, binding, workload):
    """Join a completed D1 log with this launch. Never issues a GPU qualification."""
    import json
    from pathlib import Path
    from layer_streaming.entry_manifest import BASE, GPU
    from layer_streaming.resource_accounting import check_drain_window

    cfg, spec = release_input(gate, workload)
    ids = [r["id"] for r in spec["requests"]]
    counts = Counter()
    drains = []
    completed = None
    warmed = False
    with Path(log).open(encoding="utf8") as f:
        identity = json.loads(next(f, "null"))
        need(identity and identity["event"] == "identity" and identity["workload"] == spec
             and not identity["dirty"] and identity["git"][0] == gate["controller"] == gate["head"],
             "wrong D1 source or workload")
        runtime = identity["runtime"]
        entry = identity["entry"]
        source = {k:identity[k] for k in ("git","dirty","source_sha256","driver_sha256")}
        need(runtime["device_type"] == "cuda" and runtime["card"]["uuid"] == binding["uuid"] == gate["gpu_uuid"]
             and entry["device"] == "cuda:0" and entry["profile"] == SDPA
             and entry["checkpoint_sha256"] == gate["checkpoint_sha256"] and entry["native"] == cfg["native"]
             and entry["native"]["sm"] == binding["sm"] and entry["configured_limits"] == {**BASE,**GPU,**cfg["limits"]}
             and entry["plan_sha256"] == digest({k:v for k,v in entry.items() if k != "plan_sha256"}),
             "wrong D1 hardware, checkpoint or controls")
        for line in f:
            row = json.loads(line)
            kind = row["event"]
            need(completed is None and kind in ("isolated_serial_reference","wave","warmup_complete",
                 "aten_sample","drain","finished"), "D1 failure or unexpected event")
            if kind == "warmup_complete":
                need(not warmed and not drains, "repeated warmup")
                warmed = True
            elif kind == "wave" and warmed:
                cut = row["cut"]
                items = row["requests"]
                need(drains and type(cut) is bool and [x[0] for x in items] == ids + ids[:int(cut)]
                     and all(x[2] == ("cancelled" if cut and i == 0 else "finished")
                             for i,x in enumerate(items)), "wrong measured D1 requests")
                counts.update(submitted=len(items),finished=len(ids),cancelled=int(cut),replacements=int(cut))
            elif kind == "drain":
                snap = row["snapshot"]
                live = snap["run_identity"]
                receipt = snap["route_evidence"]
                setup = receipt["setup"]
                need(warmed and live["entry"] == entry and live["hardware"] == runtime["card"]
                     and live["source"] == source and setup["session_id"] == binding["session_id"]
                     and setup["runtime_digest"] == digest(runtime)
                     and (not drains or receipt["owners"] - drains[0]["route_evidence"]["owners"] == counts["submitted"]),
                     "D1 drain belongs to another session or run")
                drains.append(snap)
            elif kind == "finished":
                completed = row
    need(completed and completed["status"] == "GPU_SOAK_PASS" and completed["drains"] == drains
         and all(completed["counters"][k] == counts[k] for k in ("submitted","finished","cancelled","replacements")),
         "incomplete or inconsistent D1 result")
    check_drain_window(drains,completed["counters"],gpu=True)
