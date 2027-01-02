"""Opt-in observations inside an already authorized practical campaign.

Only the explicitly instrumented child imports torch. Device trace replay and
the evidence verifier remain usable by an offline standard-library process.
"""
from collections import Counter, deque
from contextlib import contextmanager, nullcontext
import hashlib
import json
import os
from pathlib import Path
import sys
import threading
import time
import traceback
from unittest.mock import patch

from .practical_kineto import LAYER, STEP, layer_proofs, replay_trace, require


def enabled():
    value = os.environ.get("CASCADE_DIAGNOSTIC_EVIDENCE")
    require(value in (None, "1"), "invalid device evidence opt-in")
    return value == "1"


def _save(path, obj):
    pending = path.with_suffix(".partial")
    with pending.open("x", encoding="utf8") as f:
        json.dump(obj, f, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    pending.replace(path)


class ObservationJournal:
    """Crash evidence only. No journal file can authorize or qualify a run."""

    def __init__(self, folder, doc):
        self.root = folder / (doc["role"] + ".journal")
        self.root.mkdir()
        self.identity = {k:doc[k] for k in ("role","pid","run_id","session_id","case_sha256",
                                             "entry_sha256","gpu_uuid","layers")}
        self.parts = []
        self.tick = None
        self.dense = "precision_sha256" in doc
        self.state("initializing")

    def state(self, status, **metadata):
        _save(self.root/"state.json", dict(self.identity, status=status, qualification=False,
              at_ns=time.time_ns(), tick=self.tick, completed_segments=len(self.parts), **metadata))

    def start(self, step):
        self.tick = step["tick"]
        self.state("in_progress", phase=step["phase"], track=step["track"],
                   owners=step["owners"], start_positions=step["start_positions"], q_lengths=step["q_lengths"])

    def commit(self, step, event_count):
        # Summaries stay small even when a long request repeatedly reads old KV.
        fields = {k:step[k] for k in ("tick","phase","track","owners","labels","start_positions",
                                     "q_lengths","selected","thread","stream","started_ns","ended_ns",
                                     "stream_ms","peak")}
        points = Counter(t["name"] for t in step["tensors"])
        _save(self.root/f"step-{self.tick:06d}.json", dict(fields, event_count=event_count,
              observed_points=dict(points), qualification=False))
        self.state("step_recorded")

    def segment(self, value):
        if self.dense:
            from .practical_kineto import select_dense
            value["dense"] = select_dense(json.loads((self.root/"kineto.partial.json").read_bytes()))
        path = self.root / f"segment-{len(self.parts):06d}.json"
        _save(path, value)
        self.parts.append(path)
        self.state("trace_recorded")

    def failure(self, ex):
        # Preserve the first failure if profiler teardown also fails. Disk-full
        # errors must not obscure the original model/driver exception.
        try:
            if not (self.root/"failure.json").exists():
                _save(self.root/"failure.json", dict(self.identity, qualification=False, tick=self.tick,
                      status="failed", at_ns=time.time_ns(), completed_segments=len(self.parts),
                      error=type(ex).__name__, message=str(ex)[:2048],
                      traceback="".join(traceback.format_exception(type(ex), ex, ex.__traceback__, limit=16))[-8192:]))
        except OSError:
            pass

    @contextmanager
    def protect(self):
        try:
            yield
        except BaseException as ex:
            self.failure(ex)
            raise

    def archived(self, sha):
        self.state("trace_archived", trace_sha256=sha)
        # The whole trace has been atomically installed and hashed. Do not
        # duplicate its bytes across a full multi-case campaign.
        for path in self.parts:
            path.unlink()


def _hash_rows(host):
    import torch
    # numpy lacks a native bfloat16 dtype. Hash the exact row bytes instead.
    raw = host.contiguous().view(torch.uint8).reshape(host.shape[0], -1).numpy()
    return [hashlib.sha256(row).hexdigest() for row in raw]


class CudaObservation:
    """One HF double trajectory or one fresh service arm, no inference replay."""

    # Keep pinned snapshots and Kineto's in-memory event queue bounded even for
    # 2K prefill and 8 x 32 independent HF Decode steps.
    MAX_PENDING_BYTES = 128 << 20
    SEGMENT_STEPS = 4

    def __init__(self, folder, role, *, card, run_id, session_id, case_sha256, entry_sha256,
                 layers, geometry, hidden_size, vocab_size):
        from .d3_capture import KinetoSegments
        from .practical_device_evidence import SCHEMA
        from .practical_device import active
        require(enabled() and os.environ.get("CASCADE_GPU_AUTHORIZED") == "yes",
                "device diagnostics need explicit campaign authorization")
        binding = active(os.environ)
        require(isinstance(binding.get("diagnostic"), dict) and binding["session_id"] == session_id
                and binding["uuid"][4:].replace("-", "").lower() == card["gpu_uuid"]
                and binding["sm"] == card["sm"], "missing diagnostic lease or wrong card")
        self.folder, self.role, self.card = Path(folder), role, card
        self.hf = role == "hf"
        self.layers, self.geometry = layers, list(geometry)
        self.doc = dict(schema=SCHEMA, role=role, pid=os.getpid(), run_id=run_id, session_id=session_id,
                        gpu_uuid=card["gpu_uuid"], case_sha256=case_sha256, entry_sha256=entry_sha256,
                        rank=0, world_size=1, device="cuda:0", layers=layers, geometry=self.geometry,
                        hidden_size=hidden_size, vocab_size=vocab_size, steps=[], events=[], deliveries={})
        if not self.hf:
            from .t06_gemm_proof import plan_for_case,plan_receipt
            from .t07_formal_capture import enabled as formal
            entry=json.loads((self.folder/"entry.json").read_bytes())
            case=json.loads((self.folder/"case.json").read_bytes())
            self.gemm_plan=plan_for_case(entry,case,role=role)
            self.doc["intermediate_size"]=self.gemm_plan.intermediate
            self.doc["gemm_plan"]=plan_receipt(self.gemm_plan)
            if formal(self.gemm_plan):
                self.SEGMENT_STEPS = 1
                p = self.gemm_plan
                self.doc.update(mode=p.mode, attention_mode=p.attention, fusion_names=list(p.fusions),
                                storage=p.storage, prefetch_depth=p.prefetch_depth,
                                precision_sha256=p.precision_sha256)
                self.prompts = [len(r["prompt_ids"]) for r in case["requests"]]
        self.journal = ObservationJournal(self.folder, self.doc)
        with self.journal.protect():
            self.kineto = KinetoSegments(self.journal)
        self.lock = threading.Lock()
        self.current = self.logits = None
        self.pending = deque()
        self.buffered = self.segment_steps = 0

    def bind_executor(self, scheduler):
        """Read the concrete execution settings from the worker and its rank."""
        from layer_streaming.dense_fusion import selected
        plan, ex, kv, rt = self.gemm_plan, scheduler.executor, scheduler.kv_runtime, scheduler.model_runtime
        storage = "streamed" if ex.vocab_runtime is not None and ex.vocab_runtime.stream_lm_head else "resident"
        require(ex.dense_compute_mode == (None if plan.mode == "requestwise" else plan.mode)
                and ex.requestwise_linear is (plan.mode == "requestwise")
                and selected() == plan.fusions and kv.attention_backend.plan.attention_mode == plan.attention
                and storage == plan.storage and rt.prefetch_depth == plan.prefetch_depth
                and len(rt.transfer_slots) == plan.slots and not rt.resident_units
                and ex.config.intermediate_size == plan.intermediate and kv.page_size == plan.page_size
                and (not plan.fusions or plan.rms_norm_eps == ex.config.rms_norm_eps),
                "actual Dense execution differs from the frozen role")
        self.scheduler = scheduler
        self.runtime = dict(page_size=kv.page_size, vocab_chunk_mib=plan.vocab_chunk_mib)
        if plan.fusions:
            self.runtime["rms_norm_eps"] = ex.config.rms_norm_eps
        if storage == "streamed":
            self.runtime.update(vocab_chunk_rows=ex.vocab_runtime.vocab.chunk_rows,
                                vocab_slot_bytes=ex.vocab_runtime.device_slots[0].numel())

    def fused(self, record):
        require(self.current and self.current["thread"] == threading.get_native_id()
                and record["name"] in self.gemm_plan.fusions, "unbound worker fusion")
        self.current["fusions"].append(record)

    @contextmanager
    def session(self):
        import torch
        context = nullcontext()
        gemms = nullcontext()
        fusions = nullcontext()
        if not self.hf:
            from layer_streaming.diagnostic_taps import diagnostic_taps
            from layer_streaming.dense_compute import capture_gemm_shapes
            context = diagnostic_taps(self.tap)
            self.doc["gemm_schema"] = "cascade.dense.linear.v1"
            gemms = capture_gemm_shapes(lambda receipt: self.tap("dense_gemm", **receipt))
            if self.gemm_plan.fusions:
                from layer_streaming.dense_fusion import fusion_scope
                # The HTTP diagnostic drives its scheduler in a dedicated thread.
                fusions = fusion_scope(self.gemm_plan.fusions, self.fused)
        self.doc["started_ns"] = time.time_ns()
        torch.cuda.reset_peak_memory_stats(0)
        peak = self.doc["peak"] = dict(scope="model_loaded_through_last_step",
                                       initial_allocated=torch.cuda.memory_allocated(0),
                                       initial_reserved=torch.cuda.memory_reserved(0))
        with self.journal.protect(), context, gemms, fusions:
            try:
                yield
                require(self.current is None and self.doc["steps"] and self.kineto.owner is None
                        and not self.pending, "unfinished observation")
                if not self.hf:
                    from .practical_device_evidence import validate_gemm_shapes
                    validate_gemm_shapes(self.doc,plan=self.gemm_plan,fusions=self.gemm_plan.fusions)
                from layer_streaming.execution_precision import verify_observations
                verify_observations(self.doc["steps"],self.card,pid=os.getpid())
            except BaseException as failure:
                self.journal.failure(failure)
                raise
            finally:
                if self.kineto.owner is not None:
                    if sys.exc_info()[0] is None:
                        self.kineto.stop()
                    else:
                        try:
                            self.kineto.stop()
                        except Exception:
                            pass  # keep the original failure and any incomplete Chrome fragment
        peak.update(allocated=max(torch.cuda.max_memory_allocated(0),
                                  *(s["peak"]["allocated"] for s in self.doc["steps"])),
                    reserved=max(torch.cuda.max_memory_reserved(0),
                                 *(s["peak"]["reserved"] for s in self.doc["steps"])),
                    final_allocated=torch.cuda.memory_allocated(0), final_reserved=torch.cuda.memory_reserved(0))
        self.doc["ended_ns"] = time.time_ns()

    @contextmanager
    def step(self, *, phase, track, owners, labels, inputs, start_positions):
        import torch
        require(self.current is None and not self.pending and self.logits is None, "overlapping step")
        if self.kineto.owner is None:
            self.kineto.start()
        tick = len(self.doc["steps"])
        stream = torch.cuda.current_stream(0)
        step = dict(tick=tick, phase=phase, track=track, owners=list(owners), labels=list(labels),
                    inputs=inputs, q_lengths=list(map(len, inputs)), start_positions=start_positions,
                    thread=threading.get_native_id(), stream=int(stream.cuda_stream), tensors=[])
        if self.journal.dense:
            lengths = step["q_lengths"]
            ends = [p+q for p,q in zip(start_positions, lengths, strict=True)]
            step.update(request_ids=list(owners), input_lengths=lengths, sequence_lengths=ends,
                        positions=[list(range(p,e)) for p,e in zip(start_positions,ends,strict=True)],
                        mode=self.gemm_plan.mode, attention_mode=self.gemm_plan.attention,
                        fusions=[], rotary_checks=[], **self.runtime)
            if self.gemm_plan.attention == "bucketed_sdpa":
                step.update(operands=[], operand_checks=[], inverse_checks=[])
        from layer_streaming.execution_precision import observe
        step["precision"]=observe()
        self.journal.start(step)
        begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        torch.cuda.reset_peak_memory_stats(0)
        with self.lock:
            self.current = step
        try:
            with torch.autograd.profiler.record_function(STEP + str(tick)):
                step["started_ns"] = time.perf_counter_ns()
                begin.record(stream)
                yield step
                require(observe()==step["precision"],"precision changed during forward")
                if self.journal.dense:
                    require(self.scheduler.precision_policy.last == step["precision"],
                            "different scheduler execution policy")
                    step["selected_rows"] = [[rid, end-self.prompts[rid-1]]
                        for rid,end,token in zip(owners,ends,step["selected"],strict=True) if token is not None]
                end.record(stream)
                # The normal observer has already copied selected logits. Wait
                # only on this step's event, including empty-output chunks.
                end.synchronize()
                step["ended_ns"] = time.perf_counter_ns()
                step["stream_ms"] = begin.elapsed_time(end)
                step["peak"] = dict(allocated=torch.cuda.max_memory_allocated(0),
                                    reserved=torch.cuda.max_memory_reserved(0))
        finally:
            with self.lock:
                self.current = None
        self._drain(0)
        require(self.logits is None, "missing original logit rows")
        self.doc["steps"].append(step)
        if "selected" in step:
            self.journal.commit(step, len(self.doc["events"]))
        self.segment_steps += 1
        if self.segment_steps == self.SEGMENT_STEPS:
            self.kineto.stop()
            self.segment_steps = 0

    def _drain(self, limit):
        while self.buffered > limit and self.pending:
            done, buf, rows, nbytes = self.pending.popleft()
            done.synchronize()  # this copy's recording stream only
            self.buffered -= nbytes
            self._fill(buf, rows)

    @staticmethod
    def _fill(buf, rows):
        hashes = _hash_rows(buf)
        offset = 0
        for row in rows:
            size = row["shape"][0]
            row["sha256"] = hashes[offset:offset+size]
            offset += size
        require(offset == len(hashes), "unbound tensor rows")

    def tap(self, name, *, tensor=None, **meta):
        if tensor is None:
            with self.lock:
                events = self.doc["events"]
                observed = self.current
                events.append(dict(name=name, sequence=len(events), tick=observed and observed["tick"],
                                   host_ns=time.perf_counter_ns(), thread=threading.get_native_id(),
                                   pthread_low=threading.get_ident() & 0xffffffff, **meta))
            return
        import torch
        s = self.current
        require(s is not None and s["thread"] == threading.get_native_id() and meta["phase"] == s["phase"]
                and tensor.device == torch.device("cuda:0"), "unbound tensor tap")
        value = tensor.detach()
        if meta["layout"] == "BHTD":
            require(value.ndim == 4 and value.shape[0] == 1, "invalid BHTD tensor")
            value = value[0].transpose(0, 1)
        elif meta["layout"] == "THD":
            require(value.ndim == 3, "invalid THD tensor")
        else:
            require(meta["layout"] == "TH" and value.ndim == 2, "invalid TH tensor")
        stream = torch.cuda.current_stream(value.device)
        rows = [dict(name=name, layer=meta["layer"], owner=owner, start=start,
                     shape=[length, *value.shape[1:]], stream=int(stream.cuda_stream),
                     dtype=str(value.dtype))
                for owner, start, length in zip(meta["owner_ids"], meta["start_positions"],
                                                meta["q_lengths"], strict=True)]
        require(rows and value.shape[0] == sum(meta["q_lengths"]), "tap length mismatch")
        s["tensors"].extend(rows)
        if name == "logits":
            # Reuse the all-vocabulary transfer already required by the D2
            # capture. Binding its view avoids a second multi-GB device copy.
            require(self.logits is None, "repeated logit tap")
            self.logits = value.data_ptr(), tuple(value.shape), rows
            return
        require(value.dtype == torch.bfloat16, "non-BF16 intermediate tensor")
        nbytes = value.numel() * value.element_size()
        require(0 < nbytes <= self.MAX_PENDING_BYTES, "snapshot exceeds pinned buffer bound")
        self._drain(self.MAX_PENDING_BYTES - nbytes)
        host = torch.empty(value.shape, device="cpu", dtype=value.dtype, pin_memory=True)
        host.copy_(value.contiguous(), non_blocking=True)
        done = torch.cuda.Event()
        done.record(stream)
        self.pending.append((done, host, rows, nbytes))
        self.buffered += nbytes

    def logit_rows(self, native, cpu):
        import torch
        if not native.shape[0]:
            require(self.logits is None and not cpu.shape[0], "empty head produced logits")
            return
        ptr, shape, rows = self.logits
        require(ptr == native.data_ptr() and shape == tuple(native.shape) == tuple(cpu.shape)
                and cpu.device.type == "cpu" and cpu.dtype == torch.float32,
                "unbound full-vocabulary output")
        for row in rows:
            row.update(source_dtype=row["dtype"], dtype="torch.float32")
        self._fill(cpu, rows)
        self.logits = None

    def deliveries(self, owner, result):
        require(owner not in self.doc["deliveries"], "duplicate HTTP receipt")
        self.doc["deliveries"][owner] = result

    def finish(self, *, probes=None, reference=None):
        if self.kineto.owner is not None:
            self.kineto.stop()
        rows = replay_trace(self.kineto.trace, self.doc["steps"], layers=self.layers, pid=os.getpid(),
                            card=self.card, geometry=self.geometry, hf=self.hf,
                            attention_mode=self.doc.get("attention_mode","requestwise"))
        for row, s in zip(rows, self.doc["steps"], strict=True):
            if self.doc.get("attention_mode") == "bucketed_sdpa":
                from .t07_formal_capture import record_attention
                record_attention(s, row, probes)
            for layer, proof in layer_proofs(row).items():
                if self.hf:
                    target = reference[s["track"]][s["labels"][0]]["ops"][s["ordinal"]]
                    # Preserve D2's historical HF evidence contract: outer leaves only.
                    target.append(dict(layer=layer, ops={k: v for k, v in proof["ops"].items()
                                                        if k.startswith("aten::_scaled_dot_product")}))
                else:
                    probes[s["tick"], layer].update(proof)
        from .practical_device_evidence import metrics
        self.doc["metrics"] = metrics(self.doc["steps"], rows)
        if self.journal.dense:
            from .t07_formal_capture import verify
            self.doc["physical_compute"] = verify(self.doc, self.kineto.trace, rows, self.gemm_plan)

    def seal(self, data):
        from .practical_device_evidence import digest, binding_tag
        trace = self.folder / (self.role + ".trace.json")
        _save(trace, self.kineto.trace)
        self.doc["trace_sha256"] = digest(trace)
        self.journal.archived(self.doc["trace_sha256"])
        # The serialized tensor archive also binds every device and step field.
        data["device_binding"] = binding_tag(self.doc)

    def publish(self, raw_sha256):
        from .practical_device_evidence import digest
        path = self.folder / (self.role + ".device.json")
        self.doc["raw_sha256"] = raw_sha256
        _save(path, self.doc)
        return dict(device_sha256=digest(path), trace_sha256=self.doc["trace_sha256"])

    def hf_hooks(self, stack, hf):
        """Observe official Transformers tensors, including its actual cache inputs."""
        import torch
        from torch.nn import functional as F
        require(self.hf and len(hf.model.layers) == self.layers, "incorrect HF geometry")
        h, kv, d = self.geometry
        state = [None]
        module = sys.modules[type(hf.model.layers[0].self_attn).__module__]
        rotate, sdpa = module.apply_rotary_pos_emb, F.scaled_dot_product_attention

        def point(name, tensor, i, layout="BHTD", *, visible=False):
            s = self.current
            self.tap(name, tensor=tensor, layer=i, layout=layout, phase=s["phase"], owner_ids=s["owners"],
                     q_lengths=[sum((s["start_positions"][0], s["q_lengths"][0]))] if visible else s["q_lengths"],
                     start_positions=[0] if visible else s["start_positions"])

        def rotary(q, k, *args, **kw):
            i = state[0]
            point("q_pre_rope", q, i)
            point("k_pre_rope", k, i)
            q1, k1 = rotate(q, k, *args, **kw)
            point("q_post_rope", q1, i)
            point("k_post_rope", k1, i)
            return q1, k1

        def attention(q, k, v, *args, **kw):
            i = state[0]
            require(i is not None and q.dtype == k.dtype == v.dtype == torch.bfloat16
                    and k.shape[1] == v.shape[1] == h and q.device == k.device == v.device
                    == torch.device("cuda:0"), "unbound reference SDPA operands")
            point("kv_visible_k", k[:, ::h//kv], i, visible=True)
            point("kv_visible_v", v[:, ::h//kv], i, visible=True)
            out = sdpa(q, k, v, *args, **kw)
            point("attention_out", out, i)
            return out

        stack.enter_context(patch.object(module, "apply_rotary_pos_emb", rotary))
        stack.enter_context(patch.object(F, "scaled_dot_product_attention", attention))
        for i, block in enumerate(hf.model.layers):
            att = block.self_attn
            require(sys.modules[type(att).__module__] is module, "mixed HF attention modules")

            def traced(*args, _i=i, _original=att.forward, **kw):
                require(state[0] is None, "overlapping HF attention")
                state[0] = _i
                try:
                    with torch.autograd.profiler.record_function(LAYER + str(_i)):
                        return _original(*args, **kw)
                finally:
                    state[0] = None

            def value_hook(mod, args, value, _i=i):
                point("v", value[0].reshape(-1, kv, d), _i, "THD")

            def hidden_hook(mod, args, out, _i=i):
                hidden = out[0] if isinstance(out, tuple) else out
                point("hidden", hidden[0], _i, "TH")

            stack.enter_context(patch.object(att, "forward", traced))
            stack.callback(att.v_proj.register_forward_hook(value_hook).remove)
            stack.callback(block.register_forward_hook(hidden_hook).remove)
        return point
