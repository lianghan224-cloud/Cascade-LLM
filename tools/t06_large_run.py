"""One supervised G3+ arm. No model, compiler or driver import at plan time."""
from contextlib import ExitStack, closing, redirect_stdout
import os
import time
from unittest.mock import patch

from . import l40s_large as g3
from . import t06_large_plan as spec
from .practical_device import require, visible_identity


FILES = ("service.jsonl","work.json","run.json","logits.pt")


def compare_bytes(source, target, scratch):
    """Compare every byte in bounded chunks on the consuming stream.

    A diagnostic host copy is deliberately blocking on its own stream. No
    comparison, copy or transfer instrumentation is installed for timing.
    """
    import torch
    require(source.device.type=="cpu" and source.dtype==target.dtype==torch.bfloat16
            and source.shape==target.shape and source.stride()==target.stride()
            and source.is_contiguous() and target.is_contiguous() and source.numel()>0
            and scratch.device.type=="cpu" and scratch.dtype==torch.uint8
            and scratch.ndim==1 and scratch.is_contiguous() and 0<len(scratch)<=spec.CHUNK,
            "byte probe received a transposed, missing or non-BF16 matrix")
    cpu, actual = [t.detach().view(-1).view(torch.uint8) for t in (source,target)]
    for i in range(0,len(cpu),len(scratch)):
        part = cpu[i:i+len(scratch)]
        view = scratch[:len(part)]
        view.copy_(actual[i:i+len(part)], non_blocking=False)
        require(torch.equal(view,part), "weight bytes differ from the loaded checkpoint")
    return len(cpu)


def _attach_bytes(stack, rt, vocab):
    import torch
    scratch = torch.empty(spec.CHUNK,dtype=torch.uint8,device="cpu")
    result = dict(chunk_bytes=len(scratch),startup={},embeddings=[],passes=[],scope="diagnostic_same_stream")
    dims = spec.shapes()
    layout = spec.byte_layout()
    host_ptr = rt.store.regions["bfloat16"].base_tensor.data_ptr()
    device_ptr = rt.resident.arena.data_ptr()
    offsets = {row[0]:row[-1] for row in layout["base"]}
    cursor = g3._expected()["resident_payload_bytes"]
    for unit in rt.transformer_placement.resident_unit_ids:
        for name,_,_,size,_ in layout["shards"][unit]:
            offsets[name] = cursor
            cursor += size
    require(cursor==rt.resident.nbytes,"wrong resident arena extent")
    device = rt.device
    def source(name):
        t = rt.store.view(name)
        require(t.data_ptr()==host_ptr+layout["host"][name] and list(t.shape)==dims[name],
                "unbound host data pointer")
        return t
    def compare(name,tensor):
        require(list(tensor.shape)==dims[name] and tensor.device==device and tensor.is_cuda,
                "wrong materialized 70B matrix")
        if name in offsets:
            require(tensor.data_ptr()==device_ptr+offsets[name],"wrong resident device pointer")
        return compare_bytes(source(name),tensor,scratch)
    for item in rt.plan.resident:
        name = item.weight_name
        result["startup"][name] = compare(name,rt.resident[name])
    lookup = vocab.embedding
    def embedding(ids):
        out = lookup(ids)
        indices = ids.detach().cpu().reshape(-1).tolist()
        table = source("model.embed_tokens.weight")
        size = len(indices)*g3.HIDDEN*2
        require(out.device==device and out.dtype==table.dtype==torch.bfloat16 and out.is_contiguous()
                and out.shape==(*ids.shape,g3.HIDDEN) and size<=len(scratch)
                and vocab.embedding_staging.is_pinned() and vocab.last_embedding_h2d_bytes==size,
                "wrong embedding H2D or staging")
        # embedding() queued compute_stream.wait_event(embedding_ready).
        with torch.cuda.stream(rt.compute_stream):
            buf = scratch[:size].view(len(indices),-1)
            buf.copy_(out.detach().view(len(indices),-1).view(torch.uint8),non_blocking=False)
        require(all(type(t) is int and 0<=t<len(table) and torch.equal(buf[i],table[t].view(torch.uint8))
                    for i,t in enumerate(indices)),"wrong materialized embedding")
        result["embeddings"].append(dict(ids=indices,bytes=size))
        return out
    stack.enter_context(patch.object(vocab,"embedding",embedding))
    def wrap(fn, placement):
        def probe(unit,*args):
            views = fn(unit,*args)
            require(torch.cuda.current_stream(device)==rt.compute_stream, "weight observer escaped compute stream")
            if unit.unit_id=="layer_0000.qkv":
                result["passes"].append([])
            require(set(views)=={x.weight_name for x in unit.tensors},"wrong device matrix set")
            if placement=="streamed":
                slot, = args
                require(any(slot is x for x in rt.transfer_slots)
                        and all(views[name].data_ptr()==slot.data_ptr()+off
                                for name,_,_,_,off in layout["shards"][unit.unit_id]),"wrong device slot offsets")
            rows = [[name,compare(name,tensor)] for name,tensor in views.items()]
            result["passes"][-1].append(dict(unit=unit.unit_id,storage=placement,weights=rows))
            return views
        return probe
    stack.enter_context(patch.object(rt,"_raw_views",wrap(rt._raw_views,"streamed")))
    stack.enter_context(patch.object(rt.resident,"raw_views",wrap(rt.resident.raw_views,"resident")))
    return result


def _request(service, binding, original, rid, *, work=None):
    scheduler = service.scheduler
    rt, kv, ex = scheduler.model_runtime, scheduler.kv_runtime, scheduler.executor
    policy = scheduler.precision_policy
    require((work is not None)==rt._capture_transfers==(ex.logits_observer is not None)
            and (work is not None)==(kv._metrics._route_event_sink is not None), "observer leaked into timing")
    g3._live(binding)
    body = dict(original, request_id=rid)
    steps, done = [], None
    start_ns, start = time.time_ns(), time.perf_counter()
    req = service.submit_body(body,start,_timing_scope="in_process_to_service_queue")
    with policy.window() as forwards, closing(service.events(req.request_id)) as stream:
        for kind, data in stream:
            now = time.perf_counter()
            if kind=="done":
                done = data
                continue
            require(kind=="token" and done is None, "70B service failed: "+str(data)[:512])
            tick = len(steps)
            require(len(forwards)==tick+1 and forwards[-1]["precision"] is policy.last,
                    "missing or overlapping 70B service forwards")
            stats = rt.transfer_stats()
            ledger = stats.pop("last_work_item")
            if work is not None:
                require(ledger is work["physical_work"][tick]["transfers"], "foreign transfer receipt")
            elapsed = now-start
            steps.append(dict(forwards[-1],step=tick,token=data["token_id"],elapsed_s=elapsed,
                              precision_count=policy.count,
                              embedding=ex.vocab_runtime.last_embedding_h2d_bytes,counters=stats,
                              copy_payload=ledger["payload_bytes"],copy_commands=ledger["commands"],
                              copy_phase=ledger["phase"],capture=rt._capture_transfers))
    elapsed = time.perf_counter()-start
    g3._live(binding)
    require(done==dict(status="finished",finish_reason="length",output_tokens=g3.OUTPUT)
            and len(steps)==g3.OUTPUT and not service.cleanup_errors and not service.streams,
            "70B service did not drain")
    current = kv.quiesce()
    cleanup = {k:current[k] for k in ("active_requests","kv_pool_allocated_pages","total_pin_count",
               "pending_append_fences","pending_attention_fences","provider_fallback_count")}
    require(not any(cleanup.values()), "70B KV pages or writer events remain outstanding")
    return dict(request=body, started_ns=start_ns, elapsed_s=elapsed, steps=steps, done=done,
                attention=current["actual_attention_execution_summary"],cleanup=cleanup)


def _observe(service, entry, folder, binding, frozen):
    import torch
    from layer_streaming.execution_precision import WorkerPolicy
    from .d3_observe import loaded_weights
    from .soak_route_proof import verify_weights
    scheduler = service.scheduler
    rt,kv,ex = scheduler.model_runtime,scheduler.kv_runtime,scheduler.executor
    require(service.pull_delivery and ex.top_k==1 and not ex.return_full_logits and ex.logits_observer is None
            and not rt._capture_transfers and kv._metrics._route_event_sink is None
            and type(scheduler.precision_policy) is WorkerPolicy and scheduler.precision_policy.count==0,
            "expected fresh ordinary 70B actor")
    kv.attention_backend.verify_runtime_writer(kv)
    require(entry["configured_limits"]==frozen["limits"] and entry["native"]==g3.NATIVE
            and rt.prefetch_depth==frozen["expected"]["prefetch_depth"]
            and rt.slot_count==len(rt.store.staging_slots)==2 and all(x.is_pinned() for x in rt.store.staging_slots)
            and ex.vocab_runtime.stream_embedding and not ex.vocab_runtime.stream_lm_head
            and rt.store.mode.value=="pinned_staging" and rt.resident.load_receipt["device"]=="cuda:0"
            and rt.transformer_placement.resident_layer_ids==tuple(range(frozen["expected"]["prefix"])),
            "runtime differs from the approved 70B arm")
    ref = g3._load(folder.parent/"hf"/"reference.json")
    loaded = loaded_weights((rt.plan.source_name(name),rt.store.view(name)) for name in rt.plan.weights)
    verify_weights(ref["inventory"],loaded)
    require(loaded==ref["loaded"], "HF and Native loaded different weights")
    original = g3._load(folder.parent.parent/"large"/"request.json")
    require(service.tokenizer.encode(" Explain how water travels from the ocean to a mountain lake." * 32,
                add_special_tokens=True)[:g3.INPUT]==original["prompt_tokens"], "tokenizer or G3 prompt changed")
    logits = []
    def selected(x):
        require(tuple(x.shape)==(1,1,g3.VOCAB) and x.dtype==torch.float32 and x.device==rt.device,
                "expected one ordinary complete vocabulary row")
        logits.append(x[0,0].detach().cpu().clone())
    # Restore the original (empty) diagnostic sink after proof of all fences.
    # The measured requests use the same initialized service with no capture.
    with ExitStack() as stack:
        stack.enter_context(patch.object(kv._metrics,"_route_event_sink",None))
        stack.enter_context(patch.object(ex,"logits_observer",selected))
        work = g3._capture(scheduler,stack)
        work["byte_checks"] = _attach_bytes(stack,rt,ex.vocab_runtime)
        diagnostic = _request(service,binding,original,1,work=work)
        work["kv_allocated_at_end"] = diagnostic["cleanup"]["kv_pool_allocated_pages"]
    rows = torch.stack(logits)
    require(rows.shape==(g3.OUTPUT,g3.VOCAB) and torch.isfinite(rows).all().item()
            and rows.argmax(-1).tolist()==[s["token"] for s in diagnostic["steps"]],
            "wrong delivered tokens or nonfinite ordinary logits")
    g3._save(folder/"work.json",work)
    with (folder/"logits.pt").open("xb") as f:
        torch.save(rows,f)
    samples = []
    for i in range(spec.COUNTS["timed"]):
        sample = _request(service,binding,original,2+i)
        require([s["token"] for s in sample["steps"]]==rows.argmax(-1).tolist(),
                "timing path changed the ordinary tokens")
        samples.append(sample)
    return dict(entry=entry, placement=rt.transformer_placement.as_dict(), loaded=loaded, stats=rt.stats,
                startup=rt.resident.load_receipt, pinned=rt.store.pinned_bytes+ex.vocab_runtime.extra_pinned_cpu_bytes,
                prefetch_depth=rt.prefetch_depth, store_generation=rt.store.load_generation,
                diagnostic=diagnostic, timed=samples,physical_pcie_bytes=None)


def run(arm, folder, binding, ticket):
    """Called only after the parent committed the original G3 and independent HF run."""
    import resource
    from .d3_observe import card_identity
    from .research_old_model_replay import research_hw
    from layer_streaming.attention_target import AttentionTarget
    from layer_streaming.entry_manifest import load_manifest, serve_manifest
    from layer_streaming.memory import linux_host_headroom
    from .t06_large import _snapshot
    g3._live(binding)
    entry = load_manifest(folder.parent/(arm+"-entry.json"))
    frozen = g3._load(folder.parent/"plan.json")["controls"][arm]
    require(dict(entry.limits)==spec.controls(arm)==frozen["limits"]
            and dict(entry.native)==g3.NATIVE and entry.checkpoint.name==g3.MODEL
            and frozen==spec.official(entry.checkpoint,arm), "unapproved placement or 70B controls")
    ref = g3._load(folder.parent/"hf"/"reference.json")
    require(ref["session_id"]==binding["session_id"] and ref["checkpoint_sha256"]==entry.sha256,
            "missing independent 70B reference")
    locked = resource.getrlimit(resource.RLIMIT_MEMLOCK)[0]
    available, group = linux_host_headroom()
    budget = frozen["receipt"]["ranks"][0]["streaming_budget"]
    host = budget["host_total_bytes"]+spec.CHUNK
    require(available>=host and (group is None or group>=host)
            and (locked==resource.RLIM_INFINITY or locked>=8*g3.GIB), "insufficient 70B host/locked memory")
    g3._live(binding)
    visible_identity(binding)
    import torch
    hardware = research_hw(torch, AttentionTarget(g3.SM))
    card = card_identity(torch.device("cuda:0"))
    free,total = torch.cuda.mem_get_info(0)
    reserve = max(binding["limits"]["min_free_mib"],g3.LIMITS["safety_margin_mib"])*g3.MIB
    require(card==ref["physical_card"] and hardware==ref["card"] and card["uuid"]==binding["uuid"]
            and card["sm"]==[8,9] and torch.cuda.is_bf16_supported()
            and free-reserve>=budget["gpu_total_bytes"]-g3.LIMITS["safety_margin_mib"]*g3.MIB,
            "70B card, precision or memory drift")
    torch.cuda.set_per_process_memory_fraction((free-reserve)/total,0)
    torch.cuda.reset_peak_memory_stats(0)
    started = time.perf_counter()
    with (folder/"service.jsonl").open("x",encoding="utf8") as f, redirect_stdout(f):
        result = serve_manifest(entry,on_ready=lambda svc,identity:_observe(svc,identity,folder,binding,frozen))
    elapsed = time.perf_counter()-started
    g3._live(binding)
    entry.verify()
    g3._save(folder/"run.json",dict(_snapshot(binding,arm),pid=os.getpid(),card=card,hardware=hardware,
        elapsed_s=elapsed,memlock=locked,host_available=available,cgroup_free=group,
        allocated=torch.cuda.max_memory_allocated(0),reserved=torch.cuda.max_memory_reserved(0),
        rss_peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,free_cuda=free,total_cuda=total,
        reserve=reserve,entry_sha256=ticket["files"][arm+"-entry.json"],run=result))
