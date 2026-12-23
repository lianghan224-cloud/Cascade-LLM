"""Rank-local Dense capacity and ownership. Pinned RAM and prefetch are not extra pools."""
from dataclasses import dataclass
import math
import time
from .kv.resource_audit import KVResourceSnapshot


def nbytes(t):
    return 0 if t is None else int(t.numel()*t.element_size())


def nonnegative(n,name):
    if type(n) is not int or n<0: raise ValueError("invalid "+name)
    return n


@dataclass(frozen=True)
class RankEnvelope:
    estimate: object
    page_size: int
    max_tokens: int
    phase_workspace: int

    def __post_init__(self):
        e=self.estimate
        for name,n in e.as_dict().items(): nonnegative(n,name)
        if (nonnegative(self.page_size,"page_size")<1 or nonnegative(self.max_tokens,"max_tokens")<1 or nonnegative(self.phase_workspace,"phase_workspace")<0 or
                e.host_total_bytes != e.host_pageable_bytes+e.host_pinned_bytes+e.host_load_temp_bytes or
                e.gpu_weight_bytes != e.gpu_resident_bytes+e.gpu_transfer_slots_bytes+e.gpu_workspace_bytes or
                e.gpu_total_bytes < e.gpu_weight_bytes+e.gpu_kv_bytes+e.gpu_activation_bytes+self.phase_workspace):
            raise ValueError("inconsistent rank resource envelope")

    def check_live(self, *, resident, transfers, workspace, kv, pinned, pageable):
        e=self.estimate
        pairs=(("resident",resident,e.gpu_resident_bytes),("transfer_slots",transfers,e.gpu_transfer_slots_bytes),
               ("workspace_slots",workspace,e.gpu_workspace_bytes),("KV",kv,e.gpu_kv_bytes),
               ("host_pinned",pinned,e.host_pinned_bytes),("host_pageable",pageable,e.host_pageable_bytes))
        for name,live,limit in pairs:
            if nonnegative(live,name)>limit: raise BufferError(name+" exceeds rank reservation")

    def check_step(self,tokens,attention_workspace):
        if not 0<nonnegative(tokens,"step tokens")<=self.max_tokens:
            raise BufferError("packed step exceeds reserved token/activation envelope")
        if nonnegative(attention_workspace,"attention workspace")>self.phase_workspace:
            raise BufferError("attention workspace not reserved")


def _cpu_weight_bytes(rt):
    """Count underlying allocations once even for tied or packed weight views."""
    import torch
    if not isinstance(getattr(rt, "weights", None), dict) or not rt.weights:
        raise ValueError("CPU inspection requires actual loaded CPU weight tensors")
    allocations = {}
    for t in rt.weights.values():
        if not torch.is_tensor(t) or t.device.type != "cpu":
            raise ValueError("unexpected non-CPU weight")
        mem = t.untyped_storage()
        allocations[mem.data_ptr()] = mem.nbytes()
    return sum(allocations.values())


def capture_dense_resources(scheduler, *, sample_card=False):
    """Inspect a stable rank boundary. CPU does not query any CUDA state.
    Torch peaks are process peaks since reset; RSS already includes pinned pages.
    """
    import torch
    if type(sample_card) is not bool:
        raise TypeError("sample_card must be bool")
    with scheduler._lock:
        rt, kv = scheduler.model_runtime, scheduler.kv_runtime
        device = torch.device(kv.device)
        if (getattr(kv, "active_tier_enabled", False) or scheduler._hybrid is not None
                or getattr(rt, "run_batch_work_item", None) is not None):
            raise ValueError("D1 probe only supports local Dense GPU KV or CPU reference")
        if torch.device(rt.device) != device:
            raise ValueError("scheduler, weight and KV device disagree")
        kb = nbytes(kv.store.keys) + nbytes(kv.store.values)
        env = getattr(rt, "resource_envelope", None)
        estimate = None
        leases = {"weight_slots": 0, "transfer_quarantined": 0, "transfer_fault": 0,
                  "staging_leases": 0, "device_leases": 0, "prefetch_jobs": 0, "weight_fences": 0}
        persistent = {}
        allocator = card = None
        if device.type == "cuda":
            if not isinstance(env, RankEnvelope):
                raise ValueError("unbound Dense rank budget; cannot certify")
            e = env.estimate
            store = rt.store.resource_stats()
            v = getattr(scheduler.executor, "vocab_runtime", None)
            pinned = store["pinned_bytes"] + (v.extra_pinned_cpu_bytes if v is not None else 0)
            allocated = dict(resident=rt.resident.nbytes,transfers=sum(map(nbytes, rt.transfer_slots)),
                             workspace=sum(map(nbytes, rt.workspace_slots)),kv=kb,
                             pinned=pinned,pageable=store["pageable_bytes"])
            env.check_live(**allocated)
            persistent.update(allocated)
            pipeline = rt.pipeline.resource_stats()
            w = rt.transfer_stats()
            leases.update(weight_slots=w["owned_transfer_slots_live"],transfer_quarantined=w["unproved_transfer_slots"],
                          transfer_fault=int(w["failed_or_quarantined"] or pipeline["failed"]),
                          staging_leases=pipeline["staging_queue_capacity"]-pipeline["staging_queue_depth"],
                          device_leases=pipeline["free_slot_queue_capacity"]-pipeline["free_slot_queue_depth"],
                          prefetch_jobs=sum(pipeline[k] for k in
                          ("source_queue_depth","ready_queue_depth","producer_request_queue_depth")))
            events = [*rt.ready_events,*rt.free_events,rt.start_event,rt.resident_done_event]
            if v is not None:
                events.extend([*v.ready_events,*v.free_events,v.embedding_ready,v.lm_head_input_ready])
            leases["weight_fences"] = sum(not event.query() for event in events if event is not None)
            estimate = {**e.as_dict(), "phase_workspace_reserve":env.phase_workspace,
                        "packed_token_limit":env.max_tokens}
            if sample_card:
                f,total=torch.cuda.mem_get_info(device)
                card={"device_total":int(total),"device_used":int(total-f),
                      "scope":"CUDA-visible device, all processes; not process allocation"}
        elif device.type == "cpu":
            if sample_card:
                raise ValueError("CPU reference cannot measure a GPU")
            persistent.update(pageable_weights_storage=_cpu_weight_bytes(rt), kv=kb, pinned=0)
            pinned=0
        else:
            raise ValueError("unsupported D1 device")
        k = KVResourceSnapshot.capture(kv, pinned_bytes=pinned)
        if k.page_total<1 or kb % k.page_total or k.page_free+k.page_allocated != k.page_total:
            raise ValueError("inconsistent KV page capacity")
        if k.prefix_pages or k.rgkv_records:
            raise ValueError("D1 Dense snapshot cannot attribute prefix/sparse shared KV owners")
        if device.type=="cuda":
            allocator={"active":k.cuda_allocated,"reserved":k.cuda_reserved,
                       "peak_active":int(torch.cuda.max_memory_allocated(device)),
                       "peak_reserved":int(torch.cuda.max_memory_reserved(device))}
        reserved=sum((s.block_table.max_length + kv.page_size-1)//kv.page_size for s in kv.request_table.values())
        owners={"queued":len(scheduler.queued),"active":len(scheduler.active),"cancelling":len(scheduler._cancelling),
                "states":len(tuple(kv.request_table.values())),"tracked_requests":len(scheduler.requests),
                "request_pages":k.page_allocated,"kv_refs":k.ref_total,"kv_owners":k.owner_total,"kv_pins":k.pin_total,
                "compute_leases":k.inflight_compute,"io_leases":k.inflight_io,"pending_events":k.pending_fences,
                "pending_appends":k.pending_append,**leases}
        if any(type(x) is not int or x<0 for x in owners.values()):
            raise ValueError("invalid resource ownership count")
        return {"schema":"cascade.d1.snapshot.v1","device":str(device),"time":time.monotonic(),
                "scheduler":scheduler.shutdown_state,"estimate":estimate,"persistent_allocations":persistent,
                "kv":{"capacity_pages":k.page_total,"reserved_request_pages":reserved,"live_bytes":k.page_allocated*(kb//k.page_total),
                      "peak_bytes":k.page_peak_allocated*(kb//k.page_total),"page_bytes":kb//k.page_total},
                "ownership":owners,"allocator":allocator,"card":card,"rss":k.cpu_rss,
                "scope":"physical pools are persistent; prefetch borrows slots; pinned is included in RSS"}

OWNERS = frozenset(("queued active cancelling states tracked_requests request_pages kv_refs kv_owners kv_pins "
 "compute_leases io_leases pending_events pending_appends weight_slots transfer_quarantined transfer_fault "
 "staging_leases device_leases prefetch_jobs weight_fences").split())


def require_empty(s, *, gpu):
    if (s["schema"] != "cascade.d1.snapshot.v1" or s["scheduler"]!="open" or
        any(nonnegative(v,k) for k,v in s["ownership"].items()) or set(s["ownership"])!=OWNERS or
        s["kv"]["reserved_request_pages"] or s["kv"]["live_bytes"] or nonnegative(s["rss"],"RSS")<=0):
        raise ValueError("incomplete or nonempty healthy drain")
    if gpu:
        if not str(s["device"]).startswith("cuda") or not s["estimate"] or not s["card"] or not s["allocator"]:
            raise ValueError("missing actual CUDA resource evidence")
        a=s["allocator"]
        if not 0<nonnegative(a["active"],"active")<=a["reserved"] or a["active"]>a["peak_active"] or a["reserved"]>a["peak_reserved"]:
            raise ValueError("inconsistent CUDA allocator readings")
        p=s["persistent_allocations"]
        if not 0 < sum(p[k] for k in ("resident","transfers","workspace","kv")) <= a["active"]:
            raise ValueError("live device pools exceed allocator reading")
        if a["peak_active"] > s["estimate"]["gpu_total_bytes"]:
            raise ValueError("process peak allocated bytes exceeds frozen planned GPU footprint")
    elif s["device"]!="cpu" or s["allocator"] is not None or s["card"] is not None:
        raise ValueError("invalid CPU evidence identity")


def validate_soak(samples, counters, *, gpu):
    if type(gpu) is not bool or len(samples)<2:
        raise ValueError("missing distinct drains")
    for s in samples:
        require_empty(s,gpu=gpu)
    times=[s["time"] for s in samples]
    if not all(math.isfinite(t) for t in times) or not all(b>a for a,b in zip(times,times[1:])):
        raise ValueError("invalid monotonic timeline")
    if (set(counters)!={"submitted","finished","cancelled","failed","replacements","cross_page","mixed_lengths"}
        or any(type(v)!=int or v<0 for v in counters.values())
        or counters["submitted"]!=counters["finished"]+counters["cancelled"] or counters["failed"]
        or not all(counters[k] for k in ("finished","cancelled","replacements","cross_page","mixed_lengths"))):
        raise ValueError("missing outcomes, reuse, mixed lengths or cross-page observation")
    if gpu and (len(samples)<9 or times[-1]-times[0]<8*3600 or counters["finished"]<1000
                or any(b-a>3660 for a,b in zip(times,times[1:]))):
        raise ValueError("insufficient real-card duration, hourly drains or completed requests")
    series={"rss":[s["rss"] for s in samples]}
    if gpu:series["cuda_active"]=[s["allocator"]["active"] for s in samples]
    for k,values in series.items():
        if (values[-1]-values[0]>max(64*1024**2,values[0]*0.05)
           or len(values)>=4 and all(b>a for a,b in zip(values,values[1:]))):
            raise ValueError(k+" grows across comparable post-warmup drains")
    return "GPU_SOAK_PASS" if gpu else "CPU_LIFECYCLE_ONLY"
