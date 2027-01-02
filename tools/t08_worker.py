#!/usr/bin/env python3
"""Local Dense PP execution. CLI is CPU-only. CUDA is an authorized child API."""

from contextlib import ExitStack
from datetime import timedelta
import json
import os
from pathlib import Path
import sys
from threading import Condition, Thread
from time import monotonic

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import torch.distributed as dist

from tools.t08_cpu_group import _json, _layout, _seconds, _unique, main
from tools.t08_cli_trace import _actions
from tools.t08_controls import ComputePolicy, launch_options
from layer_streaming.batch_scheduler import ContinuousBatchScheduler
from layer_streaming.chat import SamplingConfig
from layer_streaming.dense_fusion import fusion_scope, normalize
from layer_streaming.pipeline_rank import build_pipeline_rank
from layer_streaming.pipeline_trace import PipelineTrace
from layer_streaming.pipeline_window import PipelineStage, WindowPipelineRuntime, serve_window_stage
from layer_streaming.pipeline_wire import PipelineWire
from layer_streaming.service import BatchDemandPolicy, StreamingBatchService, make_http_server


def _limits(spec, *, config=None):
    """Resolve the same limits from local headers or sealed archive metadata."""
    prompts = spec.get("requests", ())
    if config is None:
        config = json.loads((Path(spec["checkpoint"]) / "config.json").read_text(encoding="utf8"),
                            object_pairs_hook=_unique)
    context = spec.get("max_context_tokens", config["max_position_embeddings"])
    active = spec.get("max_active", max(len(prompts), spec.get("max_batch_size", 1)))
    width = spec.get("max_batch_size", active)
    page = spec.get("page_size", 16)
    if any(type(n) is not int or n <= 0 for n in (page, active, width, context)):
        raise ValueError("invalid PP page or admission limits")
    chunk = spec.get("prefill_chunk_tokens", min(context, 128))
    limits = dict(max_active=active, max_batch_size=width, prefill_chunk_tokens=chunk,
                  max_context_tokens=context, page_size=page,
                  page_count=spec.get("page_count", active * ((context + page - 1) // page)),
                  max_work_item_tokens=spec.get("max_work_item_tokens", width * chunk),
                  top_k=spec.get("top_k", min(int(SamplingConfig.top_k), config["vocab_size"])),
                  max_inflight=spec.get("max_inflight", 1))
    if any(type(n) is not int or n < 1 for n in limits.values()):
        raise ValueError("all PP capacity limits must be positive integers")
    if "cohort_sizes" in spec:
        sizes=spec["cohort_sizes"]
        if (not isinstance(sizes,list) or not sizes or sum(sizes)!=active or
            any(type(n) is not int or not 0<n<=width for n in sizes)):
            raise ValueError("invalid fixed cohort sizes")
    return limits


def _rank_options(spec, index):
    options = launch_options(spec)
    policy = ComputePolicy.parse(options)
    common = dict(options)
    if policy.active:
        from layer_streaming.dense_compute import packed_mode
        packed = packed_mode(common.get("dense_compute_mode"), common.get("requestwise_linear", True))
        policy.validate(device=spec.get("device", "cpu"), timing=spec.get("timing", False), packed=packed,
                        attention=common.get("attention_mode", "requestwise"),
                        fusions=common.get("fusions", ()), sm=common.get("sm", "sm89"))
    per_rank = spec.get("rank_options")
    if per_rank is not None:
        from tools.t08_plan import rank_budgets
        count = len(spec["layer_counts"])
        if type(index) is not int or not 0 <= index < count:
            raise ValueError("invalid rank budget index")
        common.update(rank_budgets(per_rank, count)[index])
    return common


def _cli(scheduler, window, spec, out):
    requests = spec.get("requests", ())
    if not requests:
        raise ValueError("CLI requires at least one prompt")
    actions = _actions(spec)
    arrivals = {}
    for row in requests:
        at = row.get("at", 0)
        if (type(at) is not int or at < 0 or type(row["id"]) is not int or row["id"] < 0
                or type(row["prompt"]) is not list or any(type(t) is not int for t in row["prompt"])
                or type(row.get("seed", 0)) is not int or type(row["max_new_tokens"]) is not int
                or set(row) - {"id", "at", "prompt", "max_new_tokens", "sampling", "seed",
                               "eos_token_ids", "forced_ids"}):
            raise ValueError("invalid CLI request")
        arrivals.setdefault(at, []).append(row)
    records = []
    tick = 0
    trace = window.trace

    def terminal():
        for rid, item in list(scheduler.requests.items()):
            if item.status in ("finished", "cancelled"):
                record = dict(id=rid, epoch=getattr(item.remote_admission_receipt, "epoch", None),
                              tokens=list(item.generated), status=item.status)
                records.append(record)
                trace("request_done", **record)
                scheduler.retire(rid)

    def cancel_pending():
        for rid in action.get("cancel_inflight", ()):
            if not any(rid in f.ticket.ids for f in window.pending):
                raise ValueError("cancellation did not target an in-flight request")
            item = scheduler.cancel(rid)
            trace("cancel_inflight", id=rid, epoch=item.remote_admission_receipt.epoch,
                  occupied=len(window.pending), capacity=window.max_inflight,
                  free_pages=scheduler.kv_runtime.page_pool.free_pages)

    def cancel_inflight():
        if not action.get("cancel_inflight"):
            return
        failures = []

        def cancel():
            try:
                cancel_pending()
            except BaseException as exc:
                failures.append(exc)

        # A separate consumer must be able to cancel even with no free slot.
        consumer = Thread(target=cancel, name="pp-cancel", daemon=True)
        consumer.start()
        consumer.join(timeout=window.timeout_seconds)
        if consumer.is_alive():
            raise TimeoutError("PP cancellation blocked by the compute owner")
        if failures:
            raise failures[0]

    while arrivals or scheduler.requests:
        if not scheduler.requests and tick not in arrivals:
            tick = min(arrivals)
        action = actions.pop(tick, {})
        for rid in action.get("cancel", ()):
            scheduler.cancel(rid)
            trace("cancel", id=rid, at=tick)
        if action.get("cancel"):
            scheduler.drain_cancellations()
            terminal()
        for row in arrivals.pop(tick, ()):
            sampling = SamplingConfig.for_executor(scheduler.executor,
                        max_new_tokens=row["max_new_tokens"], **row.get("sampling", {}))
            scheduler.submit(row["id"], row["prompt"], sampling, row.get("eos_token_ids", ()),
                             row.get("seed", 0), forced_ids=row.get("forced_ids"))
            trace("submitted", id=row["id"], at=tick, prompt_length=len(row["prompt"]),
                  requested=row["max_new_tokens"])
        if "reorder" in action:
            scheduler.admit()
            order = action["reorder"]
            current = {r.request_id: r for r in scheduler.active}
            if len(order) != len(current) or set(order) != set(current):
                raise ValueError("reorder must permute the current active request IDs")
            scheduler.active.clear()
            scheduler.active.extend(current[i] for i in order)
            trace("reorder", at=tick, ids=order)
        if scheduler.requests:
            window.before_collect = cancel_inflight
            scheduler.step()
            terminal()
            if scheduler.queued and not scheduler.active:
                scheduler.admit()
                if scheduler.queued and not scheduler.active:
                    raise RuntimeError("PP admission made no progress")
        tick += 1
    if actions:
        raise ValueError("unconsumed PP scenario actions")
    scheduler.close()
    _json(out / "result.json", dict(session=trace.session, requests=records, steps=window.step + 1,
                                    **ComputePolicy.parse(spec.get("options", {})).stamp(),
                                    microbatches=window.next_microbatch, drained=True))


class PairedArrivalService(StreamingBatchService):
    """Loopback timing only. Reproduce the same arrivals without changing scheduler policy."""
    def __init__(self,*args,prompts,trace,**kwargs):
        self._order=tuple(tuple(p) for p in prompts)
        self._arrival=Condition()
        self._index=0
        self._trace=trace
        super().__init__(*args,**kwargs)

    def submit(self,request_id,prompt_tokens,**kwargs):
        from tools.t07_selection import digest as fingerprint
        tokens=tuple(prompt_tokens)
        with self._arrival:
            if not self._arrival.wait_for(lambda:tokens==self._order[self._index%len(self._order)],timeout=10):
                raise TimeoutError("unmatched client arrival")
            with self.lock:
                result=super().submit(request_id,tokens,**kwargs)
                self._trace("client_input",id=self.last_request_id,index=self._index,
                            prompt_sha256=fingerprint(tokens))
                self._index+=1
            self._arrival.notify_all()
            return result

    def _paired_ready(self):
        # The arrival barrier closes once per trial. Earlier microbatches
        # may finish before a shorter final wave has consumed its last token.
        pending=self.streams.keys()-self.completed
        return (self._index>0 and self._index%len(self._order)==0 and
                bool(pending) and pending<=self._consumer_demand)

    def pump(self):
        with self.lock:
            if not self._paired_ready():
                self._expire_batch_consumers()
                return False
        return super().pump()


def _http(scheduler, window, spec, out):
    http = spec["http"]
    if spec.get("requests") or spec.get("actions") or set(http) - {
            "host", "port", "stop_file", "timeout_seconds", "idle_lease_seconds", "eos_token_ids",
            "tokenizer","paired_prompts"}:
        raise ValueError("HTTP service and CLI workloads are separate")
    host = http.get("host", "127.0.0.1")
    if host != "127.0.0.1":
        raise ValueError("PP diagnostic HTTP is loopback only")
    port = http.get("port", 0)
    stop = Path(http.get("stop_file", out / "stop"))
    if (stop.exists() or type(port) is not int or not 0 <= port <= 65535
            or type(http.get("tokenizer", False)) is not bool):
        raise ValueError("stale HTTP stop file or invalid port")
    timeout = _seconds(http.get("timeout_seconds", 60))
    tokenizer = None
    if http.get("tokenizer", False):
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(spec["checkpoint"], local_files_only=True,
                                                  trust_remote_code=False)
    trace = window.trace
    service_type=StreamingBatchService
    extra={}
    if "paired_prompts" in http:
        if not spec.get("timing") or not 0<len(http["paired_prompts"])<=spec["max_active"]:
            raise ValueError("paired arrival barrier is reserved for bounded timing")
        service_type=PairedArrivalService
        extra=dict(prompts=http["paired_prompts"],trace=trace)
    service = service_type(scheduler, tokenizer=tokenizer, pull_delivery=True,**extra,
                default_eos_token_ids=http.get("eos_token_ids", ()),
                batch_demand_policy=BatchDemandPolicy(http.get("idle_lease_seconds", 15)))

    def written(rid, frame, receipt, token_offset):
        epoch = None if receipt is None else receipt.epoch
        position = None if receipt is None else receipt.prompt_length + token_offset - 1
        if frame is None:
            trace("write_unknown", id=rid, epoch=epoch, next_position=position)
        else:
            name, payload = frame.decode("utf8").splitlines()[:2]
            trace("service_write", id=rid, epoch=epoch, sse=name.removeprefix("event: "),
                  position=position if name == "event: token" else None,
                  value=json.loads(payload.removeprefix("data: ")), client_receipt="unknown")

    service.delivery_observer = written
    with make_http_server(service, host, port, readiness=lambda: (
            service.is_ready(), dict(session=trace.session))) as server:
        server.daemon_threads = False
        server.timeout = 0.1
        try:
            ready = dict(host=host, port=server.server_port, session=trace.session)
            if "paired_prompts" in http:
                from tools.t08_clock import stamp
                _json(out / "clock.json", stamp(trace.session, "service"))
            temp = out / "starting.json"
            _json(temp, ready)
            temp.replace(out / "ready.json")
            trace("listening", **{k: ready[k] for k in ("host", "port")})
            deadline = monotonic() + timeout
            while not stop.exists() and monotonic() < deadline and service.is_ready():
                server.handle_request()
            if not service.is_ready():
                raise RuntimeError("PP service worker failed")
        finally:
            service.close()
    if service.cleanup_errors or service._fatal_error:
        raise RuntimeError("unproven PP HTTP cleanup")
    _json(out / "result.json", dict(session=trace.session, steps=window.step + 1,
                                    **ComputePolicy.parse(spec.get("options", {})).stamp(),
                                    microbatches=window.next_microbatch, drained=True))


def _initialize_group(stack, *, spec, rank, count, device, timeout):
    if dist.is_initialized():
        raise RuntimeError("PP workers need a fresh process group")
    method = spec["init_method"]
    if type(method) is not str or not method.startswith(("file:///", "tcp://127.0.0.1:")):
        raise ValueError("PP requires a local private rendezvous")
    # Idle service time and model loading may take longer than one work item.
    # P2P work itself uses its own shorter monotonic deadline.
    group_lease = timedelta(seconds=max(timeout, _seconds(spec.get("startup_seconds", 120))))
    dist.init_process_group("gloo", init_method=method, rank=rank, world_size=count, timeout=group_lease)
    stack.callback(dist.destroy_process_group)
    if device.type != "cuda":
        return None
    group = dist.new_group(ranks=list(range(count)), backend="nccl", timeout=timedelta(seconds=timeout))
    stack.callback(dist.destroy_process_group, group)
    return group


def _ignore():
    return None


@torch.inference_mode()
def run_rank(spec, rank, *, device, check_authorization=None):
    """Run inside one explicitly assigned worker. The outer launcher owns the lease."""
    device = torch.device(device)
    topology = _layout(spec)
    if (device.type != spec.get("device", "cpu") or type(rank) is not int
            or not 0 <= rank < len(topology)):
        raise ValueError("worker device or rank does not match this spec")
    if device.type == "cuda":
        if device.index is None or not callable(check_authorization):
            raise PermissionError("CUDA worker needs a verified local ordinal and an active lease")
        verify_lease = check_authorization

        def check_authorization():
            if verify_lease() is False:
                raise PermissionError("CUDA worker authorization was denied")

        check_authorization()
    elif check_authorization is None:
        check_authorization = _ignore
    local = spec.get("local", False) or len(topology) == 1
    if local and rank:
        raise ValueError("local cut-by-cut comparison has a single process owner")
    out = Path(spec["output"])
    timeout = _seconds(spec.get("timeout_seconds", 30))
    limits = _limits(spec)
    session = spec["session"]
    if type(session) is not str or not session:
        raise ValueError("missing unique PP session")
    observe = spec.get("observe", True)
    diagnostic = spec.get("diagnostic", False)
    capture = spec.get("capture_logits", False)
    activations = spec.get("capture_activations", False)
    if spec.get("cpu_hold", False) and (
            device.type != "cpu" or local or not observe or "http" in spec or limits["max_inflight"] < 2):
        raise ValueError("overlap probe needs an observed multi-process CPU window")
    if spec.get("timing") and any((diagnostic, observe, capture, activations)):
        raise ValueError("PP timing prohibits instrumented or full-readback execution")
    with ExitStack() as stack:
        indices = range(len(topology)) if local else (rank,)
        traces = {}
        for i in indices:
            trace = PipelineTrace(out, i, session, observe=observe, capture_logits=capture,
                                  capture_activations=activations)
            traces[i] = trace
            stack.callback(trace.close)
        trace = traces[rank]
        if spec.get("cpu_hold", False):
            from tools.t08_worker_probe import attach_cpu_hold
            attach_cpu_hold(trace, first=0, last=len(topology) - 1, timeout=timeout)
        try:
            group = None
            if not local:
                group = _initialize_group(stack, spec=spec, rank=rank, count=len(topology),
                                          device=device, timeout=timeout)
            common = spec.get("options", {})
            fusions = normalize(common.get("fusions", ()))
            def observe_fusion(record):
                owner, = (target for target in traces.values() if target._current is not None)
                owner.fusion(record)

            if fusions:
                stack.enter_context(fusion_scope(fusions, observer=observe_fusion if observe else None))
            stages = []
            for i in indices:
                check_authorization()
                options = _rank_options(spec, i)
                engine = stack.enter_context(build_pipeline_rank(
                    Path(spec["checkpoint"]), topology, i, device=device, **limits, **options,
                    return_logits=capture and i == len(topology) - 1))
                stage = PipelineStage(engine, traces[i], limits=limits, diagnostic=diagnostic,
                                      check_authorization=check_authorization)
                stages.append(stage)
                binding = ComputePolicy.from_rank(engine.spec)
                if binding != ComputePolicy.parse(options):
                    raise ValueError("planned rank policy differs from admitted controls")
                observed = binding.stamp()
                if engine.spec.preparation is not None:
                    observed["preparation"] = engine.spec.preparation.as_dict()
                timed = {}
                if spec.get("timing"):
                    from tools.t08_client import timing_identity
                    timed = dict(timing_work=timing_identity(spec), prefetch_depth=options["prefetch_depth"])
                traces[i]("rank_open", logical_device=stage.rank.device, local_device=str(device),
                          layer_start=stage.rank.layer_start, layer_stop=stage.rank.layer_stop,
                          host_weight_bytes=stage.rank.host_weight_bytes,
                          local_weights=stage.rank.weight_names, limits=limits,
                          precision=str(engine.kv_runtime.dtype), fusions=fusions,
                          attention_mode=engine.spec.attention_mode,
                          **binding.flags(), **observed,
                          requestwise_linear=engine.executor.requestwise_linear,
                          timings=engine.timings_seconds, **timed)
                if observe:
                    traces[i]("rank_load", **engine.weight_receipt(), **binding.stamp())
            first = stages[0]
            wire = None
            if not local:
                # Admission may contain all live owners. Token-wise diagnostics
                # are represented by a digest, never an unbounded receive size.
                from layer_streaming.pipeline_wire import header_limit as frame_limit
                header_limit = frame_limit(limits["max_active"])
                wire = PipelineWire(first.topology, rank, device, session, timeout,
                    activation_group=group, max_header_bytes=header_limit, trace=trace,
                    contract=dict(topology=topology, cohorts=spec.get("cohort_sizes"), limits=limits, options=common,
                                  diagnostic=diagnostic, observe=observe, capture=capture,
                                  activations=activations, checkpoint=str(Path(spec["checkpoint"]).resolve())))
            if first.rank != first.topology[0]:
                idle = _seconds(spec.get("idle_timeout_seconds", max(timeout, 60)))
                if "http" in spec:
                    idle = max(idle, _seconds(spec["http"].get("timeout_seconds", 60)) + timeout)
                serve_window_stage(first, wire, idle_timeout=idle)
            else:
                runtime = WindowPipelineRuntime(stages, wire=wire, max_inflight=limits["max_inflight"],
                                                timeout_seconds=timeout)
                runtime.cohort_sizes = tuple(spec.get("cohort_sizes", ()))
                binding = first.engine.bind(runtime)
                scheduler = ContinuousBatchScheduler.scheduled(
                    first.kv, first.engine.executor, runtime, schedule_binding=binding,
                    max_queued=spec.get("max_queued", max(limits["max_active"], len(spec.get("requests", ())))),
                    **{k: limits[k] for k in ("max_active", "max_batch_size", "prefill_chunk_tokens",
                                              "max_context_tokens")})
                runner = _http if "http" in spec else _cli
                runner(scheduler, runtime, spec, out)
            check_authorization()
        except BaseException as error:
            trace("isolation_required", reason=repr(error), reusable=False)
            raise


if __name__ == "__main__":
    main()
