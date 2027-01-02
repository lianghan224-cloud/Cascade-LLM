"""Supervised G0/G1 smoke for one rental L40S. Never grants qualification.

Only the launcher can supply a live binding. Import and offline evidence checks
use the standard library. Run in a fresh child with --out NEW_DIRECTORY.
"""
import argparse
import csv
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import threading
import time
from types import SimpleNamespace

from tools import practical_kineto as kineto
from tools.practical_device import active, pci_address, require, verify_driver, visible_identity

SM = "sm89"
NAME = "NVIDIA L40S"
GEOMETRY = (32, 8, 128)
PAGE = 16
LAYERS = 2  # First layer still has an in-flight append when attention starts.
MIB = 1 << 20
COPY_BYTES = 16 * MIB
SAMPLES = 5
WORKSPACE = 8 * MIB


def _admit(binding):
    require(binding["mode"] == "rental" and binding["sm"] == SM and binding["name"] == NAME,
            "requires an active rental binding for one NVIDIA L40S SM89")
    expiry = binding["authorization"]["expires_at"]
    require(type(expiry) in (int, float) and math.isfinite(expiry) and expiry > time.time(),
            "rental must have a finite future expiry")


def _live(binding):
    require(active(os.environ) == binding, "rental authorization changed")
    _admit(binding)


def _parse_link(raw, binding):
    rows = list(csv.reader(raw.splitlines(), skipinitialspace=True))
    require(len(rows) == 1 and len(rows[0]) == 8, "missing or ambiguous PCIe observation")
    uid, bus, name, *numbers = (x.strip() for x in rows[0])
    require(uid == binding["uuid"] and pci_address(bus) == pci_address(binding["pci"])
            and name == binding["name"], "PCIe observation belongs to a different card")
    generation, max_gen, width, max_width, memory = map(int, numbers)
    require(1 <= generation <= max_gen and width in (1, 2, 4, 8, 16)
            and max_width in (1, 2, 4, 8, 16) and width <= max_width,
            "invalid negotiated PCIe link")
    # ECC and driver reservations can reduce addressable memory below 48 GiB.
    require(44 * 1024 <= memory <= 48 * 1024, "unexpected L40S framebuffer capacity")
    return dict(uuid=uid, pci=pci_address(bus), generation=generation, max_generation=max_gen,
                width=width, max_width=max_width, memory_mib=memory)


def _link(binding, path):
    _live(binding)
    fields = ("uuid,pci.bus_id,name,pcie.link.gen.current,pcie.link.gen.max,"
              "pcie.link.width.current,pcie.link.width.max,memory.total")
    raw = subprocess.check_output(["nvidia-smi", "-i", binding["uuid"], "--query-gpu=" + fields,
                                   "--format=csv,noheader,nounits"], timeout=6, text=True)
    path.write_text(raw, encoding="utf8")
    return _parse_link(raw, binding)


def _mapped(stem):
    # Query the exact library in this process. Do not let another installation
    # on LD_LIBRARY_PATH supply version evidence for an unrelated binary.
    paths = set()
    for line in Path("/proc/self/maps").read_text().splitlines():
        fields = line.split(maxsplit=5)
        if len(fields) == 6 and re.fullmatch(stem + r"\.so(?:\.[0-9]+)*", Path(fields[-1]).name):
            paths.add(Path(fields[-1]).resolve(strict=True))
    require(len(paths) == 1, "expected one loaded " + stem)
    return paths.pop()


def _libraries(module):
    nvrtc, cupti = _mapped("libnvrtc"), _mapped("libcupti")
    major, minor, api = ctypes.c_int(), ctypes.c_int(), ctypes.c_uint()
    profile = ctypes.CDLL(str(cupti), mode=os.RTLD_NOLOAD)
    require(profile.cuptiGetVersion(ctypes.byref(api)) == 0 and api.value > 0,
            "CUPTI version unavailable")
    require(module._nvrtc.nvrtcVersion(ctypes.byref(major), ctypes.byref(minor)) == 0
            and major.value > 0 and minor.value >= 0, "NVRTC version unavailable")
    return dict(nvrtc=dict(path=str(nvrtc), version=[major.value, minor.value]),
                cupti=dict(path=str(cupti), api_version=api.value))


def _bandwidth(ms):
    require(len(ms) == SAMPLES and all(kineto.duration(t) for t in ms),
            "missing or invalid H2D event durations")
    return dict(bytes_per_copy=COPY_BYTES, samples_ms=ms, warmup_copies=1, pinned=True,
                aggregate_GB_s=COPY_BYTES * SAMPLES / (math.fsum(ms) * 1e6))


def _copy(torch, stream):
    host = torch.empty(COPY_BYTES, dtype=torch.uint8, device="cpu", pin_memory=True)
    require(host.is_pinned(), "H2D source is not pinned")
    host.random_(generator=torch.Generator().manual_seed(431))
    with torch.cuda.stream(stream):
        dest = torch.empty_like(host, device="cuda:0")
        dest.copy_(host, non_blocking=True)
        pairs = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                 for _ in range(SAMPLES)]
        for start, end in pairs:
            start.record(stream)
            dest.copy_(host, non_blocking=True)
            end.record(stream)
        pairs[-1][1].synchronize()
        require(torch.equal(dest.cpu(), host), "H2D readback mismatch")
    return _bandwidth([start.elapsed_time(end) for start, end in pairs])


def _plan():
    from layer_streaming.attention.paged.native_varlen_research import NativeVarlenResearchPlan, SDPA
    from layer_streaming.attention_target import AttentionTarget
    return NativeVarlenResearchPlan(AttentionTarget(SM), provider=SDPA, device_index=0,
        geometry=GEOMETRY, page_size=PAGE, max_batch_requests=1, max_visible_length=PAGE + 1,
        max_prefill_tokens=PAGE, max_prefill_batch_tokens=PAGE, workspace_bytes=WORKSPACE)


def _writer(runtime, folder):
    from layer_streaming.kv.cuda_writer import NativeCUDAKVWriter, writer_identity
    from layer_streaming.providers.generic_cuda.nvrtc import compile_options
    writer = runtime.kv_kernel_backend
    require(type(writer) is NativeCUDAKVWriter and writer.architecture == SM, "wrong KV writer")
    module = writer._module(runtime.device)
    ptx = module._ptx_buffer.value
    identity = writer_identity(SM)
    require(module.architecture == SM and module.function_names == ("append_kv_u16",)
            and hashlib.sha256(module.source.encode()).hexdigest() == identity["source_sha256"]
            and re.search(rb"(?m)^\s*\.target\s+sm_89\b", ptx)
            and re.search(rb"\.entry\s+append_kv_u16\b", ptx), "wrong Native writer PTX or target")
    (folder / "writer.ptx").write_bytes(ptx)
    return module, dict(identity, target=SM, options=[b.decode() for b in compile_options(SM)],
                        ptx_sha256=hashlib.sha256(ptx).hexdigest())


class _Archive:
    """Keep the complete Chrome trace, including driver launches outside SDPA."""
    def __init__(self, folder):
        self.root = folder

    def segment(self, segment):
        shutil.copyfile(self.root / "kineto.partial.json", self.root / "kineto.json")


def _activity(folder, trace, steps, card, pid=None):
    pid = os.getpid() if pid is None else pid
    rows = kineto.replay_trace(trace, steps, layers=LAYERS, pid=pid, card=card,
                               geometry=GEOMETRY)
    ops = [op for row in rows for op in row["operations"]]
    require(len(ops) == len(steps) * LAYERS and all(op["leaf"] == kineto.FLASH for op in ops),
            "expected physical Flash SDPA for every Prefill and Decode")
    copies = [c for row in rows for c in row["h2d"] if c["nbytes"] == COPY_BYTES]
    require(len(copies) == SAMPLES + 1, "missing pinned H2D activities")
    data = (folder / "kineto.json").read_bytes()
    events = [e for e in json.loads(data)["traceEvents"] if e.get("ph") == "X" and "cat" in e]
    kernels = [e for e in events if e["cat"] == "kernel" and "append_kv_u16" in e["name"]]
    require(len(kernels) == len(ops), "missing physical Native writer kernels")
    launches = {kineto._corr(e): e for e in events if kineto._launch(e)}
    writers = []
    for event in kernels:
        launch = launches.get(kineto._corr(event))
        require(launch is not None, "unmatched writer launch")
        kineto._host(launch, pid)
        writers.append(kineto._gpu(event, launch))
    writer_ids = {w["stream"] for w in writers}
    flash_ids = {k["stream"] for op in ops for k in op["kernels"]}
    require(len(writer_ids) == len(flash_ids) == 1 and writer_ids.isdisjoint(flash_ids)
            and len({w["correlation"] for w in writers}) == len(writers),
            "ambiguous or same-stream writer and attention activity")
    return dict(trace_sha256=hashlib.sha256(data).hexdigest(), writer_kernels=writers,
                attention=ops, pinned_h2d=copies)


def _dependencies(events, steps, streams):
    """Reconcile submitted, waited and released generations for this bounded probe."""
    from tools.practical_lifecycle import _page, _schedule
    schedule = _schedule(steps, PAGE)
    live, generations, pending, submissions, waits = {}, {}, {}, {}, set()
    pools, ids = set(), set()
    for e in events:
        name = e["name"]
        if name in ("kv_allocate", "kv_release"):
            p = _page(e)
            pool, slot, generation = p[:3]
            pools.add(pool)
            if name == "kv_allocate":
                require(slot < 2 and slot not in live and generation == generations.get(slot, 0) + 1,
                        "stale or busy KV slot")
                live[slot], generations[slot] = p, generation
            else:
                require(live.pop(slot, None) == p and not any(p in v[-1] for v in pending.values()),
                        "released KV before completion")
            continue
        oid, layer, stream, event = e["operation_id"], e["layer"], e["stream"], e["event_id"]
        pages = tuple(map(_page, e["pages"]))
        spec = (layer, stream, event, pages)
        require(event > 0 and pages and all(live.get(p[1]) == p for p in pages),
                "unbound KV event or generation")
        if name == "kv_wait":
            require(pending.pop(oid, None) == spec, "missing matching KV completion")
            continue
        key = e["tick"], layer
        if name == "kv_stream_wait":
            require(key not in waits and pending.get(oid) == spec and layer == 0
                    and submissions.get((key, "kv_write")) == oid
                    and e["target_stream"] == streams["attention"], "unmatched KV dependency")
            waits.add(key)
            continue
        require(name in ("kv_write", "kv_last_read") and (key, name) not in submissions
                and oid not in ids and all(v[2] != event for v in pending.values())
                and {p[3:] for p in pages} == schedule[e["tick"]][name], "invalid KV operation")
        if name == "kv_write":
            require(stream == streams["writer"], "wrong producer stream")
        else:
            before = submissions[key, "kv_write"]
            require(stream == streams["attention"] and (key in waits if layer == 0 else before not in pending),
                    "attention lacks KV producer dependency")
        ids.add(oid)
        submissions[key, name], pending[oid] = oid, spec
    expected = {((i, layer), name) for i in schedule for layer in range(LAYERS)
                for name in ("kv_write", "kv_last_read")}
    require(len(pools) == 1 and generations == {0: 2, 1: 2} and not live and not pending
            and submissions.keys() == expected and waits == {(i, 0) for i in schedule},
            "incomplete KV reuse, waits or cleanup")
    return dict(cross_stream_waits=len(waits), completed_operations=len(ids), reused_pages=2)


def _check_output(torch, qkv, visible, actual, start, count):
    from tools.qualify_paged_hardware import fp32_math_attention
    from layer_streaming.attention.paged.numerical_contract import numerical_error_metrics
    q, k, v = qkv
    end = start + count
    hashes = {}
    for key, original in (("kv_visible_k", k), ("kv_visible_v", v)):
        read = visible[key][0].transpose(0, 1).contiguous().cpu()
        require(torch.equal(read.view(torch.int16), original[:end].view(torch.int16)),
                "writer/gather BF16 payload mismatch")
        hashes[key] = hashlib.sha256(read.view(torch.uint8).numpy().tobytes()).hexdigest()
    reference = fp32_math_attention(q[start:end], k[:end], v[:end], *GEOMETRY[:2], causal=start == 0)
    require(actual.dtype == torch.bfloat16 and actual.device == torch.device("cuda:0"),
            "expected BF16 device output")
    metrics = numerical_error_metrics(reference, actual.cpu())
    require(metrics.max_abs_error < .05 and metrics.cosine_similarity > .999,
            "BF16 attention differs from independent FP32 math")
    return dict(payload_sha256=hashes, fp32_error=metrics.as_dict())


def _run_native(torch, runtime, binding, streams, report, folder):
    from layer_streaming import diagnostic_taps as taps
    from layer_streaming.kv.ready import capture_query_readiness
    from layer_streaming.attention.paged.native_varlen_research import PREFILL, SDPA
    from tools.d3_capture import KinetoSegments

    record = torch.autograd.profiler.record_function
    handles = {key: int(stream.cuda_stream) for key, stream in streams.items()}
    require(len(set(handles.values())) == 3 and min(handles.values()) > 0, "need three side streams")
    events, steps, checks = [], [], []
    visible = {}
    def observe(name, *, tensor=None, **meta):
        if tensor is None:
            events.append(dict(name=name, tick=len(steps)-1, **meta))
        elif name in ("kv_visible_k", "kv_visible_v"):
            visible[name] = tensor

    tracker = KinetoSegments(_Archive(folder))
    tracker.start()
    try:
        with taps.diagnostic_taps(observe):
            for owner in (1, 2):
                _live(binding)
                state = runtime.create_request(PAGE + 1, request_id=owner)
                generator = torch.Generator().manual_seed(856 + owner)
                inputs = [[torch.randn(PAGE + 1, n, GEOMETRY[-1], generator=generator,
                                       device="cpu").bfloat16().pin_memory()
                           for n in (GEOMETRY[0], GEOMETRY[1], GEOMETRY[1])] for _ in range(LAYERS)]
                for phase, start, count in (("prefill", 0, PAGE), ("decode", PAGE, 1)):
                    tick = len(steps)
                    steps.append(dict(tick=tick, phase=phase, owners=[owner], q_lengths=[count],
                                      start_positions=[start], thread=threading.get_native_id()))
                    meta = SimpleNamespace(request_ids=(owner,), starts=(start,),
                                           query_lengths=(count,), phase=phase)
                    with record(kineto.STEP + str(tick)):
                        if tick == 0:
                            report["h2d"] = _copy(torch, streams["writer"])
                            report["pcie"] = _link(binding, folder / "pcie.csv")
                        outputs = []
                        for layer in range(LAYERS):
                            with record(kineto.LAYER + str(layer)):
                                taps.begin_layer(meta, layer)
                                q, k, v = (t[start:start+count] for t in inputs[layer])
                                with torch.cuda.stream(streams["writer"]):
                                    runtime.append((state,), layer, k.to(runtime.device, non_blocking=True),
                                                   v.to(runtime.device, non_blocking=True), (count,))
                                with torch.cuda.stream(streams["query"]):
                                    query = q.to(runtime.device, non_blocking=True)
                                    ready = capture_query_readiness(query)
                                    require(ready.stream == streams["query"], "wrong query producer")
                                with torch.cuda.stream(streams["attention"]):
                                    visible = {}
                                    result = runtime.attend((state,), layer, query, (count,),
                                                            phase=phase, query_ready=ready)
                                    provider = PREFILL if phase == "prefill" else SDPA
                                    require(result.provider_metrics["provider"] == provider,
                                            "wrong attention provider")
                                    outputs.append((visible, result.output))
                        # The last attention still owns its page pins here.
                        # Release must wait on its real event before handing back the slots.
                        if phase == "decode":
                            runtime.release(state)
                        with torch.cuda.stream(streams["attention"]):
                            for layer, (saved, output) in enumerate(outputs):
                                checks.append(_check_output(torch, inputs[layer], saved, output, start, count))
                runtime.quiesce()
                require(runtime.page_pool.free_pages == 2, "unreleased Native pages")
    finally:
        tracker.stop()
    path = folder / "dependencies.json"
    path.write_text(json.dumps(dict(streams=handles, steps=steps, events=events), indent=2), encoding="utf8")
    deps = _dependencies(events, steps, handles)
    routing = runtime.dispatcher.routing_summary()
    require(routing["total_calls"] == len(steps) * LAYERS and routing["fallback_calls"] == 0
            and routing["configured_prefill_calls"] == len(steps) * LAYERS // 2,
            "missing attention calls or fallback")
    report["native"].update(dependencies=deps, streams=handles, checks=checks, routing=routing,
                            page_pool=runtime.page_pool.profile(),
                            dependencies_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    report["activity"] = _activity(folder, tracker.trace, steps, report["card"])


def _probe(binding, folder, report):
    _live(binding)
    visible_identity(binding)
    import torch
    from layer_streaming.kv.runtime import PagedKVRuntime
    from layer_streaming.kv_policy import KVPolicy
    from layer_streaming.attention.paged.native_varlen_research import PREFILL
    from tools.research_old_model_replay import research_hw
    from tools.qualification_common import verify_bound_device

    plan = _plan()
    _live(binding)
    card = research_hw(torch, plan.target)
    verify_driver(binding, card, SM, card["device_name"])
    report["card"] = card
    free, total = torch.cuda.mem_get_info(0)
    reserve = binding["limits"]["min_free_mib"] * MIB
    require(44 * 1024 * MIB <= total <= 48 * 1024 * MIB and free >= reserve + 512 * MIB,
            "unexpected capacity or insufficient rental reserve")
    require(torch.cuda.is_bf16_supported(), "BF16 unavailable")
    torch.cuda.reset_peak_memory_stats(0)
    x = torch.ones((32, 32), device="cuda:0", dtype=torch.bfloat16)
    require(torch.equal((x @ x).cpu(), torch.full((32, 32), 32, dtype=torch.bfloat16)),
            "BF16 matmul failed")
    report["bf16"] = True
    def query(option):
        return subprocess.check_output(["nvidia-smi", "-i", binding["uuid"], option,
            "--format=csv,noheader,nounits"], text=True, timeout=6).strip()
    driver = query("--query-gpu=driver_version")
    require(tuple(map(int, driver.split("."))) >= (525, 60, 13), "driver too old for cu121")
    apps = [[v.strip() for v in line.split(",")] for line in
            query("--query-compute-apps=gpu_uuid,pid").splitlines()]
    require(apps == [[binding["uuid"], str(os.getpid())]], "unverifiable host PID or foreign process")
    report.update(driver=driver, nvml_pid=os.getpid())
    registry = plan.registry()
    plan.verify_registry(registry, plan.provider, PREFILL)
    streams = {name: torch.cuda.Stream(device=0) for name in ("writer", "query", "attention")}
    _live(binding)
    with torch.no_grad(), torch.cuda.stream(streams["writer"]), PagedKVRuntime(
            LAYERS, *GEOMETRY, page_count=2, page_size=PAGE, device="cuda:0",
            policy=KVPolicy(attention_backend=plan.provider, page_size=PAGE),
            provider_registry=registry, prefill_backend=PREFILL, allow_reference=False) as runtime:
        module, writer = _writer(runtime, folder)
        report["native"] = dict(writer=writer, layers=LAYERS, geometry=GEOMETRY,
            pool_bytes=runtime.store.nbytes, prefill_required_bytes=plan.execution.prefill_required_bytes,
            decode_required_bytes=plan.execution.decode_required_bytes, decode_reserved_bytes=WORKSPACE)
        _run_native(torch, runtime, binding, streams, report, folder)
        plan.verify_registry(registry, plan.provider, PREFILL)
        require(runtime.kv_kernel_backend._module(runtime.device) is module, "writer module changed")
        report["libraries"] = _libraries(module)
        _live(binding)
        from . import t07_device
        try:
            report["dense_probe"]=t07_device.run(torch,runtime.kv_kernel_backend,folder/"dense")
        except Exception as exc:
            report["failure_domain"]=("evidence" if isinstance(exc,t07_device.EvidenceFailure)
                                      else "operator_or_resource")
            raise
    _live(binding)
    require(verify_bound_device(binding, torch)["gpu_uuid"] == card["gpu_uuid"], "CUDA identity changed")
    final_free, final_total = torch.cuda.mem_get_info(0)
    require(final_total == total and final_free >= reserve, "device memory reserve lost")
    report["memory"] = dict(total_bytes=total, initial_free_bytes=free, final_free_bytes=final_free,
                            min_free_bytes=reserve, torch_peak_allocated=torch.cuda.max_memory_allocated(0),
                            torch_peak_reserved=torch.cuda.max_memory_reserved(0))


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args(argv)
    binding = active(os.environ)
    _admit(binding)
    folder = args.out
    folder.mkdir(mode=0o700, exist_ok=False)
    report = dict(schema="cascade.l40s.device.v1", qualification=False, started_ns=time.time_ns(),
                  pid=os.getpid(), **{k: binding[k] for k in
                      ("session_id", "uuid", "sm", "name", "mode", "policy_sha256")})
    try:
        _probe(binding, folder, report)
        _live(binding)
        data = json.dumps(dict(report, status="PASS", ended_ns=time.time_ns()), allow_nan=False, indent=2)
        tmp = folder / "result.partial"
        tmp.write_text(data + "\n", encoding="utf8")
        _live(binding)
        tmp.replace(folder / "result.json")
    except Exception as error:
        report.update(status="FAIL", error=type(error).__name__, message=str(error)[:2048],
                      ended_ns=time.time_ns())
        (folder / "failure.json").write_text(json.dumps(report, indent=2), encoding="utf8")
        raise


if __name__ == "__main__":
    main()
