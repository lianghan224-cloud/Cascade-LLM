"""Container-only, source-gated Qwen3-8B short Native plan/demo."""
from contextlib import redirect_stdout
import ctypes
import hashlib
from http.client import HTTPConnection
from io import StringIO
import json
import os
from pathlib import Path
import re
import resource
import stat
import subprocess
import sys
from threading import Thread
from time import monotonic
import uuid

ROOT = Path("/checkpoint")
MIB = 1 << 20
GIB = 1 << 30
DECODE = "native_flash_sdpa_decode_b4_short"
PREFILL = "gather_sdpa_prefill"
# Use exactly the service's real checkpoint path and published short profile.
ARGS = ["--checkpoint", str(ROOT), "--device", "cuda", "--mode", "single", "--port", "0",
        "--native-phased-decode", DECODE, "--kv-prefill-backend", PREFILL,
        "--max-active", "4", "--max-batch-size", "4", "--prefill-chunk-tokens", "64",
        "--page-count", "16", "--max-queued", "1"]
CONFIG = dict(model_type="qwen3", hidden_size=4096, intermediate_size=12288,
              num_hidden_layers=36, num_attention_heads=32, num_key_value_heads=8,
              head_dim=128, vocab_size=151936, tie_word_embeddings=False)
REQUIRED = {"config.json", "tokenizer.json", "tokenizer_config.json"}
OPTIONAL = {"generation_config.json", "special_tokens_map.json", "added_tokens.json",
            "vocab.json", "merges.txt", "chat_template.jinja"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_json(path, limit=16 * MIB):
    require(path.stat().st_size <= limit, f"Metadata is too large: {path.name}")
    def unique(pairs):
        out = {}
        for key, value in pairs:
            require(key not in out, f"Duplicate {key!r} in {path.name}")
            out[key] = value
        return out
    obj = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique)
    require(isinstance(obj, dict), f"Expected a JSON object in {path.name}")
    return obj


def mount_check():
    matches = [line.split() for line in Path("/proc/self/mountinfo").read_text().splitlines()
               if line.split()[4] == str(ROOT) or line.split()[4].startswith(f"{ROOT}/")]
    require(len(matches) == 1 and matches[0][4] == str(ROOT) and "ro" in matches[0][5].split(","),
            "Model must be an independent read-only /checkpoint bind with no nested mounts.")


def file_identity(path):
    info = path.lstat()
    require(stat.S_ISREG(info.st_mode), f"Use a readable regular file (no symlinks): {path.name}")
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def checkpoint_files(root):
    files = {p.name: p for p in root.iterdir()}
    # No hidden executable/tokenizer redirect or alternate weight sources.
    for name, path in files.items():
        require(not path.is_symlink(), f"Use a flattened self-contained checkpoint, not symlink {name}.")
    needed = set(REQUIRED)
    for name in needed:
        file_identity(root / name)
    cfg = read_json(root / "config.json")
    require(all(type(cfg.get(k)) is type(v) and cfg[k] == v for k, v in CONFIG.items()) and
            cfg.get("dtype", cfg.get("torch_dtype")) == "bfloat16" and
            cfg.get("torch_dtype", "bfloat16") == "bfloat16" and
            not cfg.get("quantization_config") and not cfg.get("auto_map"),
            "Only untied Qwen3-8B BF16 (36 layers, 32/8 heads, head_dim 128) is admitted.")
    tokenizer_cfg = read_json(root / "tokenizer_config.json")
    require(not tokenizer_cfg.get("auto_map") and
            tokenizer_cfg.get("tokenizer_class") in {"Qwen2Tokenizer", "Qwen2TokenizerFast"},
            "Supply the local Qwen tokenizer configuration without remote code.")
    index_name = "model.safetensors.index.json"
    if index_name in files:
        file_identity(root / index_name)
        index = read_json(root / index_name)
        mapping = index.get("weight_map")
        require(isinstance(mapping, dict) and mapping and len(mapping) < 10000 and all(
            isinstance(v, str) and re.fullmatch(r"model-[0-9]{5}-of-[0-9]{5}\.safetensors", v)
            for v in mapping.values()),
            "Invalid Qwen safetensors index: every shard must be a canonical filename in /checkpoint.")
        needed.update(mapping.values())
        needed.add(index_name)
    else:
        needed.add("model.safetensors")
    actual = {n for n in files if n.endswith(".safetensors")}
    require(actual <= needed and not any(n.endswith((".bin", ".pt", ".pth", ".gguf", ".py", ".model"))
            or (n.endswith(".index.json") and n != index_name) or n in {"tokenizer", "chat_templates"}
            for n in files), "Unexpected alternate weight, tokenizer or code path.")
    if index_name in files:
        shards = set(mapping.values())
        require(shards == {f"model-{i:05d}-of-{len(shards):05d}.safetensors"
                           for i in range(1, len(shards)+1)}, "Incomplete or inconsistent shard numbering.")
    require(not any(tokenizer_cfg.get(k) is not None for k in ("tokenizer_file", "fast_tokenizer_files",
            "vocab_file", "merges_file", "tokenizer_object", "added_tokens_file")),
            "Tokenizer file redirects are unsupported.")
    needed.update(OPTIONAL.intersection(files))
    return {name: file_identity(root / name) for name in sorted(needed)}


def fingerprint(root, ids):
    return _digest_files(root, ids)


def _digest_files(root, ids):
    records = {}
    for name, before in ids.items():
        path = root / name
        digest = hashlib.sha256()
        with path.open("rb") as file:
            for block in iter(lambda: file.read(8 * MIB), b""):
                digest.update(block)
        require(file_identity(path) == before, f"Checkpoint changed during hashing: {name}")
        records[name] = digest.hexdigest()
    serial = "".join(f"{digest}  {name}\n" for name, digest in records.items()).encode("ascii")
    return hashlib.sha256(serial).hexdigest(), records


def service_plan(main):
    captured = StringIO()
    try:
        with redirect_stdout(captured):
            main(ARGS + ["--plan-only"])
    except SystemExit as exc:
        raise ValueError("Product plan rejected the model, tokenizer or budget.") from exc
    plan = json.loads(captured.getvalue())
    phase = plan.get("native_phased_decode", {})
    require(phase.get("decode") == DECODE and phase.get("prefill") == PREFILL and
            phase.get("model_type") == "qwen3" and phase.get("fallback") is False and
            phase.get("decode_slots") == 4 and plan.get("checkpoint") == str(ROOT),
            "The resolved plan does not match the explicit Qwen Native short route.")
    require(phase["decode_widths"] == [1, 2, 4] and plan.get("mode") == "single"
            and plan.get("device") == "cuda" and len(plan["ranks"]) == 1,
            "Unexpected service topology.")
    budget = plan["ranks"][0]["streaming_budget"]
    require(all(type(budget.get(k)) is int and budget[k] > 0 for k in
                ("host_total_bytes", "gpu_total_bytes", "host_pinned_bytes")), "Missing streaming budget.")
    return plan


def effective_host_available():
    mem = next(int(line.split()[1]) * 1024 for line in Path("/proc/meminfo").read_text().splitlines()
               if line.startswith("MemAvailable:"))
    base = Path("/sys/fs/cgroup")
    memberships = dict((controllers, name) for _, controllers, name in
                       (line.split(":", 2) for line in Path("/proc/self/cgroup").read_text().splitlines()))
    if "" in memberships and (base / "cgroup.controllers").exists():
        member = memberships[""]
        maximum, usage = "memory.max", "memory.current"
    else:
        matches = [name for controllers, name in memberships.items() if "memory" in controllers.split(",")]
        require(len(matches) == 1, "Cannot determine cgroup memory limits; use a Docker host with memory control enabled.")
        member = matches[0]
        base = base / "memory"
        maximum, usage = "memory.limit_in_bytes", "memory.usage_in_bytes"
    require(member.startswith("/") and ".." not in Path(member).parts,
            "Cannot resolve the container cgroup memory accounting path.")
    path = base / member.lstrip("/")
    require((path / maximum).is_file(), "Cannot read this container's cgroup memory limit.")
    while True:
        if (path / maximum).is_file():
            limit = (path / maximum).read_text().strip()
            used = int((path / usage).read_text())
            if limit != "max":
                mem = min(mem, max(0, int(limit) - used))
        if path == base:
            return mem
        path = path.parent


def gpu_preflight(budget):
    expected = os.environ.get("AUTHORIZED_GPU_UUID", "")
    require(re.fullmatch(r"GPU-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}", expected)
            and os.environ.get("CUDA_VISIBLE_DEVICES") == "0" and
            os.environ.get("NVIDIA_VISIBLE_DEVICES") == expected,
            "Use the host demo launcher with one explicit full GPU UUID.")
    available = effective_host_available()
    required = max(20 * GIB, budget["host_total_bytes"] + GIB)
    require(available >= required, f"Effective host/cgroup RAM is {available} B; free at least {required} B or raise the limit.")
    memlock = resource.getrlimit(resource.RLIMIT_MEMLOCK)[0]
    require(memlock == resource.RLIM_INFINITY or memlock >= budget["host_pinned_bytes"],
            "Increase the container soft memlock limit for pinned staging.")
    def smi(query):
        return subprocess.check_output(["nvidia-smi", "-i", expected, query,
                                        "--format=csv,noheader,nounits"], text=True, timeout=15).strip()
    inventory = smi("--query-gpu=uuid,name,memory.free,driver_version").split(",")
    require(len(inventory) == 4, "Selected GPU inventory is missing or ambiguous; check the NVIDIA Container Toolkit.")
    target, name, free_mib, driver = (v.strip() for v in inventory)
    require(target == expected and name == "NVIDIA GeForce RTX 3090",
            "Quick demo is currently scoped to one physical NVIDIA GeForce RTX 3090.")
    require(int(free_mib) * MIB >= max(8 * GIB, budget["gpu_total_bytes"]),
            "Selected card has insufficient free VRAM; wait for its owner to release it.")
    require(not smi("--query-compute-apps=pid"), "Selected GPU is busy; no processes were stopped.")
    import torch
    from layer_streaming.attention.paged.native_flash_sdpa import native_flash_op
    from layer_streaming.attention.paged.native_varlen_abi import native_varlen_flash_op
    require(torch.__version__ == "2.4.1+cu121" and torch.version.cuda == "12.1",
            "This demo requires the pinned PyTorch 2.4.1+cu121 CUDA runtime.")
    require(torch.cuda.device_count() == 1 and torch.cuda.memory.get_allocator_backend() == "native",
            "Expected exactly one CUDA device and the native CUDA allocator.")
    torch.cuda.init()
    cuda = ctypes.CDLL("libcuda.so.1")
    device = ctypes.c_int()
    require(cuda.cuDeviceGet(ctypes.byref(device), 0) == 0, "CUDA logical device 0 is not accessible.")
    raw = (ctypes.c_ubyte * 16)()
    getter = getattr(cuda, "cuDeviceGetUuid_v2", None) or cuda.cuDeviceGetUuid
    getter.argtypes = [ctypes.c_void_p, ctypes.c_int]
    require(getter(raw, device) == 0 and "GPU-" + str(uuid.UUID(bytes=bytes(raw))) == expected,
            "CUDA logical 0 does not match the requested physical GPU.")
    require(torch.cuda.get_device_capability(0) == (8, 6) and torch.cuda.is_bf16_supported()
            and torch.cuda.current_stream(0) == torch.cuda.default_stream(0)
            and not torch.cuda.is_current_stream_capturing(), "Expected SM86 BF16 with default stream and no capture.")
    free, total = torch.cuda.mem_get_info(0)
    require(free >= max(8 * GIB, budget["gpu_total_bytes"]), "CUDA free VRAM is now below the required budget.")
    native_flash_op()
    native_varlen_flash_op()
    return dict(uuid=expected, name=name, driver=driver, cuda="12.1", torch=torch.__version__,
                gpu_free_bytes=free, gpu_total_bytes=total, host_available_bytes=available,
                memlock_soft_bytes=memlock if memlock != resource.RLIM_INFINITY else "unlimited")


def observed_routes(manager):
    routing = manager.dispatcher.routing_summary()
    expected = {("full_prefill", PREFILL, "configured_prefill"),
                ("decode", DECODE, "native_decode")}
    decisions = routing["decisions"]
    require(routing["schema_version"] == 2 and len(decisions) == len(expected) and
            {(d["workload"], d["attention_backend"], d["selection_mode"]) for d in decisions} == expected and
            all(d["is_reference"] is False and d["fallback_reason"] is None and
                d["requested"] == DECODE and d["selected"] == d["attention_backend"] and
                type(d["count"]) is int and d["count"] > 0 for d in decisions) and
            routing["fallback_calls"] == routing["reference_fallback_calls"] == 0 and
            routing["configured_prefill_calls"] == sum(d["count"] for d in decisions
                                                       if d["workload"] == "full_prefill") and
            routing["total_calls"] == sum(d["count"] for d in decisions),
            f"Unexpected observed provider selection: {routing}")
    return decisions


def unique_object(pairs):
    require(len(dict(pairs)) == len(pairs), "Duplicate SSE field.")
    return dict(pairs)


def generate(port):
    start = monotonic()
    http = HTTPConnection("127.0.0.1", port, timeout=120)
    body = {"request_id": 1, "prompt": "The capital of France is",
            "sampling": {"top_k": 1, "max_new_tokens": 8}}
    try:
        http.request("POST", "/v1/generate", json.dumps(body), {"Content-Type": "application/json"})
        reply = http.getresponse()
        if reply.status != 200:
            raise RuntimeError(f"Generate HTTP {reply.status}: {reply.read(4096)!r}")
        require(reply.getheader("Content-Type", "").partition(";")[0].strip().lower() == "text/event-stream", "Model did not return SSE.")
        event, data, terminal = None, None, None
        text, ids, ttft = "", [], None
        while line := reply.readline(16385):
            require(terminal is None, "Trailing SSE after terminal event.")
            require(len(line) <= 16384 and monotonic() - start <= 120,
                    "SSE response exceeded the demo line/time bound.")
            if line.startswith(b"event: "):
                require(event is None and data is None, "Duplicate SSE event.")
                event = line[7:].strip().decode("ascii")
                require(event in ("token", "done", "error"), "Unexpected SSE event.")
            elif line.startswith(b"data: "):
                require(event and data is None, "Unframed or duplicate SSE data.")
                data = json.loads(line[6:], object_pairs_hook=unique_object)
                require(isinstance(data, dict), "Invalid SSE payload.")
            elif line in (b"\n", b"\r\n"):
                require(event and data is not None, "Incomplete SSE frame.")
                if event == "error":
                    raise RuntimeError(f"Model generation failed: {data}")
                if event == "token":
                    require(type(data.get("request_id")) is int and data["request_id"] == 1 and
                            type(data.get("token_id")) is int and 0 <= data["token_id"] < CONFIG["vocab_size"]
                            and isinstance(data.get("text"), str) and len(ids) < body["sampling"]["max_new_tokens"],
                            "Unexpected token receipt.")
                    ids.append(data["token_id"])
                    text = data.get("text", "")
                    if ttft is None:
                        ttft = monotonic() - start
                if event == "done":
                    terminal = data
                event, data = None, None
            else:
                raise ValueError("Unexpected SSE line.")
        require(monotonic() - start <= 120 and event is None and data is None, "Incomplete SSE or deadline.")
        require(terminal and terminal.get("status") == "finished" and
                type(terminal.get("output_tokens")) is int and terminal["output_tokens"] == len(ids) and len(ids) >= 2 and
                type(terminal.get("request_id", 1)) is int and terminal.get("request_id", 1) == 1 and
                (terminal.get("finish_reason") == "eos" or (terminal.get("finish_reason") == "length"
                 and len(ids) == body["sampling"]["max_new_tokens"])) and
                isinstance(text, str) and text.strip(),
                "Demo needs non-empty model output and at least two tokens (Prefill + Decode), with a complete SSE finish.")
        return dict(text=text, token_ids=ids, ttft_seconds=ttft, finish_reason=terminal["finish_reason"])
    finally:
        http.close()


def run(action):
    require(action in {"quick-plan", "quick-demo"}, "Invalid quick entrypoint.")
    mount_check()
    ids = checkpoint_files(ROOT)
    from tools.serve_gloo_pp_cpu import main
    plan = service_plan(main)
    require(checkpoint_files(ROOT) == ids, "Checkpoint changed during planning.")
    # Bind local tokenizer/config bytes separately. Planning never hashes the sparse tensor payload.
    metadata, _ = _digest_files(ROOT, {k: v for k, v in ids.items() if not k.endswith(".safetensors")})
    if action == "quick-plan":
        print(json.dumps({**plan, "status": "PLAN_ONLY_OK", "cuda": "NOT_RUN",
                          "model_inference": "NOT_RUN", "metadata_sha256": metadata, "checkpoint_provenance": "UNVERIFIED"}, indent=2))
        return
    digest, shards = fingerprint(ROOT, ids)
    want = os.environ.get("CASCADE_QUICK_CHECKPOINT_SHA256")
    require(not want or want == digest, "Checkpoint digest differs from the explicitly supplied trusted digest.")
    print(json.dumps(dict(event="checkpoint_fingerprint", checkpoint=str(ROOT), sha256=digest,
                          files=shards, status="MATCHES_SUPPLIED_DIGEST" if want else "LOCAL_DIGEST_UNVERIFIED_PROVENANCE")),
          flush=True)
    require(checkpoint_files(ROOT) == ids, "Changed checkpoint after hashing.")
    hardware = gpu_preflight(plan["ranks"][0]["streaming_budget"])
    print(json.dumps(dict(event="gpu_preflight", **hardware)), flush=True)
    require(checkpoint_files(ROOT) == ids, "Checkpoint changed before calling the real loader.")
    result = {}
    service_ref = None

    class DemoFinished(Exception):
        pass

    def on_listening(server, service):
        nonlocal service_ref
        require(server.server_address[0] == "127.0.0.1", "Unexpected bind address.")
        server_thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        server_thread.start()
        try:
            result.update(generate(server.server_port))
        finally:
            server.shutdown()
            server_thread.join(timeout=5)
        require(not server_thread.is_alive(), "Loopback server failed to stop.")
        result["observed_attention_routes"] = observed_routes(service.scheduler.kv_runtime)
        service_ref = service
        raise DemoFinished()  # unwind the real service's normal cleanup blocks

    try:
        with redirect_stdout(sys.stderr):
            main(ARGS, on_listening=on_listening)
    except DemoFinished:
        pass
    require(result and service_ref is not None and not service_ref.cleanup_errors and service_ref.peak_batch_width == 1,
            "No completed demonstration, unexpected width, or service cleanup errors.")
    manager = service_ref.scheduler.kv_runtime
    require(manager.page_pool.allocated_pages == 0, "Unexpected outstanding KV pages after cleanup.")
    require(checkpoint_files(ROOT) == ids, "Checkpoint changed while serving.")
    print(json.dumps(dict(status="QUICK_DEMO_OK", **result, configured_decode=DECODE,
                          configured_prefill=PREFILL, observed_scheduler_emission_width=1,
                          b4="NOT_RUN", numerics="NOT_RUN", host_sse="NOT_RUN",
                          checkpoint_sha256=digest, gpu_uuid=hardware["uuid"])), flush=True)


if __name__ == "__main__":
    try:
        require(len(sys.argv) == 2, "No overrides of the frozen quick demo/plan are supported.")
        run(sys.argv[1])
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError, KeyError, TypeError) as error:
        sys.exit(f"Quick runtime failed: {error}")
