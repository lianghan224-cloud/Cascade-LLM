"""Local checkpoint metadata identity; an index digest is NOT a weight-content digest."""
import hashlib
import json
from pathlib import Path


def sha256(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda:f.read(1<<20),b""):h.update(chunk)
    return h.hexdigest()


def checkpoint_identity(checkpoint):
    p=Path(checkpoint)
    config=p/"config.json";index=p/"model.safetensors.index.json";fixture=p/"fixture_identity.json"
    identity={"config.json":sha256(config)}
    if index.is_file():
        identity[index.name]=sha256(index)
    if fixture.is_file():
        info=json.loads(fixture.read_text())
        if (info.get("config_sha256")!=identity["config.json"] or
                sha256(p/"model.safetensors")!=info.get("weights_sha256")):
            raise ValueError("fixture payload/config differs from its recorded identity")
        identity[fixture.name]=sha256(fixture)
    if len(identity)==1:
        identity["model.safetensors"]=sha256(p/"model.safetensors")
    registration=(p/".download/COMPLETE",p/".download/modelscope.json")
    if any(path.exists() for path in registration):
        if not all(path.is_file() for path in registration):raise ValueError("incomplete checkpoint receipt")
        identity.update({str(path.relative_to(p)):sha256(path) for path in registration})
    return identity

def source_fingerprint(root, paths):
    """Hash named on-disk source modules, never a mutable branch label."""
    root = Path(root)
    parts = {name: sha256(root / name) for name in sorted(set(paths))}
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()


def qwen4_source_fingerprint(runner):
    if runner not in ("tools/qwen4_streaming_research.py","tools/replay_qwen4_stream_cpu.py"):
        raise ValueError("unknown source runner")

    root = Path(__file__).resolve().parents[1]
    files = [runner, "tools/qwen4_artifact_identity.py",
             "layer_streaming/qwen4_streaming.py", "layer_streaming/qwen4_transfer.py",
             "layer_streaming/qwen4_transfer_ledger.py", "layer_streaming/qwen4_dispatch.py",
             "layer_streaming/qwen4_text_weights.py", "layer_streaming/qwen4_text_cpu.py",
             "layer_streaming/qwen4_paged_state.py", "layer_streaming/state_resources.py",
             "layer_streaming/qwen4_streaming_binding.py", "layer_streaming/entry_binding.py", "layer_streaming/backend_plan.py",
             "layer_streaming/batch_scheduler.py", "layer_streaming/chat.py",
             "layer_streaming/batch_schedule.py", "layer_streaming/batch_generation.py",
             "layer_streaming/model_registry.py"]
    return source_fingerprint(root, files)


def qwen4_run_provenance(torch, mode, device, binding, prefill, decode, runner):
    return {"schema": 1, "producer": "cascade.qwen4", "mode": mode, "device": str(device),
            "torch": str(torch.__version__), "cuda_build": torch.version.cuda,
            "binding": binding, "prefill_route": prefill, "decode_route": decode,
            "source_sha256": qwen4_source_fingerprint(runner), "runner": runner}


def validate_pair(ref, got, *, expect_device=None, source_sha256=None):
    import re
    rp = ref.get("provenance", {})
    gp = got.get("provenance", {})
    if (rp.get("oracle") != "HF eager CPU" or rp.get("dtype") != "bfloat16"
            or rp.get("transformers") != "5.27.0" or rp.get("torch") != "2.8.0+cpu"):
        raise ValueError("unrecognized independent reference provenance")
    if (gp.get("schema") != 1 or gp.get("producer") != "cascade.qwen4"
            or not re.fullmatch(r"[0-9a-f]{64}", str(gp.get("source_sha256", "")))
            or (source_sha256 is not None and gp["source_sha256"] != source_sha256)
            or not isinstance(gp.get("torch"), str) or not gp["torch"]):
        raise ValueError("missing or mismatched Cascade source/runtime provenance")
    if gp.get("runner")=="tools/qwen4_streaming_research.py":
        actual=got.get("sampling")
        if actual not in ("teacher_forced_direct_same_binding","greedy_scheduler_B1"):
            raise ValueError("missing or invalid scheduler sampling provenance")
        if actual=="teacher_forced_direct_same_binding" and got.get("generated_ids")!=[]:
            raise ValueError("teacher-forced witness declares generated tokens")
    if gp.get("runner")=="tools/replay_qwen4_stream_cpu.py" and (
            got.get("sampling")!="teacher_forced_direct_cpu_replay" or got.get("generated_ids")!=[]):
        raise ValueError("direct streaming replay cannot generate scheduler evidence")
    device = gp.get("device")
    if expect_device is not None and device != expect_device:
        raise ValueError("artifact device differs from requested evidence class")
    route = "qwen4_hybrid_qsa_paged"
    if gp.get("prefill_route") != route or gp.get("decode_route") != route:
        raise ValueError("unexpected Qwen4 routes")
    if not ((device == "sim" and gp.get("mode") == "cpu_simulation"
             and ((gp.get("binding") == "qwen4_sim_private_b1" and gp.get("runner") == "tools/qwen4_streaming_research.py")
                  or (gp.get("binding") == "direct_cpu_replay" and gp.get("runner") == "tools/replay_qwen4_stream_cpu.py")))
            or (isinstance(device, str) and re.fullmatch(r"cuda:[0-9]+", device)
                and gp.get("mode") == "cuda_research" and gp.get("binding") == "qwen4_cuda_private_b1"
                and gp.get("runner") == "tools/qwen4_streaming_research.py"
                and gp["torch"].split("+")[0] == "2.8.0" and gp.get("cuda_build") == "12.6")):
        raise ValueError("inconsistent execution mode, device, binding or runtime")
