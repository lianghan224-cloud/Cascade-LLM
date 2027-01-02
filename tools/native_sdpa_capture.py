"""Targeted Native SDPA comparisons. This does not issue a release grade."""
import argparse
from contextlib import nullcontext
import hashlib
import json
import os
import time
import uuid
from pathlib import Path
import shutil
import subprocess
import torch
from layer_streaming.entry_manifest import SDPA, load_manifest, serve_manifest
from layer_streaming.kv.cuda_writer import writer_identity
from tools.release_d2_evidence import validate_runs, check_ordinary_projection, demand
from tools.release_d2_routes import validate_sdpa_operands
from tools.native_d2_identity import validate_work, native_identity
from tools.release_d2_http import service_capture
from tools.qualify_generic_decode import observed_sources, ROOT


def digest(path):
    with path.open("rb") as f:
        h=hashlib.sha256()
        for block in iter(lambda:f.read(4<<20),b""):
            h.update(block)
        return h.hexdigest()


def collect(case_path, entry_path, dest, roles, *, single_greedy=None):
    from tools.practical_device import active, verify_driver
    binding=active(os.environ)
    diagnostic = single_greedy is None and "CASCADE_DIAGNOSTIC_EVIDENCE" in os.environ
    if diagnostic:
        from tools.practical_cuda_capture import CudaObservation, enabled
        demand(enabled() and isinstance(binding.get("diagnostic"), dict) and binding["diagnostic"],
               "missing practical device opt-in")
    demand(os.environ.get("CASCADE_GPU_AUTHORIZED") == "yes", "device authorization required")
    from tools.research_old_model_replay import research_hw
    from layer_streaming.attention_target import AttentionTarget
    from layer_streaming.model_config import load_local_model_config
    from layer_streaming.model_registry import resolve_model
    m=load_manifest(entry_path)
    demand(m.profile==SDPA,"explicit SDPA manifest required")
    from tools.t07_formal_capture import capture_selection
    if capture_selection(m.profile, dict(m.native), dict(m.limits)) is not None:
        demand(diagnostic, "formal execution requires device and projection evidence")
    demand(torch.cuda.device_count()==1, "one authorized device required")
    sm=dict(m.native)["sm"]
    card=research_hw(torch,AttentionTarget(sm))
    verify_driver(binding,card,sm,card["device_name"])
    demand(card["gpu_uuid"].lower()==os.environ["ALLOCATED_GPU_UUID"][4:].replace("-","").lower(),"UUID mismatch")
    case=json.loads(case_path.read_text())
    if single_greedy is not None:
        demand(callable(single_greedy) and list(roles)==["free-ordinary"] and len(case["requests"])==1,
               "isolated one-owner ordinary generation only")
    dest.mkdir()
    shutil.copyfile(entry_path,dest/"entry.json")
    shutil.copyfile(case_path,dest/"case.json")
    cfg=load_local_model_config(m.checkpoint)
    spec=resolve_model(cfg).adapter().declare_research_batch_model(cfg)
    storage="streamed" if spec.dense_numerics.stream_lm_head else "resident"
    source=subprocess.check_output(["git","rev-parse","HEAD","HEAD^{tree}"],text=True).splitlines()
    stamp = native_identity(sm)
    for item in ("layer_streaming/engine.py", "layer_streaming/backend_capability.py",
                 "layer_streaming/vocab.py", "layer_streaming/batch_generation.py",
                 "tools/native_sdpa_capture.py"):
        stamp["sources"][item] = digest(ROOT/item)
    report=dict(scope="DIAGNOSTIC_ONLY",card=card,commit_tree=source,source=stamp,
                session_id=binding["session_id"],policy_sha256=binding["policy_sha256"],
                run_id=uuid.uuid4().hex,pid=os.getpid(),started_ns=time.time_ns(),
                hidden_size=cfg.hidden_size,chunk_bytes=dict(m.limits)["vocab_chunk_mib"] * 1024**2,
                case_sha256=digest(case_path),entry_sha256=digest(entry_path),roles={},
                torch=str(torch.__version__),storage=storage,operator=SDPA)
    writer=writer_identity(sm)
    h = resolve_model(cfg).family.dense_math.heads(cfg)
    geometry = (h.query_heads, h.key_value_heads, h.head_dim)
    def save():
        (dest/"observed.json").write_text(json.dumps(report,indent=1))
    save()
    def serve(_,*,on_listening):
        return serve_manifest(m,on_listening=on_listening)
    identity=None
    captures={}
    for name in roles:
        role="serial" if name in ("serial","serial2") else name.split("-")[0]
        ordinary=name.endswith("-ordinary")
        print("begin",name,flush=True)
        collector = None
        if diagnostic:
            collector = CudaObservation(dest, name, card=card, run_id=report["run_id"],
                session_id=report["session_id"], case_sha256=report["case_sha256"],
                entry_sha256=report["entry_sha256"], layers=cfg.num_hidden_layers,
                geometry=geometry, hidden_size=cfg.hidden_size, vocab_size=cfg.vocab_size)
        with collector.journal.protect() if diagnostic else nullcontext():
            data=service_capture(serve,[],case,role,600,selected_only=ordinary,observe=single_greedy,
                                 diagnostic=collector)
            raw=dest/(name+".pt")
            if diagnostic:
                collector.seal(data)
            torch.save(data,raw)
        entry=data["entry_identity"]
        if identity is None:
            identity=entry
        demand(entry==identity and entry["profile"]==SDPA and entry["phase_providers"]==
               dict(prefill="gather_sdpa_prefill",decode=SDPA) and entry["writer"]==writer,
               "unexpected profile, phase or writer")
        physical = validate_sdpa_operands(data["calls"],data["events"],cfg.num_hidden_layers,geometry,
            attention_mode=dict(m.native).get("attention_mode","requestwise"),page_size=dict(m.limits)["page_size"])
        validate_work(data,cfg.num_hidden_layers,writer,cfg.vocab_size,storage,
                      hidden_size=report["hidden_size"],chunk_bytes=report["chunk_bytes"],
                      prompt_lengths={r["id"]:len(r["prompt_ids"]) for r in case["requests"]})
        if single_greedy is not None:
            run=validate_runs(case,data,role,practical=True,ordinary=True)
        elif ordinary:
            check_ordinary_projection(captures[role],data,practical=True,case=case,arm=role)
            run="ordinary owners validated"
        else:
            run=validate_runs(case,data,role,practical=True)
            if role in ("teacher","free") and role+"-ordinary" in roles:
                captures[role]=data
        report["roles"][name]=dict(digest=digest(raw),entry=entry,run=run,
                 physical=physical,events=len(data["events"]),end_pages=data["kv_allocated_at_end"])
        if diagnostic:
            row = report["roles"][name]
            row.update(collector.publish(row["digest"]))
        save()
        print("complete",name,flush=True)
    loaded = observed_sources()
    required = ("layer_streaming/engine.py","layer_streaming/llama31.py",
                "layer_streaming/mixed_vocab.py","layer_streaming/mixed_runtime.py",
                "layer_streaming/attention/paged/reference.py","layer_streaming/kv/cuda_writer.py",
                "tools/native_d2_identity.py","tools/release_d2_capture.py",
                "tools/d3_capture.py","tools/d3_operand_proof.py")
    if {"free","free-ordinary"}.intersection(roles):
        required += ("tools/replay_validation_service.py","layer_streaming/service.py","layer_streaming/chat.py")
    if diagnostic:
        required += ("tools/practical_kineto.py", "tools/practical_cuda_capture.py",
                     "tools/practical_device_evidence.py", "layer_streaming/diagnostic_taps.py")
    demand(all(loaded.get(k)==stamp["sources"][k] for k in required), "executor module identity")
    demand(all(digest(ROOT/k)==v for k,v in stamp["sources"].items()),"capture source drift")
    demand(active(os.environ) == binding, "capture authorization changed")
    report.update(runtime_sources=loaded,ended_ns=time.time_ns())
    save()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("case","entry","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--roles",nargs="+",choices=("teacher","teacher-ordinary","serial","serial2","free","free-ordinary"),
                   default=["teacher"])
    a=p.parse_args()
    demand(len(set(a.roles))==len(a.roles),"repeat role")
    collect(a.case,a.entry,a.out,a.roles)
