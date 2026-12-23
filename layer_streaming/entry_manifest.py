"""Explicit single-rank Dense executable manifests; CPU reference never substitutes for CUDA."""
import argparse
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

from .benchmarking import BenchmarkCheckpointIdentity, comparison_fingerprint, _stream_sha256
from .device_domains import device_decision
from .qualification import VerifiedCheckpointFrontend

CPU, NATIVE, SCHEMA = "cpu_dense_reference", "native_varlen_research", "cascade.entry.v1"
BASE = {"page_count":32,"page_size":16,"max_active":2,"max_batch_size":2,"max_queued":8,"prefill_chunk_tokens":16}
GPU = {"gpu_weight_budget_mib":3072,"pinned_budget_mib":512,"host_budget_mib":1048576,
       "safety_margin_mib":1024,"slots":2,"prefetch_depth":2,"vocab_chunk_mib":4}
def logical_weight_plan(decl):
    """Compare logical placement only; never use this to admit checkpoints.

    Per-role dtype/shape/slices, computed placements, offsets, aliases and units
    remain observable. File provenance and model labels belong to the separate
    content-bound identity. This does not assert model-logit equivalence.
    """
    result = {key: val for key, val in decl.items()
              if key not in ("model_id", "schema_version", "source_names", "source_policy")}
    result["geometry"] = {key: val for key, val in decl["geometry"].items()
                          if key not in ("model_id", "model_type")}
    return result

def _pairs(pairs):
    out={}
    for k,v in pairs:
        if k in out: raise ValueError("duplicate JSON key: "+k)
        out[k]=v
    return out
def _json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"),object_pairs_hook=_pairs)
def frontend(root):
    files={}
    for p in (*VerifiedCheckpointFrontend._token_paths(root),root/"generation_config.json"):
        if p.is_file():
            with p.open("rb") as f: files[str(p.relative_to(root))]=_stream_sha256(f)
    if not any(k in files for k in ("tokenizer.json","tokenizer.model","vocab.json")):
        raise ValueError("missing supported local tokenizer")
    return comparison_fingerprint(files)
def capture(path):
    root=Path(path).resolve(strict=True)
    w=BenchmarkCheckpointIdentity.capture(root); tok=frontend(root)
    return w,tok,comparison_fingerprint({"weights":w.weights_sha256,"config":w.model_config_sha256,"tokenizer":tok})
def checkpoint_digest(path):
    return capture(path)[2]

@dataclass(frozen=True)
class Manifest:
    checkpoint: Path
    profile: str
    limits: tuple
    native: tuple
    sha256: str
    tok: str
    weights: BenchmarkCheckpointIdentity
    _verify: object

    def verify(self):
        if not self._verify(self): raise ValueError('manifest fields changed after content-bound admission')
        self.weights.verify_unchanged()
        if frontend(self.checkpoint)!=self.tok: raise ValueError("tokenizer changed during setup")
    def identity(self,plan,scheduler,config):
        self.verify()
        from .model_registry import resolve_model
        spec=resolve_model(config); kv=scheduler.kv_runtime; decl=plan.as_dict()
        decl["geometry"]=dict(decl["geometry"]);decl["geometry"].pop("model_id",None)
        def typ(x):return type(x).__module__+"."+type(x).__qualname__
        d={"schema":SCHEMA,"profile":self.profile,"checkpoint_sha256":self.sha256,
           "weights_sha256":self.weights.weights_sha256,"model_config_sha256":self.weights.model_config_sha256,
           "tokenizer_sha256":self.tok,"model_type":spec.model_type,"adapter_origin":spec.origin,
           "executor":typ(scheduler.executor),"runtime":typ(scheduler.model_runtime),"device":str(kv.device),
           "weight_plan_sha256":comparison_fingerprint(decl),
           "logical_weight_layout_sha256":comparison_fingerprint(logical_weight_plan(decl)),"dtype":str(kv.dtype),
           "phase_providers":{"prefill":kv.dispatcher.prefill_provider_name,"decode":kv.dispatcher.provider_name},
           "kv":{"page_size":kv.page_size,"page_count":dict(self.limits)["page_count"]},
           "configured_limits":dict(self.limits),"effective_limits":{k:getattr(scheduler,k) for k in
           ("max_active","max_batch_size","max_queued","prefill_chunk_tokens","max_context_tokens","max_work_item_tokens","max_work_item_requests")},
           "native":dict(self.native),"production_admitted":False,"qualification":"cpu_reference_only" if self.profile==CPU else "research_not_gpu_qualified"}
        return {**d,"plan_sha256":comparison_fingerprint(d)}

def load_manifest(path):
    path=Path(path).resolve();d=_json(path)
    if type(d) is not dict or d.keys()-{"schema","checkpoint","checkpoint_sha256","profile","limits","native","intent"} or d.get("schema")!=SCHEMA:
        raise ValueError("unsupported execution manifest schema/fields")
    intent=d.get("intent","explicit_profile")
    if intent == "production":
        # There are no approved release profiles for this Dense entry. Do not
        # trust capability/status fields or a checkpoint-supplied proof.
        raise ValueError("no approved production execution identity; no fallback")
    if intent != "explicit_profile": raise ValueError("unknown manifest intent")
    profile=d.get("profile")
    if profile not in (CPU,NATIVE): raise ValueError("unsupported execution profile; no fallback")
    base=dict(BASE)
    if profile==NATIVE:base.update(GPU)
    opt=d.get("limits",{})
    if type(opt) is not dict or opt.keys()-base.keys():raise ValueError("unknown execution limits")
    limits={**base,**opt}
    if any(type(v) is not int or v<(0 if k=="prefetch_depth" else 1) for k,v in limits.items()):
        raise ValueError("invalid integer execution limit")
    if limits["max_batch_size"]>limits["max_active"]:raise ValueError("batch exceeds active limit")
    native=d.get("native",{})
    if not isinstance(native,dict) or (profile==CPU and native):raise ValueError("unexpected native target")
    if profile==NATIVE:
        req={"sm","max_context","workspace_mib"}
        if not req<=native.keys()<=req|{"prefill_batch_tokens"}:
            raise ValueError("unknown native target or bounds")
        decision=device_decision(native["sm"], "dense_research")
        if not decision.allowed: raise ValueError("unknown native target or bounds: "+decision.reason)
        if any(type(v) is not int or v<1 for k,v in native.items() if k!="sm"):raise ValueError("invalid Native budget")
    if not isinstance(d.get("checkpoint"),str) or not d["checkpoint"].strip():raise ValueError("missing checkpoint path")
    if not isinstance(d.get("checkpoint_sha256"),str) or not re.fullmatch("[a-f0-9]{64}",d["checkpoint_sha256"]):
        raise ValueError("missing checkpoint_sha256; run python -m layer_streaming.entry_manifest digest PATH")
    root=(path.parent/d["checkpoint"]).resolve(strict=True);w,tok,sha=capture(root)
    if sha!=d["checkpoint_sha256"]:raise ValueError("checkpoint content identity mismatch")
    frozen=(root,profile,tuple(sorted(limits.items())),tuple(sorted(native.items())),sha,tok)
    def verify(x):
        return x.weights is w and (x.checkpoint,x.profile,x.limits,x.native,x.sha256,x.tok)==frozen
    return Manifest(*frozen,w,verify)

def serve_manifest(manifest,*,on_ready=None,host="127.0.0.1",port=0,on_listening=None):
    if type(manifest) is not Manifest or (on_ready and on_listening):raise ValueError("loaded manifest and one callback required")
    if host!="127.0.0.1":raise ValueError("manifest permits loopback only")
    manifest.verify()
    args=["--checkpoint",str(manifest.checkpoint),"--host",host,"--port",str(port),"--top-k","1"]
    for k,v in manifest.limits:args.extend(("--"+k.replace("_","-"),str(v)))
    kw=dict(_manifest=manifest,_on_ready=on_ready,on_listening=on_listening)
    if manifest.profile==CPU:
        from tools.serve_gloo_pp_cpu import main
        return main([*args,"--mode","single","--device","cpu"],**kw)
    if manifest.profile!=NATIVE:raise ValueError("unsupported manifest profile")
    from tools.serve_native_varlen_research import main
    n=dict(manifest.native)
    args0=["--research-sm",n["sm"],"--research-max-context",str(n["max_context"]),
           "--research-max-requests",str(dict(manifest.limits)["max_batch_size"]),"--research-workspace-mib",str(n["workspace_mib"])]
    if "prefill_batch_tokens" in n:args0.extend(("--research-prefill-batch-tokens",str(n["prefill_batch_tokens"])))
    return main([*args0,"--",*args],**kw)

def observation(svc):
    with svc.lock:
        kv=svc.scheduler.kv_runtime.profile_stats()
        return {"actual_attention":kv["actual_attention_execution_summary"],"dispatch":kv["provider_routing_summary"],
                "peak_batch_width":svc.peak_batch_width,"peak_emitted_rows":svc.peak_emitted_rows,
                "peak_batch_width_semantics":"legacy alias: scheduler-result mapping size, including non-emitting rows",
                "physical_attention_width":None,"physical_width_source":"see per-operator completed evidence; not inferred from emitted rows",
                "ready":svc.is_ready()}
def execute_requests(svc,identity,bodies):
    if not isinstance(bodies,list) or not bodies:raise ValueError("expected nonempty JSON request list")
    if len(bodies)>svc.scheduler.max_queued:raise ValueError("workload exceeds queue budget")
    rids=[];start=perf_counter()
    try:
        for body in bodies:rids.append(svc.submit_body(body,perf_counter(),_timing_scope='in_process_to_service_queue').request_id)
        with ThreadPoolExecutor(max_workers=len(rids)) as pool:
            results=list(pool.map(svc.collect,rids))
        elapsed=perf_counter()-start
    finally:
        for rid in rids:svc.release_stream(rid)
    return {"schema":"cascade.entry.result.v1","identity":identity,"results":results,"observation":observation(svc),
            "wall_seconds":elapsed,"scope":"one submitted workload; not a stable performance estimate"}

def parse_manifest_command(command, argv):
    """Parse the exact execution command before any checkpoint or device work."""
    p=argparse.ArgumentParser(prog="cascade "+command,allow_abbrev=False)
    p.add_argument("--execution-manifest",required=True)
    if command=="serve":p.add_argument("--port",type=int,default=8000)
    else:
        p.add_argument("--requests",required=True)
        p.add_argument("--output",type=Path,required=True)
    args=p.parse_args(argv)
    if command == "serve" and not 0 <= args.port <= 65535:
        p.error("port must be in [0, 65535]")
    return args


def command_main(command,argv):
    a=parse_manifest_command(command,argv)
    try:
        m=load_manifest(a.execution_manifest)
        if command=="serve":return serve_manifest(m,port=a.port) or 0
        bodies=_json(a.requests)
        res=serve_manifest(m,on_ready=lambda svc,i:execute_requests(svc,i,bodies))
        a.output.write_text(json.dumps(res,indent=2)+"\n",encoding="utf-8")
    except (ValueError,TypeError,RuntimeError,OSError) as err:
        from .entry_errors import rejection
        print(json.dumps({"error":str(err),"code":rejection(err)}),file=sys.stderr);return 2
    return 0
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("command",choices=["digest"]);p.add_argument("checkpoint")
    print(checkpoint_digest(p.parse_args().checkpoint))
