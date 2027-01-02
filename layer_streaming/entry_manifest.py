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

SDPA = "native_practical_sdpa"
CPU, NATIVE, SCHEMA = "cpu_dense_reference", "native_varlen_research", "cascade.entry.v1"
BASE = {"page_count":32,"page_size":16,"max_active":2,"max_batch_size":2,"max_queued":8,"prefill_chunk_tokens":16}
GPU = {"gpu_weight_budget_mib":3072,"pinned_budget_mib":512,"host_budget_mib":1048576,
       "safety_margin_mib":1024,"slots":2,"prefetch_depth":2,"vocab_chunk_mib":4}

CPU_CAP_ENV = "CASCADE_CPU_REFERENCE_RESIDENT_MIB"
CPU_FIXTURE_MIB = 128


def cpu_resident_limit():
    """A local operator may reserve more host memory for an explicit CPU reference."""
    import os
    raw = os.environ.get(CPU_CAP_ENV, str(CPU_FIXTURE_MIB))
    if not re.fullmatch(r"[1-9][0-9]*", raw):
        raise ValueError(f"{CPU_CAP_ENV} requires a positive integer in MiB")
    return int(raw)


def check_cpu_capacity(weight_bytes, kv_bytes, limit_mib=CPU_FIXTURE_MIB):
    """Budget resident payload only. Larger loads also need room to map and copy weights."""
    if any(type(x) is not int or x <= 0 for x in (weight_bytes, kv_bytes, limit_mib)):
        raise ValueError("invalid CPU reference capacity")
    resident = weight_bytes + kv_bytes
    if resident > limit_mib * 1024**2:
        raise ValueError(f"CPU service weight and KV capacity exceeds {limit_mib} MiB per rank")
    if resident > CPU_FIXTURE_MIB * 1024**2:
        from .memory import linux_host_headroom
        available, group = linux_host_headroom()
        # Leave a second resident payload for file-backed loading and temporary storage.
        if min(available, group if group is not None else available) < 2 * resident:
            raise ValueError("insufficient host or cgroup headroom for CPU reference")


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
    cpu_attention: str | None = None
    cpu_resident_mib: int | None = None

    def verify(self):
        if self.profile == CPU and self.cpu_resident_mib != cpu_resident_limit():
            raise ValueError("CPU reference allowance changed after admission")
        if not self._verify(self): raise ValueError('manifest fields changed after content-bound admission')
        self.weights.verify_unchanged()
        if frontend(self.checkpoint)!=self.tok: raise ValueError("tokenizer changed during setup")
    def native_json(self):
        result=dict(self.native)
        if "fusions" in result:
            result["fusions"]=list(result["fusions"])
        return result
    def identity(self,plan,scheduler,config):
        self.verify()
        from .model_registry import resolve_model
        spec=resolve_model(config); kv=scheduler.kv_runtime; decl=plan.as_dict()
        if self.profile == CPU and (kv.dispatcher.provider_name != self.cpu_attention
                                    or kv.dispatcher.prefill_provider_name != self.cpu_attention):
            raise ValueError("CPU attention reference differs from requested manifest")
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
           "native":self.native_json(),"production_admitted":False,"qualification":"cpu_reference_only" if self.profile==CPU else "research_not_gpu_qualified"}
        if self.profile == CPU:
            d["cpu_resident_mib"] = self.cpu_resident_mib
        if self.profile in (NATIVE, SDPA):
            from .kv.cuda_writer import writer_identity
            plan = kv.attention_backend.plan
            plan.verify_registry(kv.dispatcher.registry, kv.dispatcher.provider_name,
                                 kv.dispatcher.prefill_provider_name)
            if getattr(plan,"attention_mode","requestwise") != d["native"].get("attention_mode","requestwise"):
                raise ValueError("Native Attention mode differs from admitted manifest")
            d["writer"] = writer_identity(plan.target.sm)
            if self.profile == SDPA:
                d["text_input"] = text_policy()
                if "dense_compute_mode" in d["native"]:
                    from tools.t07_selection import runtime_selection
                    from .dense_fusion import selected
                    mode,_,names,depth=runtime_selection(self.profile,self.native,self.limits)
                    executor=scheduler.executor
                    actual=executor.dense_compute_mode or ("requestwise" if executor.requestwise_linear else None)
                    if (mode!=actual or selected()!=names or scheduler.precision_policy is None
                            or depth!=scheduler.model_runtime.prefetch_depth):
                        raise ValueError("executed Dense mode differs from manifest")
        return {**d,"plan_sha256":comparison_fingerprint(d)}

def load_manifest(path):
    path=Path(path).resolve();d=_json(path)
    if type(d) is not dict or d.keys()-{"schema","checkpoint","checkpoint_sha256","profile","limits","native","intent","cpu_attention"} or d.get("schema")!=SCHEMA:
        raise ValueError("unsupported execution manifest schema/fields")
    intent=d.get("intent","explicit_profile")
    if intent == "production":
        # There are no approved release profiles for this Dense entry. Do not
        # trust capability/status fields or a checkpoint-supplied proof.
        raise ValueError("no approved production execution identity; no fallback")
    if intent != "explicit_profile": raise ValueError("unknown manifest intent")
    profile=d.get("profile")
    if profile not in (CPU,NATIVE,SDPA): raise ValueError("unsupported execution profile; no fallback")
    cpu_resident_mib = cpu_resident_limit() if profile == CPU else None
    cpu_attention = None
    if profile == CPU:
        cpu_attention = d.get("cpu_attention", "reference_paged_exact")
        if cpu_attention not in ("reference_paged_exact", "legacy_gather_sdpa_reference"):
            raise ValueError("unsupported CPU attention reference")
    elif "cpu_attention" in d:
        raise ValueError("CPU attention choice cannot alter a Native profile")
    base=dict(BASE)
    if profile in (NATIVE, SDPA):base.update(GPU)
    opt=d.get("limits",{})
    optional = {"max_work_item_tokens", "max_context_tokens"} if profile == CPU else set()
    if profile == SDPA:
        optional.add("resident_prefix_layers")
    if type(opt) is not dict or opt.keys()-base.keys()-optional:raise ValueError("unknown execution limits")
    limits={**base,**opt}
    if any(type(v) is not int or v<(0 if k in ("prefetch_depth","resident_prefix_layers") else 1) for k,v in limits.items()):
        raise ValueError("invalid integer execution limit")
    if limits["max_batch_size"]>limits["max_active"]:raise ValueError("batch exceeds active limit")
    native=d.get("native",{})
    if not isinstance(native,dict) or (profile==CPU and native):raise ValueError("unexpected native target")
    if profile in (NATIVE, SDPA):
        req={"sm","max_context","workspace_mib"}
        if "attention_mode" in native and (profile!=SDPA or native["attention_mode"]!="bucketed_sdpa"
                                           or "prefill_batch_tokens" not in native):
            raise ValueError("bucketed_sdpa requires explicit compact Gather SDPA")
        from tools.t07_selection import KEYS,runtime_selection
        if KEYS.intersection(native):
            runtime_selection(profile,native,limits)
            native=dict(native,fusions=tuple(native["fusions"]))
        if not req<=native.keys()<=req|{"prefill_batch_tokens","attention_mode"}|KEYS:
            raise ValueError("unknown native target or bounds")
        decision=device_decision(native["sm"], "dense_research")
        if not decision.allowed: raise ValueError("unknown native target or bounds: "+decision.reason)
        if any(type(v) is not int or v<1 for k,v in native.items() if k not in ("sm","attention_mode") and k not in KEYS):raise ValueError("invalid Native budget")
    if not isinstance(d.get("checkpoint"),str) or not d["checkpoint"].strip():raise ValueError("missing checkpoint path")
    if not isinstance(d.get("checkpoint_sha256"),str) or not re.fullmatch("[a-f0-9]{64}",d["checkpoint_sha256"]):
        raise ValueError("missing checkpoint_sha256; run python -m layer_streaming.entry_manifest digest PATH")
    root=(path.parent/d["checkpoint"]).resolve(strict=True);w,tok,sha=capture(root)
    if sha!=d["checkpoint_sha256"]:raise ValueError("checkpoint content identity mismatch")
    frozen=(root,profile,tuple(sorted(limits.items())),tuple(sorted(native.items())),sha,tok)
    def verify(x):
        return (x.weights is w and x.cpu_attention == cpu_attention and x.cpu_resident_mib == cpu_resident_mib
                and (x.checkpoint,x.profile,x.limits,x.native,x.sha256,x.tok)==frozen)
    return Manifest(*frozen,w,verify,cpu_attention,cpu_resident_mib)

def text_policy():
    # Freeze the shipped template default even when a Jinja clock is available.
    return dict(date_string="26 Jul 2024", add_generation_prompt=True, truncation=False,
                prompt_add_special_tokens=True, messages_add_special_tokens=False,
                template_options="checkpoint_defaults", greedy_top_k=1)


def service_arguments(profile, checkpoint, limits, native, *, host="127.0.0.1", port=0):
    """Serialize resolved settings for both the plan-only receipt and the actual service."""
    if host!="127.0.0.1":raise ValueError("manifest permits loopback only")
    args=["--checkpoint",str(checkpoint),"--host",host,"--port",str(port),"--top-k","1"]
    for k,v in sorted(dict(limits).items()):
        args.extend(("--"+k.replace("_","-"),str(v)))
    if profile==CPU:
        return [*args,"--mode","single","--device","cpu"]
    if profile not in (NATIVE, SDPA):raise ValueError("unsupported manifest profile")
    n=dict(native)
    args0=["--research-sm",n["sm"],"--research-max-context",str(n["max_context"]),
           "--research-max-requests",str(dict(limits)["max_batch_size"]),"--research-workspace-mib",str(n["workspace_mib"])]
    if profile==SDPA:
        args0.append("--gather-sdpa")
        args.extend(("--chat-template-date",text_policy()["date_string"]))
    from tools.t07_selection import KEYS, runtime_selection
    if KEYS.intersection(n):
        mode,_,_,_=runtime_selection(profile,n,limits)
        if mode!="requestwise":
            args.extend(("--dense-compute-mode", mode))
    if "attention_mode" in n:
        if profile!=SDPA or n["attention_mode"]!="bucketed_sdpa" or "prefill_batch_tokens" not in n:
            raise ValueError("invalid physical Attention mode")
        args0.extend(("--attention-mode",n["attention_mode"]))
    if "prefill_batch_tokens" in n:args0.extend(("--research-prefill-batch-tokens",str(n["prefill_batch_tokens"])))
    return [*args0,"--",*args]


def serve_manifest(manifest,*,on_ready=None,host="127.0.0.1",port=0,on_listening=None):
    if type(manifest) is not Manifest or (on_ready and on_listening):raise ValueError("loaded manifest and one callback required")
    manifest.verify()
    args=service_arguments(manifest.profile,manifest.checkpoint,manifest.limits,manifest.native,host=host,port=port)
    if manifest.profile==CPU:
        from tools.serve_gloo_pp_cpu import main
    else:
        from tools.serve_native_varlen_research import main
    return main(args,_manifest=manifest,_on_ready=on_ready,on_listening=on_listening)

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
