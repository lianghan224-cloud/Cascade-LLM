"""B1 standalone Generic Decode research witness. No production route changes."""
import argparse
from contextlib import ExitStack, contextmanager, nullcontext
import hashlib
import json
import math
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROFILES = {
    "llama": ("Llama-3.1-8B-Instruct", 32, 32, 8, 128256),
    "olmoe": ("OLMoE-1B-7B-0924", 16, 16, 16, 50304),
    "qwen3": ("Qwen3-8B", 36, 32, 8, 151936),
}
HISTORY = {"llama": ([128000, 9906], [11]), "olmoe": ([12092], [13])}
GENERIC = "generic_cuda"
MANIFEST = Path(__file__).with_name("pr6a_checkpoint_hashes.txt")


def digest(path):
    with Path(path).open("rb") as f:
        h=hashlib.sha256()
        for b in iter(lambda:f.read(1<<20), b""): h.update(b)
    return h.hexdigest()


def dump(path, obj):
    path.write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+"\n")


def case_for(model, mode, count, path=None):
    vocab = PROFILES[model][-1]
    if mode not in ("greedy","forced") or type(count) is not int or not 2<=count<=64:
        raise ValueError("incorrect trajectory mode or generation length")
    if path is None:
        if model not in HISTORY:
            raise ValueError("Qwen3 original input unavailable; supply --case as new witness")
        prompt,forced=HISTORY[model]
        raw={"prompt":prompt,"forced":forced}
    else:
        raw=json.loads(Path(path).read_text())
    if not isinstance(raw,dict) or set(raw)-{"prompt","forced","eos_ids","max_tv","max_logprob_error"}:
        raise ValueError("unknown case schema")
    def ids(key):
        x=raw.get(key,[])
        if not isinstance(x,list) or any(type(i) is not int or not 0<=i<vocab for i in x):
            raise ValueError("invalid "+key)
        return x
    prompt,forced,eos=ids("prompt"),ids("forced"),ids("eos_ids")
    if not prompt or (mode=="forced" and not forced) or len(prompt)+(len(forced) if mode=="forced" else count-1)>2112:
        raise ValueError("invalid B1 prompt or continuation")
    gates={k:raw[k] for k in ("max_tv","max_logprob_error") if k in raw}
    if any(type(v) not in (float,int) or not math.isfinite(v) or v<0 for v in gates.values()):
        raise ValueError("invalid frozen auxiliary gate")
    return dict(model=model,mode=mode,prompt=prompt,forced=forced if mode=="forced" else [],
                greedy_steps=count if mode=="greedy" else None,eos_ids=eos,extra_gates=gates,
                source="new_supplied_ids" if path is not None else "historical_input_ids_new_run",
                case_sha256=digest(path) if path is not None else None)


def checkpoint(p, model, verify):
    name,n,q,k,v = PROFILES[model]
    expected={}
    for line in MANIFEST.read_text().splitlines():
        h,s=line.split()
        folder,filename=s.split("/")
        if folder==name: expected[filename]=h
    metadata={"config.json","model.safetensors.index.json"}
    cfg=json.loads((p/"config.json").read_text())
    shards=set(json.loads((p/"model.safetensors.index.json").read_text())["weight_map"].values())
    if shards|metadata != set(expected):
        raise ValueError("unexpected checkpoint shard inventory")
    actual={s:digest(p/s) for s in sorted(expected if verify else metadata)}
    if any(expected[s]!=h for s,h in actual.items()):
        raise ValueError("checkpoint differs from frozen SHA manifest")
    if (cfg["model_type"],cfg["num_hidden_layers"],cfg["num_attention_heads"],cfg["num_key_value_heads"],cfg["vocab_size"])!=(model,n,q,k,v):
        raise ValueError("checkpoint geometry differs from frozen profile")
    def stamps():
        return {s:((p/s).stat().st_ino,(p/s).stat().st_size,(p/s).stat().st_mtime_ns) for s in expected}
    return actual, stamps


def trajectory(case,vocab,step,completed=None):
    import torch
    rows,logs,tokens=[] if completed is None else completed,[],[]
    chunk=list(case["prompt"])
    count=1+len(case["forced"]) if case["mode"]=="forced" else case["greedy_steps"]
    used=0
    for i in range(count):
        t=step(i,list(chunk),used+len(chunk)).detach().to(device="cpu",dtype=torch.float32)
        if t.shape!=(1,len(chunk),vocab) or not bool(t.isfinite().all()):
            raise ValueError("missing or nonfinite full-vocabulary rows")
        t=t[0].contiguous()
        pred=int(t[-1].argmax())
        rows.append(t.clone())
        logs.append(dict(index=i,phase="decode" if i else "prefill",input_ids=list(chunk),
                         start=used,stop=used+len(chunk),prediction=pred))
        used+=len(chunk)
        if case["mode"]=="greedy":
            tokens.append(pred)
            if pred in case["eos_ids"]: break
            chunk=[pred]
        elif i<len(case["forced"]): chunk=[case["forced"][i]]
    return torch.cat(rows),logs,tokens


def row_gates(x,y,extra):
    import torch
    if x.ndim!=2 or y.shape!=x.shape or x.shape[0]<1 or x.shape[1]<10:
        raise ValueError("incomplete logits")
    if x.dtype!=torch.float32 or y.dtype!=torch.float32 or not (x.isfinite().all() and y.isfinite().all()):
        raise ValueError("invalid lossless comparison rows")
    records=[]
    for i,(a,b) in enumerate(zip(x,y)):
        d=(a-b).abs()
        unequal=d.ne(0).nonzero().flatten()
        fails=(d>.05+.05*b.abs()).nonzero().flatten()
        native=torch.equal(a.topk(10).indices,b.topk(10).indices)
        stable=torch.equal(a.argsort(descending=True,stable=True)[:10],b.argsort(descending=True,stable=True)[:10])
        greedy=int(a.argmax())==int(b.argmax())
        la,lb=a.double().log_softmax(0),b.double().log_softmax(0)
        tv=float((la.exp()-lb.exp()).abs().sum()*.5)
        lp=float((la-lb).abs().max())
        records.append(dict(row=i,unequal=unequal.numel(),first_unequal=int(unequal[0]) if unequal.numel() else None,
                            outside=fails.numel(),first_outside=int(fails[0]) if fails.numel() else None,
                            max_abs=float(d.max()),ordered_top10=native,stable_ordered_top10=stable,
                            greedy_equal=greedy,total_variation=tv,max_logprob_error=lp,
                            ok=not fails.numel() and native and stable and greedy and
                            tv<=extra.get("max_tv",math.inf) and lp<=extra.get("max_logprob_error",math.inf)))
    return records


def _target(sm=None):
    from layer_streaming.attention_target import AttentionTarget
    return AttentionTarget() if sm is None else AttentionTarget(sm)


def gpu(torch, target=None):
    target = target or _target()
    binding = None
    if "CASCADE_DEVICE_BINDING" in os.environ:
        from tools.qualification_common import active_device_binding, verify_bound_device
        binding = active_device_binding()
    elif not os.environ.get("CUDA_VISIBLE_DEVICES","").isdecimal():
        raise ValueError("bind exactly one allocated GPU in CUDA_VISIBLE_DEVICES")
    if str(torch.__version__)!="2.4.1+cu121" or torch.version.cuda!="12.1":
        raise ValueError("baseline requires Torch 2.4.1+cu121")
    if torch.cuda.device_count()!=1 or not target.matches(torch.cuda.get_device_capability(0)):
        raise ValueError("required one visible " + target.sm.upper())
    if binding is not None:
        verify_bound_device(binding, torch)
    torch.cuda.set_device(0)
    return torch.device("cuda:0")

@contextmanager
def capture_context(torch, arm):
    # The pinned weight staging slots are written by a producer thread. Create
    # normal tensors for Cascade's shared resources, as the production entry does.
    with torch.inference_mode(arm.startswith("hf-")), torch.no_grad():
        yield


def hf_capture(torch, device, case, checkpoint_dir, traces, provenance, completed):
    import inspect
    import transformers
    from transformers import AutoModelForCausalLM
    # Single CPU-only PyTorch build cannot discover or initialize any GPU, even in dependency loaders.
    if device.type=="cpu" and torch.version.cuda is not None:
        raise ValueError("HF CPU reference requires CPU-only Torch build (no accelerator probes)")
    model=AutoModelForCausalLM.from_pretrained(checkpoint_dir,local_files_only=True,trust_remote_code=False,
                    torch_dtype=torch.bfloat16,attn_implementation="sdpa").eval().to(device)
    model_source=Path(inspect.getfile(type(model)))
    provenance.update(hf_class=type(model).__name__,hf_source_sha256=digest(model_source),
                      hf_implementation=getattr(model.config,"_attn_implementation",None),hf_ops=[])
    if provenance["hf_implementation"]!="sdpa": raise ValueError("unexpected HF attention configuration")
    if next(model.parameters()).dtype!=torch.bfloat16: raise ValueError("HF weights did not load as BF16")
    from tools.generic_decode_trace import hf_taps
    current=[None]
    cache=None
    def step(i,chunk,total):
        nonlocal cache
        current[0]=i
        context=nullcontext() if device.type=="cpu" else torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU])
        with context as prof:
            kwargs={"output_router_logits":True} if case["model"]=="olmoe" else {}
            out=model(input_ids=torch.tensor([chunk],device=device),past_key_values=cache,use_cache=True,**kwargs)
            cache=out.past_key_values
        if device.type=="cuda":
            ops={e.key:e.count for e in prof.key_averages() if e.key in {
                "aten::_scaled_dot_product_flash_attention","aten::_scaled_dot_product_efficient_attention",
                "aten::_scaled_dot_product_attention_math","aten::_scaled_dot_product_cudnn_attention"}}
            if sum(ops.values())!=PROFILES[case["model"]][1]:
                raise ValueError("unknown or incomplete HF SDPA physical operator evidence")
            provenance["hf_ops"].append(ops)
        if case["model"]=="olmoe":
            routing=out.router_logits
            if len(routing)!=model.config.num_hidden_layers: raise ValueError("incomplete HF router outputs")
            logits=routing[2].reshape(len(chunk),-1)
            vals,ix=logits.float().softmax(-1).topk(model.config.num_experts_per_tok)
            if model.config.norm_topk_prob: vals=vals/vals.sum(-1,keepdim=True)
            for name,t in (("router_logits",logits),("expert_ids",ix),("routing_weights",vals.to(torch.bfloat16))):
                traces[f"{i}/layer2/{name}"]=t.detach().cpu().reshape(len(chunk),-1).contiguous()
        return out.logits
    from tools.generic_decode_trace import hf_sdpa_input_tap
    _,_,h,k,v=PROFILES[case["model"]]
    seen=provenance["hf_layer0_visibility"]=[]
    with hf_taps(model,current,traces), hf_sdpa_input_tap(model,current,traces,h,k,seen):
        result=trajectory(case,v,step,completed)
    if len(seen)!=len(result[1]): raise ValueError("missing actual HF layer0 SDPA call")
    return result


def cascade_capture(torch,device,case,p,arm,traces,provenance,completed,*,target=None):
    from layer_streaming.attention.paged import default_paged_registry
    target = target or _target()
    if not target.matches(torch.cuda.get_device_capability(device)):
        raise ValueError("capture device changed")
    registry = default_paged_registry(native_b1_target=target if arm=="native" else None)
    from layer_streaming import KVPolicy,adapter_for_config
    from layer_streaming.entry_binding import decide_entry
    from layer_streaming.model_config import load_local_model_config,check_entry_discovery
    from layer_streaming.model_registry import resolve_model
    from layer_streaming.kv.runtime import PagedKVRuntime
    from layer_streaming.kv.api import RequestKVCacheV1
    from layer_streaming.engine import open_dense_streaming_resources
    which=case["model"]
    spec=resolve_model(p); cfg=load_local_model_config(p)
    check_entry_discovery(p,spec,cfg)
    decision=decide_entry(spec,"run",device="cuda",width=1).require()
    factory=decision.factory()
    policy=decision.policy(cfg,weight_store="pinned_staging",slots=2,embedding_mode="streamed",
                           lm_head_mode="streamed",vocab_chunk_bytes=4*1024**2)
    adapter=adapter_for_config(cfg)
    adapter.validate_checkpoint(p,cfg,policy).raise_for_error()
    n,h,k,v=PROFILES[which][1:]
    cap=len(case["prompt"])+(len(case["forced"]) if case["mode"]=="forced" else case["greedy_steps"]-1)
    if arm=="native" and cap>64: raise ValueError("Native short control accepts at most 64 visible tokens")
    provider=GENERIC if arm=="generic" else ("native_flash_sdpa_decode_mha" if which=="olmoe" else "native_flash_sdpa_decode")
    prefill="reference_paged_exact" if arm=="generic" else "gather_sdpa_prefill"
    # Native control intentionally has a different Prefill, and is not Generic evidence.
    provenance.update(executor_factory=factory.__module__+"."+factory.__name__,requested=provider,
                      requested_prefill=prefill,native_control_different_prefill=arm=="native")
    with ExitStack() as stack:
        kv=stack.enter_context(PagedKVRuntime(provider_registry=registry,layer_count=n,num_query_heads=h,num_kv_heads=k,head_dim=128,
                  page_count=(cap+15)//16,page_size=16,dtype=torch.bfloat16,device=device,
                  policy=KVPolicy(attention_backend=provider,page_size=16,dtype="bf16"),
                  prefill_backend=prefill,allow_reference=arm=="generic"))
        # Root of trust for one original KV request; do not replace Attention.
        request=RequestKVCacheV1(kv,kv.create_request(cap))
        release=stack.enter_context(ExitStack())
        release.callback(request.close)
        step_no=[None]
        def diagnostic(layer,stage,t):
            if layer==2 and stage in ("router_logits","expert_ids","routing_weights"):
                traces[f"{step_no[0]}/layer2/{stage}"]=t.detach().cpu().reshape(-1,t.shape[-1]).contiguous()
        if which=="olmoe":
            engine=stack.enter_context(factory(p,cfg,policy,device,max_batch_tokens=len(case["prompt"]),
                  max_context_tokens=cap,top_k=10,expert_cache_bytes=0,gpu_budget_bytes=8192<<20,
                  pinned_budget_bytes=512<<20,kv_runtime=kv,diagnostic_callback=diagnostic))
            executor=engine.executor
            # The non-phased manager API lends a request cache to its caller (scheduler uses the same slot).
            executor.kv_cache=request
            executor.return_full_logits=True
        else:
            plan=adapter.build_execution_plan(cfg,policy)
            opened=open_dense_streaming_resources(stack,plan,p,device,weight_store="pinned_staging",
                      slots=2,prefetch_depth=policy.prefetch_depth,embedding_staging_rows=len(case["prompt"]))
            executor=stack.enter_context(factory(cfg,opened.resident,kv_cache=request,vocab_runtime=opened.vocab_runtime,
                                          top_k=10,return_full_logits=True))
            engine=opened.runtime
        from tools.generic_decode_trace import cascade_taps
        cascade_taps(executor,step_no,traces)
        witness=None
        if arm=="generic":
            from tools.generic_decode_route import GenericDecodeWitness
            from tools.generic_decode_trace import put
            def layer0_inputs(index,phase,q,k,v):
                for name,value in (("sdpa_q",q),("visible_k",k),("visible_v",v)):
                    put(traces,f"{index}/layer0/{name}",value)
            witness=stack.enter_context(GenericDecodeWitness(target=target,prefill_provider=prefill,layer_count=n,
                                                            layer0_inputs=layer0_inputs))
        def step(i,chunk,total):
            from layer_streaming.batch_schedule import WorkItemMeta
            step_no[0]=i
            request.work_item_meta=WorkItemMeta.capture("decode" if i else "prefill",(request.state,),
                    (len(chunk),),positions=(tuple(range(total-len(chunk),total)),))
            request.work_item_meta.check_live((request.state,))
            ctx=witness.step("decode" if i else "prefill",i,len(chunk),total) if witness else nullcontext()
            with ctx:
                state=executor.finish(engine.run(executor,executor.begin(torch.tensor([chunk],device=device))))
            return state.logits
        with torch.inference_mode():
            answer=trajectory(case,v,step,completed)
        stats=kv.quiesce()
        actual=stats["actual_attention_execution_summary"]
        provenance["actual_execution"]=actual
        provenance["routing"]=stats["provider_routing_summary"]
        if witness is not None:
            provenance["generic_witness"]=witness.finish()
        else:
            # Diagnostic control only; even a perfectly matching Native result cannot qualify Generic.
            rows=actual["executions"]
            counts={"full_prefill":0,"decode":0}
            for row in rows:
                phase=row["workload"]; expected=prefill if phase=="full_prefill" else provider
                if (row["requested"]!=provider or row["selected"]!=expected or row["returned_provider"]!=expected
                    or row["status"]!="completed" or row["completion_source"]!="cuda_event"
                    or row.get("fallback_reason") is not None or row.get("error") is not None
                    or phase not in counts or (phase=="decode" and row.get("native_op")!="aten::_scaled_dot_product_flash_attention")):
                    raise ValueError("Native control route not substantiated")
                counts[phase]+=row["count"]
            if counts!={"full_prefill":n,"decode":(len(answer[1])-1)*n}:
                raise ValueError("Native control missing layer calls")
        release.close()
        idle=kv.quiesce()
        provenance["cleanup"]={k:idle[k] for k in ("active_requests","kv_pool_allocated_pages")}
        checked_cleanup(provenance)
        return answer

def validate_trajectory(art,raw):
    case=art["case"]
    i=[0]
    def replay(j,chunk,total):
        rec=art["steps"][j]
        if rec["input_ids"]!=chunk or rec["stop"]!=total or rec["index"]!=j:
            raise ValueError("trajectory input identity mismatch")
        k=i[0]; i[0]+=len(chunk)
        return raw[k:i[0]][None]
    _,steps,tokens=trajectory(case,PROFILES[case["model"]][-1],replay)
    if i[0]!=len(raw) or steps!=art["steps"] or tokens!=art["generated_ids"] or len(steps)<2:
        raise ValueError("incomplete or inconsistent B1 Decode trajectory")


def source_id():
    import subprocess
    def git(*args): return subprocess.check_output(["git","-C",str(ROOT),*args],text=True).strip()
    # Hash actual executable files including uncommitted tools during development.
    files=[Path(__file__),ROOT/"tools/generic_decode_route.py",ROOT/"tools/generic_decode_trace.py",ROOT/"layer_streaming/providers/generic_cuda/cuda_source.py",
           ROOT/"layer_streaming/providers/generic_cuda/paged_attention.py",ROOT/"layer_streaming/kv/runtime.py",
           ROOT/"layer_streaming/attention_target.py",ROOT/"layer_streaming/attention/paged/dispatcher.py",
           ROOT/"layer_streaming/attention/paged/native_flash_sdpa.py"]
    return dict(head=git("rev-parse","HEAD"),tree=git("rev-parse","HEAD^{tree}"),
                dirty=bool(git("status","--porcelain")),sources={str(p.relative_to(ROOT)):digest(p) for p in files if p.is_file()})


def checked_sources(s):
    import re
    required={"tools/qualify_generic_decode.py","tools/generic_decode_trace.py","tools/generic_decode_route.py",
              "layer_streaming/providers/generic_cuda/cuda_source.py","layer_streaming/providers/generic_cuda/paged_attention.py",
              "layer_streaming/kv/runtime.py"}
    return (isinstance(s,dict) and s.get("dirty") is False and
            all(re.fullmatch(r"[a-f0-9]{40}",str(s.get(k,""))) for k in ("head","tree")) and
            isinstance(s.get("sources"),dict) and required<=s["sources"].keys() and
            all(re.fullmatch(r"[a-f0-9]{64}",str(v)) for v in s["sources"].values()))


def observed_sources():
    import sys
    files={}
    for name,m in list(sys.modules.items()):
        if not name.startswith(("layer_streaming.","tools.")): continue
        loc=getattr(m,"__file__",None)
        if not loc: continue
        loc=Path(loc).resolve()
        if not loc.is_relative_to(ROOT): raise ValueError("module imported outside frozen checkout: "+name)
        files[str(loc.relative_to(ROOT))]=digest(loc)
    return files


def bitwise_equal(x,y):
    import torch
    return x.dtype==y.dtype and x.shape==y.shape and torch.equal(x.contiguous().view(torch.uint8),y.contiguous().view(torch.uint8))


def artifact(path, expected):
    import torch
    from safetensors.torch import load_file
    meta=json.loads((path/"report.json").read_text())
    if meta.get("schema")!=1 or meta.get("arm") not in expected or meta.get("status")!="CAPTURED_NOT_QUALIFIED":
        raise ValueError("wrong producer or incomplete capture")
    if meta["raw_sha256"]!=digest(path/"raw.safetensors"):
        raise ValueError("raw bytes differ from capture")
    raw=load_file(str(path/"raw.safetensors"),device="cpu")
    if raw["logits"].dtype!=torch.float32: raise ValueError("unexpected saved dtype")
    validate_trajectory(meta,raw["logits"])
    return meta,raw


def gpu_driver_id():
    # Called only after --arm GPU and explicit one-card binding. Do not use nvidia-smi.
    import ctypes
    cd=ctypes.CDLL("libcuda.so.1"); version=ctypes.c_int(); ordinal=ctypes.c_int()
    pci=ctypes.create_string_buffer(64); uuid=(ctypes.c_ubyte*16)()
    get_uuid=getattr(cd,"cuDeviceGetUuid_v2",None) or cd.cuDeviceGetUuid
    calls=[cd.cuDriverGetVersion(ctypes.byref(version)),cd.cuDeviceGet(ctypes.byref(ordinal),0),
           get_uuid(ctypes.byref(uuid),ordinal),cd.cuDeviceGetPCIBusId(pci,64,ordinal)]
    if any(calls) or not version.value or not pci.value or not any(uuid):
        raise ValueError("missing CUDA driver and physical device identity")
    return dict(driver_version=version.value,pci=pci.value.decode("ascii"),gpu_uuid=bytes(uuid).hex())


def checked_env(e):
    import re
    return (isinstance(e,dict) and type(e.get("driver_version")) is int and e["driver_version"]>0 and
            re.fullmatch(r"[a-fA-F0-9:.]+",str(e.get("pci",""))) is not None and
            re.fullmatch(r"[a-f0-9]{32}",str(e.get("gpu_uuid",""))) is not None and
            re.fullmatch(r"[a-f0-9]{40}",str(e.get("torch_git",""))) is not None and bool(e.get("gpu_name")) and
            all(type(e.get(k)) is bool for k in ("tf32_matmul","tf32_cudnn","bf16_reduced","flash_sdp","math_sdp","memory_efficient_sdp")))


def checked_cleanup(meta):
    x=meta.get("cleanup")
    if not isinstance(x,dict) or set(x)!={"active_requests","kv_pool_allocated_pages"} or any(type(v) is not int or v!=0 for v in x.values()):
        raise ValueError("missing post-release quiescent zero inventory")


def validate_model_witness(meta, target=None):
    target = target or _target()
    from tools.generic_decode_route import validate_witness_receipt
    model=meta["case"]["model"]
    _,layers,heads,kv_heads,_=PROFILES[model]
    receipt=meta["generic_witness"]
    validate_witness_receipt(receipt,target=target,prefill_provider=meta["requested_prefill"],layer_count=layers,steps=meta["steps"])
    identities=set()
    for row in receipt["rows"]:
        if row["view"]!="host_v1":
            raise ValueError("Host-V1 qualification cannot include a Device view")
        if row["phase"]=="decode":
            phys=row["physical"]
            identities.add((phys["source_sha256"],phys["retained_ptx_buffer_sha256"]))
        if (row["query_heads"],row["kv_heads"],row["head_dim"],row["softmax_scale"],row["device"])!=(
                  heads,kv_heads,128,1.0/math.sqrt(128),meta["device"]):
            raise ValueError("actual Generic geometry/scale/device does not match checkpoint")
    checked_cleanup(meta)
    if len(identities)!=1:
        raise ValueError("expected one Decode source/PTX identity")
    return next(iter(identities))


def validate_repeat_identity(original_identity, repeat, target=None):
    if validate_model_witness(repeat, target)!=original_identity:
        raise ValueError("B1 repeat Decode source/PTX mismatch")


def compare(a):
    import torch
    target = _target(getattr(a, "target_sm", None))
    c,x=artifact(a.candidate,{"generic"})
    h,y=artifact(a.reference,{"hf-cuda","hf-cpu"})
    target.check_capture(c)
    if h["arm"]=="hf-cuda":
        target.check_peer(c,h)
    if c["case"]!=h["case"] or c["weights"]!=h["weights"]:
        raise ValueError("reference case/checkpoint mismatch")
    case=c["case"]; model=case["model"]
    # Bind to pinned full payload identity, not just equal untrusted manifests.
    name=PROFILES[model][0]
    expected={s.split("/")[1]:v for v,s in (l.split() for l in MANIFEST.read_text().splitlines()) if s.startswith(name+"/")}
    if c["weights"]!=expected: raise ValueError("weight payload identities incomplete or unknown")
    if (c["device"]!="cuda:0" or c["requested"]!=GENERIC or c.get("GPU")!="EXECUTED_UNQUALIFIED" or
            c["requested_prefill"]!="reference_paged_exact" or not c.get("generic_witness")):
        raise ValueError("not a completed original Generic capture")
    original_identity=validate_model_witness(c,target)
    import re
    expected_class={"llama":"LlamaForCausalLM","olmoe":"OlmoeForCausalLM","qwen3":"Qwen3ForCausalLM"}[model]
    if h.get("hf_class")!=expected_class or not re.fullmatch(r"[a-f0-9]{64}",str(h.get("hf_source_sha256",""))):
        raise ValueError("missing independent HF model implementation identity")
    if h.get("hf_implementation")!="sdpa" or h["device"]!=("cpu" if h["arm"]=="hf-cpu" else "cuda:0"):
        raise ValueError("reference provenance mismatch")
    observed=h.get("hf_layer0_visibility")
    if not isinstance(observed,list) or len(observed)!=len(h["steps"]):
        raise ValueError("missing observed HF layer0 visibility")
    for i,(obs,st) in enumerate(zip(observed,h["steps"])):
        if obs.get("step")!=i or obs.get("q_len")!=len(st["input_ids"]) or obs.get("seq_len")!=st["stop"] or obs.get("full_causal_verified") is not True:
            raise ValueError("inconsistent observed HF layer0 visibility")
    rows=[]; first_stage=None; first_stage_outside=None; same_inputs=True
    from tools.generic_decode_trace import required_stages
    for cs,hs in zip(c["steps"],h["steps"]):
        if cs["input_ids"]!=hs["input_ids"]:
            same_inputs=False
            break
        start,end=cs["start"],cs["stop"]
        _,layers,hq,hk,_=PROFILES[model]
        T=end-start
        def expected_stage(key):
            stage=key.rsplit("/",1)[-1]
            if stage=="sdpa_q": return (1,hq,T,128)
            if stage in ("visible_k","visible_v"): return (1,hk,end,128)
            return (1,T,(hk if stage in ("k_proj","v_proj") else hq)*128)
        keys=required_stages(cs["index"],layers)
        keys[3:3]=[f'{cs["index"]}/layer0/{t}' for t in ("sdpa_q","visible_k","visible_v")]
        for key in keys:
            if key not in x or key not in y or x[key].shape!=y[key].shape or tuple(x[key].shape)!=expected_stage(key) or x[key].dtype!=torch.bfloat16 or y[key].dtype!=torch.bfloat16:
                raise ValueError("missing or incompatible stage "+key)
            xx,yy=x[key].float(),y[key].float()
            if not xx.isfinite().all() or not yy.isfinite().all():
                raise ValueError("nonfinite stage "+key)
            delta=(xx-yy).abs()
            if first_stage is None and delta.ne(0).any():
                first_stage={"name":key,"first_flat":int(delta.flatten().ne(0).nonzero()[0]),"max_abs":float(delta.max())}
            outside=delta>.05+.05*yy.abs()
            if first_stage_outside is None and outside.any():
                first_stage_outside={"name":key,"first_flat":int(outside.flatten().nonzero()[0]),"max_abs":float(delta.max())}

        for rec in row_gates(x["logits"][start:end],y["logits"][start:end],case["extra_gates"]):
            rec["row"]+=start
            rows.append(rec)
    same_inputs &= len(c["steps"])==len(h["steps"])
    ok=(same_inputs and len(rows)==len(x["logits"])==len(y["logits"]) and all(r["ok"] for r in rows)
        and c["generated_ids"]==h["generated_ids"])
    route_rows=[]
    if model=="olmoe":
        for cs,hs in zip(c["steps"],h["steps"]):
            if cs["input_ids"]!=hs["input_ids"]: break
            key=f"{cs['index']}/layer2/"
            for stage in ("expert_ids","routing_weights","router_logits"):
                shape=(len(cs["input_ids"]),64 if stage=="router_logits" else 8)
                if any(key+stage not in raw or tuple(raw[key+stage].shape)!=shape or not bool(torch.isfinite(raw[key+stage]).all()) for raw in (x,y)):
                    raise ValueError("missing OLMoE layer-2 evidence")
            ix,iy=x[key+"expert_ids"],y[key+"expert_ids"]
            wx,wy=x[key+"routing_weights"].float(),y[key+"routing_weights"].float()
            for ids in (ix,iy):
                if ids.dtype not in (torch.int32,torch.int64) or ids.min()<0 or ids.max()>=64 or (ids.sort().values.diff(dim=-1)==0).any():
                    raise ValueError("invalid observed expert IDs")
            sets=torch.equal(ix.sort().values,iy.sort().values)
            order=torch.equal(ix,iy)
            # Align weights by expert ID, not top-k position.
            remap_x=wx.gather(-1,ix.argsort(-1)); remap_y=wy.gather(-1,iy.argsort(-1))
            w_ok=sets and bool(((remap_x-remap_y).abs()<=.05+.05*remap_y.abs()).all())
            route_rows.append(dict(step=cs["index"],expert_sets_equal=sets,ordered_experts_equal=order,weights_match=w_ok))
            ok &= sets and w_ok
    bitwise=None
    if a.repeat:
        rep,z=artifact(a.repeat,{"generic"})
        target.check_peer(c,rep)
        if (rep["run_id"]==c["run_id"] or rep["case"]!=case or rep["weights"]!=expected or
                any(rep.get(k)!=c.get(k) for k in ("sm","torch","cuda_build","transformers","GPU","requested","requested_prefill")) or
                rep["source"]!=c["source"] or rep["device"]!=c["device"] or rep.get("numeric_env")!=c.get("numeric_env") or rep.get("executed_sources")!=c.get("executed_sources")):
            raise ValueError("not an independent same-source B1 repeat")
        validate_repeat_identity(original_identity,rep,target)
        bitwise=rep["steps"]==c["steps"] and z.keys()==x.keys() and all(bitwise_equal(z[k],x[k]) for k in x)
        ok &= bitwise
    def executable_identity_ok(meta):
        frozen=meta.get("source",{}).get("sources",{})
        actual=meta.get("executed_sources",{})
        wanted=("tools/generic_decode_route.py","layer_streaming/kv/runtime.py",
                "layer_streaming/providers/generic_cuda/cuda_source.py","layer_streaming/providers/generic_cuda/paged_attention.py")
        return (checked_sources(meta.get("source")) and
                all(k in frozen and actual.get(k)==frozen[k] for k in wanted))
    compatible = (executable_identity_ok(c) and h["arm"]=="hf-cuda" and h.get("GPU")=="EXECUTED_UNQUALIFIED" and target.matches(h.get("sm")) and h["torch"]==c["torch"]=="2.4.1+cu121"
                  and h["cuda_build"]==c["cuda_build"]=="12.1" and h["transformers"]==c["transformers"]
                  and checked_sources(h["source"]) and c["source"]==h["source"] and c.get("numeric_env")==h.get("numeric_env") and checked_env(c.get("numeric_env"))
                  and len(h.get("hf_ops",[]))==len(h["steps"]) and all(op=={"aten::_scaled_dot_product_flash_attention":PROFILES[model][1]} for op in h["hf_ops"]))
    # Per-case result only; never promote a profile from one prompt or accept a different HF backend.
    status="FAIL" if not ok else ("SAMPLE_PASS" if compatible and bitwise is True else "DIAGNOSTIC_ONLY")
    if status=="SAMPLE_PASS" and any(m.get("synthetic_fixture") for m in (c,h,rep)):
        status="SYNTHETIC_MATCH_NOT_QUALIFIED"
    result=dict(status=status,model=model,mode=case["mode"],target_sm=target.sm,
                decode_source_sha256=original_identity[0],decode_ptx_buffer_sha256=original_identity[1],first_unequal_row=next((r["row"] for r in rows if r["unequal"]),None),
                first_outside_row=next((r["row"] for r in rows if r["outside"]),None),
                first_ranking_change=next((r["row"] for r in rows if not r["ordered_top10"] or not r["stable_ordered_top10"]),None),
                first_observed_stage_difference=first_stage,first_observed_stage_outside=first_stage_outside,
                same_input_trajectory=same_inputs,b1_bitwise=bitwise,reference_gpu_environment_match=compatible,
                generic_raw_sha256=c["raw_sha256"],hf_raw_sha256=h["raw_sha256"],rows=rows,layer2_router=route_rows)
    if a.native_control:
        m,z=artifact(a.native_control,{"native"})
        target.check_peer(c,m)
        pname="native_flash_sdpa_decode_mha" if model=="olmoe" else "native_flash_sdpa_decode"
        if (m["case"]!=case or m["weights"]!=expected or m["device"]!="cuda:0"
            or m.get("requested")!=pname or m.get("requested_prefill")!="gather_sdpa_prefill"
            or m.get("source")!=c["source"] or m.get("torch")!=c["torch"]):
            raise ValueError("Native control identity mismatch")
        checked_cleanup(m)
        counts={"full_prefill":0,"decode":0}
        for row in m["actual_execution"]["executions"]:
            phase=row["workload"]; want=pname if phase=="decode" else "gather_sdpa_prefill"
            if (phase not in counts or row["requested"]!=pname or row["selected"]!=want or row["returned_provider"]!=want
                or row["status"]!="completed" or row["completion_source"]!="cuda_event" or row.get("fallback_reason") is not None
                or row.get("error") is not None or (phase=="decode" and row.get("native_op")!="aten::_scaled_dot_product_flash_attention")):
                raise ValueError("Native control lacks actual completed calls")
            counts[phase]+=row["count"]
        if counts!={"full_prefill":PROFILES[model][1],"decode":(len(m["steps"])-1)*PROFILES[model][1]}:
            raise ValueError("Native control layer count mismatch")
        control={"raw_sha256":m["raw_sha256"],"role":"control_only_different_prefill","steps":[]}
        for ms,cs,hs in zip(m["steps"],c["steps"],h["steps"]):
            if not ms["input_ids"]==cs["input_ids"]==hs["input_ids"]: break
            lo,hi=ms["start"],ms["stop"]
            control["steps"].append({"index":ms["index"],"start":lo,"stop":hi,
                    "generic_vs_native":row_gates(x["logits"][lo:hi],z["logits"][lo:hi],case["extra_gates"]),
                    "native_vs_hf":row_gates(z["logits"][lo:hi],y["logits"][lo:hi],case["extra_gates"])})
        result["native_control"]=control
    dump(a.output/"comparison.json",result)
    return 0 if status=="SAMPLE_PASS" else 2


def main(argv=None):
    import uuid
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm",required=True,choices=("plan","hf-cpu","hf-cuda","generic","native","compare"))
    p.add_argument("--target-sm", help="expected experimental GPU target, e.g. sm89 (default sm86)")
    p.add_argument("--model",choices=tuple(PROFILES))
    p.add_argument("--checkpoint",type=Path)
    p.add_argument("--mode",choices=("forced","greedy"),default="forced")
    p.add_argument("--greedy-steps",type=int,default=3)
    p.add_argument("--case",type=Path)
    p.add_argument("--candidate",type=Path)
    p.add_argument("--reference",type=Path)
    p.add_argument("--repeat",type=Path)
    p.add_argument("--native-control",type=Path)
    p.add_argument("--output",required=True,type=Path)
    a=p.parse_args(argv)
    if a.arm=="hf-cpu" and a.target_sm is not None:
        p.error("CPU reference cannot be assigned GPU identity")
    target = _target(a.target_sm) if a.target_sm is not None else None
    a.output.mkdir(parents=True,exist_ok=False)
    base=dict(schema=1,status="INCOMPLETE",arm=a.arm,GPU="GPU_NOT_RUN")
    if target is not None:
        base["target_sm"]=target.sm
    def save(): dump(a.output/"report.json",base)
    save()
    completed=[]; traces={}
    try:
        if a.arm=="compare":
            if not a.candidate or not a.reference: p.error("compare requires --candidate and --reference")
            code=compare(a)
            base.update(status="COMPARISON_COMPLETE",result=json.loads((a.output/"comparison.json").read_text())["status"])
            save()
            return code
        if not a.model or not a.checkpoint: p.error("--model and --checkpoint required")
        case=case_for(a.model,a.mode,a.greedy_steps,a.case)
        cap=len(case["prompt"])+(len(case["forced"]) if case["mode"]=="forced" else case["greedy_steps"]-1)
        if a.arm=="native" and cap>64:
            raise ValueError("Native short B1 control unavailable above 64 visible tokens")
        weights,stamps=checkpoint(a.checkpoint,a.model,a.arm!="plan")
        if case["mode"]=="greedy" and (a.case is None or "eos_ids" not in json.loads(a.case.read_text())):
            gpath=a.checkpoint/"generation_config.json"
            if not gpath.is_file(): gpath=a.checkpoint/"config.json"
            eos=json.loads(gpath.read_text()).get("eos_token_id")
            if type(eos) is int: eos=[eos]
            if not isinstance(eos,list) or not eos or any(type(t) is not int or not 0<=t<PROFILES[a.model][-1] for t in eos):
                raise ValueError("missing valid checkpoint EOS IDs for natural generation")
            case["eos_ids"]=eos
            case["eos_source_sha256"]=digest(gpath)
        before=stamps()
        base.update(case=case,weights=weights,run_id=str(uuid.uuid4()),source=source_id(),
                    prefill_strategy="reference_paged_exact" if a.arm in ("generic","plan") else None)
        if a.arm=="plan":
            base.update(status="PLAN_ONLY",payload="NOT_READ")
            save(); return 0
        import torch
        import transformers
        from safetensors.torch import save_file
        dev=torch.device("cpu") if a.arm=="hf-cpu" else gpu(torch,target)
        base.update(device=str(dev),sm=None if dev.type=="cpu" else list(torch.cuda.get_device_capability(dev)),
                    torch=str(torch.__version__),transformers=str(transformers.__version__),cuda_build=torch.version.cuda,
                    GPU="GPU_NOT_RUN" if dev.type=="cpu" else "EXECUTED_UNQUALIFIED")
        if dev.type=="cuda":
            base["numeric_env"]={**gpu_driver_id(),"gpu_name":torch.cuda.get_device_name(dev),"torch_git":str(torch.version.git_version),
                "tf32_matmul":torch.backends.cuda.matmul.allow_tf32,"tf32_cudnn":torch.backends.cudnn.allow_tf32,
                "bf16_reduced":torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
                "flash_sdp":torch.backends.cuda.flash_sdp_enabled(),"math_sdp":torch.backends.cuda.math_sdp_enabled(),
                "memory_efficient_sdp":torch.backends.cuda.mem_efficient_sdp_enabled()}
        save()
        with capture_context(torch, a.arm):
            if a.arm.startswith("hf-"):
                raw,steps,generated=hf_capture(torch,dev,case,a.checkpoint,traces,base,completed)
            else:
                raw,steps,generated=cascade_capture(torch,dev,case,a.checkpoint,a.arm,traces,base,completed,target=target)
        base["executed_sources"]=observed_sources()
        if stamps()!=before: raise ValueError("checkpoint changed during execution")
        save_file({"logits":raw,**traces},str(a.output/"raw.safetensors"))
        base.update(raw_sha256=digest(a.output/"raw.safetensors"),steps=steps,generated_ids=generated)
        validate_trajectory(base,raw)
        base.update(status="CAPTURED_NOT_QUALIFIED")
        save(); return 0
    except Exception as exc:
        # Never certify a partial trajectory; keep recoverable CPU copies from completed returns.
        if completed and not (a.output/"raw.safetensors").exists():
            try:
                save_file({"unqualified_completed_rows":torch.cat(completed),**traces},str(a.output/"partial.safetensors"))
                base["partial_sha256"]=digest(a.output/"partial.safetensors")
            except Exception as retention_error:
                base["partial_retention_error"]=str(retention_error)
        base.update(error=type(exc).__name__+": "+str(exc))
        save(); raise


if __name__=="__main__":
    raise SystemExit(main())
