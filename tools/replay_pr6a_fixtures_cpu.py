"""CPU-only PR6A replay of pinned historical attention captures (no HF/model load)."""
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load as load_tensors

from tools.pr6a_attention_reference import compact_reference, close_stats, logits_gate

PHASES=("prefill","decode_0")
MANIFEST=Path(__file__).resolve().parents[1]/"docs/evidence/PR6A_CAPTURE_MANIFEST.json"


def checked_bytes(root,name,files):
    entry=files[name]
    path=root/name
    # Only small, manifest-pinned JSON and safetensor payloads, no pickle.
    if Path(name).name!=name or not 0<entry["bytes"]<=8*1024*1024:
        raise ValueError("invalid manifest path/size")
    if not path.is_file():
        raise FileNotFoundError("missing fixture: "+name)
    if path.stat().st_size!=entry["bytes"]:
        raise ValueError("size mismatch: "+name)
    b=path.read_bytes()
    if hashlib.sha256(b).hexdigest()!=entry["sha256"]:
        raise ValueError("SHA-256 mismatch: "+name)
    return b


def floats(x):
    if x.device.type!="cpu" or not x.is_floating_point():
        raise ValueError("CPU floating tensor required")
    return x.float().numpy()


def equal(a,b,label):
    if a.dtype!=b.dtype or a.shape!=b.shape or not torch.equal(a,b):
        raise ValueError("upstream mismatch: "+label)


def rope(x,cos,sin):
    # Historical HF eager formula, explicitly retaining capture dtype at each op.
    if x.shape[-1]%2 or cos.shape!=sin.shape or tuple(cos.shape)!=(1,x.shape[2],x.shape[-1]):
        raise ValueError("RoPE geometry")
    front,back=x.chunk(2,dim=-1)
    return x*cos[:,None]+torch.cat((-back,front),dim=-1)*sin[:,None]


def independent(q,k,v,pos,scale,outputs):
    if q.dtype!=torch.bfloat16 or not q.dtype==k.dtype==v.dtype:
        raise ValueError("this archive is BF16 only")
    answers={}
    for precision in ("fp32","fp64"):
        raw=compact_reference(*(floats(t)[0] for t in (q,k,v)),pos,scale,precision)
        rounded=torch.from_numpy(raw).to(q.dtype).unsqueeze(0)
        for name,t in outputs.items():
            answers[precision+"_round_bf16_vs_"+name]=close_stats(floats(rounded),floats(t))
    return answers


def llama(data,case):
    tensors=load_tensors(data("llama-layer0-attention-capture.safetensors"))
    report=json.loads(data("llama-layer0-attention-replay.json"))
    full=json.loads(data("llama8b-reference-isolation.json"))
    checked_tokens(case,report,full)
    if report["kv_capability"]["attention"]["provider_name"]!="generic_cuda":
        raise ValueError("Llama provider")
    out={"scope":"pinned historical real layer0 GPU tensors; replayed on CPU",
         "physical_pool":"NOT_CAPTURED; reads compare captured compact history with concatenated appends",
         "producer":"single shared projection/rope before alternative attention calls, not two independent full-model QKV traces",
         "phases":{}}
    prev_k=prev_v=None
    for phase in PHASES:
        m=report["phases"][phase]
        def t(key):
            return tensors[phase+"/"+key]
        q,k,v=map(t,("rotated_q","rotated_k","v_proj"))
        equal(rope(t("q_proj"),t("cos"),t("sin")),q,"Q RoPE")
        equal(rope(t("k_proj"),t("cos"),t("sin")),k,"K RoPE")
        prev_k=k if prev_k is None else torch.cat((prev_k,k),dim=2)
        prev_v=v if prev_v is None else torch.cat((prev_v,v),dim=2)
        equal(t("read_k"),prev_k,"read K")
        equal(t("read_v"),prev_v,"read V")
        pos=t("position_ids")[0].tolist()
        if (pos!=m["position_ids"] or m["effective_kv_length"]!=prev_k.shape[2] or
            m["gqa_groups"]!=q.shape[1]//k.shape[1] or m["scale"]!=1/math.sqrt(q.shape[-1])):
            raise ValueError("Llama capture geometry/position/scale")
        obs={k:t("attention_"+k) for k in ("cascade","hf","fp32")}
        out["phases"][phase]=dict(positions=pos,shapes=[list(x.shape) for x in (q,prev_k,prev_v)],
             capture_cascade_vs_hf=close_stats(floats(obs["cascade"]),floats(obs["hf"])),
             independent=independent(q,prev_k,prev_v,pos,m["scale"],obs))
    out["hf_logits_archived_report_only"]={p:full["comparisons"][p+"/logits"] for p in PHASES}
    out["hf_raw_original_logits"]="BLOCKED_FIXTURE; reinjected logits cannot stand in for original"
    return out


def checked_tokens(case,*reports):
    for r in reports:
        if r["input_ids"]!=case["prompt"] or r["decode_ids"]!=case["forced"]:
            raise ValueError("wrong token trajectory")

def olmoe(data,case):
    tensors=load_tensors(data("olmoe-decode-attention-full.safetensors"))
    meta=json.loads(data("olmoe-decode-attention-full.json"))
    full=load_tensors(data("olmoe-two-step-final-logits.safetensors"))
    full_report=json.loads(data("olmoe-two-step-after-ordered-final.json"))
    patch=json.loads(data("olmoe-attention-patching-final.json"))
    checked_tokens(case,meta,full_report,patch)
    out={"scope":"pinned original layer0 GPU tensors and separately captured original BF16 full-vocab comparison; CPU replay",
         "physical_pool":"table/slot/occupancy captured, valid logical readback captured; pool bytes and invalid tails NOT_CAPTURED",
         "generic_output":"raw returned generic attention not stored; same-input FP32 proxy only when persisted equality proves this capture",
         "phases":{}}
    prev_k=prev_v=None
    for phase in PHASES:
        m=meta["attention_diagnosis"][phase]
        g=m["candidate_kernel"]
        def t(kind,key):
            return tensors[kind+"/"+phase+"/"+key]
        def c(key):
            return t("candidate",key)
        def f(key):
            return t("reference",key)
        for key in ("raw_q","raw_k","raw_v","q_norm","k_norm","clipped_q","clipped_k","clipped_v",
                    "cos","sin","rotated_q","rotated_k"):
            equal(c(key),f(key),key)
        q,k,v=map(c,("rotated_q","append_k","append_v"))
        for key in ("q","k"):
            equal(rope(c("rope_input_"+key),c("cos"),c("sin")),c("rotated_"+key),"RoPE "+key)
        equal(q,f("sdpa_q"),"SDPA Q")
        equal(k,c("rotated_k"),"K append")
        equal(k,c("written_k"),"K write")
        equal(v,c("written_v"),"V write")
        prev_k=k if prev_k is None else torch.cat((prev_k,k),dim=2)
        prev_v=v if prev_v is None else torch.cat((prev_v,v),dim=2)
        for key,x in (("k",prev_k),("v",prev_v)):
            equal(x,c("read_"+key+"_query_0"),"logical "+key)
            equal(x,f("cache_"+key),"HF cache "+key)
            equal(x,f("sdpa_"+key),"SDPA "+key)
        pos=c("query_positions").tolist()
        n=prev_k.shape[2]
        if (g["provider"]!="generic_cuda" or g["selected_provider"]!=("generic_cuda" if phase=="decode_0" else "reference_paged_exact") or
            g["softmax_scale"]!=1/math.sqrt(q.shape[-1]) or not g["causal"] or
            g["gqa_groups"]!=1 or q.shape[1]!=k.shape[1] or not m["visible_positions_equal"] or
            m["hf"]["position_ids"]!=[pos] or g["visible_positions"]!=[list(range(n))] or
            c("logical_block_ids").tolist()!=[0] or c("page_valid_tokens").tolist()!=[n] or
            c("slot_offsets").tolist()!=[n-1] or c("sequence_lengths").tolist()!=[n] or
            c("slot_page_ids").tolist()!=c("flat_block_table").tolist() or
            c("block_table_indptr").tolist()!=[0,1] or c("query_indptr").tolist()!=[0,1] or
            g["page_size"]<n):
            raise ValueError("OLMoE physical metadata, phase or provider")
        proxy=m["same_input_replay"]["generic_vs_fp32_same_input"]
        if not proxy["shape_equal"] or proxy["unequal_elements"] or proxy["max_abs_error"]:
            raise ValueError("proxy not established")
        obs={"selected_fp32_proxy":c("same_input_fp32"),"flash":c("same_input_flash"),"hf":f("sdpa_output")}
        logits=logits_gate(full["candidate/"+phase+"/full_logits"],
                           full["reference/"+phase+"/full_logits"],vocab=50304)
        stage=patch["steps"][phase]["router_layer_2"]
        out["phases"][phase]=dict(positions=pos,provider=g["selected_provider"],shapes=[list(x.shape) for x in (q,prev_k,prev_v)],
            selected_proxy_vs_hf=close_stats(floats(obs["selected_fp32_proxy"]),floats(obs["hf"])),
            independent=independent(q,prev_k,prev_v,pos,g["softmax_scale"],obs),
            logits=logits,raw_topk_source="separate original two-step final capture",
            historical_patching_report={k:stage[k] for k in ("original_set_equal_hf","patched_set_equal_hf")})
    return out


def replay(root):
    m=json.loads(MANIFEST.read_text())
    def data(name):
        return checked_bytes(root,name,m["files"])
    result={"artifact_schema":1,"run_device":"cpu","new_gpu_run":"NOT_RUN",
            "manifest_sha256":hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
            "numpy":np.__version__,"torch":torch.__version__,"models":{}}
    for fn in (llama,olmoe):
        name=fn.__name__
        try:
            result["models"][name]={"status":"REPLAYED_CAPTURE","results":fn(data,m[name])}
        except (FileNotFoundError,KeyError) as e:
            result["models"][name]={"status":"BLOCKED_FIXTURE","reason":str(e)}
    result["models"]["qwen3"]={"status":"BLOCKED_FIXTURE","reason":
        "No frozen raw Qwen3-8B RoPE/QKV, full-vocab and original route capture were located in this archive."}
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive",type=Path,required=True,help="original validation-2026-12-04 directory")
    args=parser.parse_args()
    result=replay(args.archive)
    print(json.dumps(result,indent=2,allow_nan=False))
    # Partial evidence is surfaced both in JSON and in exit status.
    return 2 if any(x["status"]=="BLOCKED_FIXTURE" for x in result["models"].values()) else 0


if __name__=="__main__":
    sys.exit(main())
