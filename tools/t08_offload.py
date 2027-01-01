"""Offloaded independent HF trajectories with measured CPU backing, owner and cache checks."""
from collections import Counter
from hashlib import sha256 as _hash
from importlib import import_module
from math import prod
from pathlib import Path

from .d2_reference_execution import OFFLOAD, observe, prepare
from .practical_oversize_hf import backing_weights
from .release_d2_evidence import case_check, demand
from .t07_selection import digest
from .t08_model import logical_tensors, verify as verify_model
from .t08_reference import _implementation, _installed, _proof


def _contract(case, manifest, gpu_budget_bytes, device):
    g=manifest["geometry"]
    rows=case_check(case,g["vocab"])
    tied={"lm_head.weight":"model.embed_tokens.weight"} if g["tied"] else {}
    demand(manifest["aliases"]==tied and all(key in manifest["tensors"] for key in tied.values()),
           "incorrect reference weight aliases")
    backing=logical_tensors(manifest)
    tensors={**backing,**{alias:backing[key]
                                     for alias,key in manifest["aliases"].items()}}
    owners=Counter()
    for key,item in tensors.items():
        owners[key.rpartition(".")[0]]+=prod(item["shape"])
    # HF executes one request at a time. Match the conservative cache and workspace
    # bounds of practical_oversize_hf, using the largest parameter owner.
    length=max(len(r["prompt_ids"])+len(r["forced_ids"])+1 for r in rows)
    prompt=max(len(r["prompt_ids"]) for r in rows)
    cache=4*g["layers"]*g["kv_heads"]*g["head_dim"]*length
    width=max(g["hidden"],g["heads"]*g["head_dim"],g["intermediate"])
    workspace=2*cache+prompt*(8*g["vocab"]+32*width)+(512<<20)
    owner=2*max(owners.values())
    demand(length<=manifest["config"]["max_position_embeddings"],"offloaded reference exceeds context")
    demand(type(gpu_budget_bytes) is int and gpu_budget_bytes>=owner+workspace,
           f"insufficient offloaded reference budget, need {owner+workspace} bytes")
    forwards=2*sum(1+len(r["forced_ids"]) for r in rows)
    placement=dict(mode=OFFLOAD,execution_device=device,owners=dict(owners),
                   calls=dict.fromkeys(owners,forwards),idle_parameter_device="meta")
    return dict(placement=placement,parameter_bytes=2*sum(prod(t["shape"]) for t in backing.values()),
                largest_owner_bytes=owner,workspace_bytes=workspace,gpu_budget_bytes=gpu_budget_bytes,
                cache_checked_calls=forwards,backing={name:t["sha256"] for name,t in tensors.items()})


def validate_plan(plan):
    """Apply the live HF contract before group launch, on binding and in replay.

    This reads only approved metadata. The reservation is an input, never
    enlarged here to make a failing study appear admissible.
    """
    if not plan.get("offload", False):
        return
    manifest, case = plan["reference_manifest"], plan["reference_case"]
    need = plan["resources"]
    devices = need["device_bytes"]
    demand(plan["offload"] is True and digest(manifest) == plan["reference_sha256"]
           and digest(plan.get("case", case)) == digest(case)
           and type(devices) is list and len(devices) == 1, "unbound offloaded reference")
    contract = _contract(case, manifest, devices[0], "cuda:0")
    # Raw teacher and free logits coexist with the CPU backing. torch.cat
    # and the per-forward float/clone can overlap the longest request.
    lengths = [len(r["prompt_ids"]) + len(r["forced_ids"]) for r in case["requests"]]
    logits = 4 * manifest["geometry"]["vocab"] * (2 * sum(lengths) + 2 * max(lengths))
    # Count every logical backing until physical sharing has been verified.
    # Never lower the independent host floor, interpreter or memlock reserve.
    backing = 2 * sum(contract["placement"]["owners"].values())
    host = max((200 << 30) + 1, backing + logits + (8 << 30))
    demand(all(type(need.get(k)) is int and need[k] >= host for k in ("capacity", "available"))
           and type(need.get("memlock")) is int and need["memlock"] >= 8 << 30,
           f"insufficient offloaded reference host reservation, need {host} bytes")


def _sources(manifest, device):
    cls,source=_implementation(manifest,device)
    modules=[import_module(name) for name in ("accelerate","accelerate.big_modeling",
                                               "accelerate.hooks","accelerate.utils.modeling")]
    source["installation"]["accelerate"]=_installed("accelerate",modules)
    return cls,source


def verify(raw, provenance, case, manifest, sha256, *, device, gpu_budget_bytes):
    """Reconstruct owner inventory and re-check both full-vocabulary trajectories."""
    _,source=_sources(manifest,str(device))
    proof=_proof(raw,case,manifest,sha256,str(device),source)
    proof.update(offload=_contract(case,manifest,gpu_budget_bytes,str(device)))
    demand(digest(provenance)==digest(proof),"changed HF offload provenance, device, owner or cache evidence")


def capture(checkpoint: Path, case: dict, *, device, manifest, sha256, gpu_budget_bytes,
            check_authorization=None):
    """Only the supervised live actor may select a CUDA device. CPU is for tiny validation."""
    import torch
    from .release_d2_capture import hf_capture
    device=str(device)
    cuda=device=="cuda:0"
    demand(device=="cpu" or (cuda and callable(check_authorization)),"offload requires an isolated lease")
    check=check_authorization if cuda else (lambda:None)
    check()
    verify_model(checkpoint,manifest,sha256)
    contract=_contract(case,manifest,gpu_budget_bytes,device)
    cls,source=_sources(manifest,device)
    check()
    model,loading=cls.from_pretrained(checkpoint,local_files_only=True,use_safetensors=True,
        torch_dtype=torch.bfloat16,attn_implementation="sdpa",low_cpu_mem_usage=True,output_loading_info=True)
    model.eval()
    demand(not any(loading.values()) and type(model) is cls and model.config._attn_implementation=="sdpa"
           and (model.get_input_embeddings().weight is model.get_output_embeddings().weight)
           ==manifest["geometry"]["tied"],"incomplete offloaded HF model or changed weight tie")
    check()
    model=prepare(model,OFFLOAD,device)
    measured={}
    for name,tensor in backing_weights(model):
        demand(name not in measured and tensor.is_contiguous(),"duplicate or non-contiguous CPU backing weight")
        data=tensor.detach().view(torch.uint8).numpy()
        measured[name]=_hash(memoryview(data).cast("B")).hexdigest()
    demand(measured==contract["backing"],"actual Accelerate backing weights differ from approved tensors")
    check()
    g=manifest["geometry"]
    calls=0
    lengths=[len(r["prompt_ids"])+step for r in case["requests"]
             for step in range(1+len(r["forced_ids"]))]*2
    target=torch.device(device)

    def check_step(module, inputs):
        check()

    def validate_cache(module, inputs, kw, outputs):
        nonlocal calls
        check()
        past=outputs.past_key_values
        shape=(1,g["kv_heads"],lengths[calls],g["head_dim"])
        demand(past is not None and len(past)==g["layers"] and
               all(len(pair)==2 and all(t.device==target and t.dtype==torch.bfloat16 and
                   tuple(t.shape)==shape for t in pair) for pair in past),
               "unverified HF KV cache shape, precision or execution device")
        calls+=1
        if cuda:
            demand(torch.cuda.max_memory_reserved(target)<=gpu_budget_bytes,
                   "offload exceeded the approved device budget")

    with observe(model,OFFLOAD,device) as placement, \
            model.register_forward_pre_hook(check_step), \
            model.register_forward_hook(validate_cache,with_kwargs=True):
        raw=hf_capture(model,case,device,cuda=cuda,offloaded=True)
    check()
    del model
    measured_contract=dict(contract,placement=placement,cache_checked_calls=calls,backing=measured)
    demand(digest(measured_contract)==digest(contract),"missing HF offload owner or cache check")
    verify_model(checkpoint,manifest,sha256)
    proof=_proof(raw,case,manifest,sha256,device,source)
    proof.update(offload=measured_contract)
    check()
    return raw,proof
