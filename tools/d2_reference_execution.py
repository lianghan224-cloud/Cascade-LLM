"""Independent HF reference placement. Never infers numerical qualification from placement."""
from collections import Counter
from contextlib import ExitStack, contextmanager
from unittest.mock import patch

from .release_d2_evidence import demand

RESIDENT = "resident"
OFFLOAD = "cpu_weight_offload"
MODES = (RESIDENT, OFFLOAD)

def prepare(model, mode, target):
    import torch
    target = torch.device(target)
    demand(mode in MODES and not model.training, "unknown reference placement or model in training mode")
    params = list(model.parameters())
    demand(params and all(p.dtype == torch.bfloat16 for p in params), "expected BF16 reference weights")
    if mode == RESIDENT:
        demand(all(p.device == target for p in params), "resident HF wrong device")
    else:
        from accelerate import cpu_offload
        demand(all(p.device.type == "cpu" for p in params), "HF offload expects CPU source weights")
        cpu_offload(model, execution_device=target, offload_buffers=False)
        demand(all(p.device.type == "meta" for p in model.parameters()), "offload retained materialized weights")
    return model

@contextmanager
def observe(model, mode, target):
    """Wrap the actual forward AFTER each Accelerate onload, before eviction."""
    import torch
    target = torch.device(target)
    calls = Counter()
    owners = {}
    with ExitStack() as stack:
        for name, module in model.named_modules():
            direct = list(module.named_parameters(recurse=False))
            if not direct:
                continue
            owners[name] = sum(p.numel() for _,p in direct)
            method = "_old_forward" if mode == OFFLOAD else "forward"
            real = getattr(module, method, None)
            demand(callable(real), "missing actual HF owner execution hook: " + name)
            def traced(*args, _fn=real, _mod=module, _name=name, **kw):
                params=list(_mod.parameters(recurse=False))
                demand(params and all(p.device==target and p.dtype==torch.bfloat16 for p in params),
                       "HF parameter execution device/precision differs from reference target")
                calls[_name] += 1
                return _fn(*args, **kw)
            stack.enter_context(patch.object(module,method,new=traced))
        receipt={"mode":mode,"execution_device":str(target),"owners":owners}
        yield receipt
    demand(owners and set(owners)==set(calls), "unobserved reference parameter owner")
    idle = "meta" if mode==OFFLOAD else target.type
    demand(all(p.device.type==idle for p in model.parameters()),"HF end placement changed")
    receipt.update(calls=dict(calls),idle_parameter_device=idle)

def verify_reference(receipt, *, expected_mode, ident):
    import hashlib, json
    demand(isinstance(receipt,dict) and receipt.get("mode")==expected_mode and expected_mode in MODES,
           "reference placement mismatch")
    demand(receipt.get("execution_device")=="cuda:0" and receipt.get("card")==ident["device"]
           and receipt.get("idle_parameter_device")==("meta" if expected_mode==OFFLOAD else "cuda"),
           "reference execution/physical device mismatch")
    demand(receipt.get("checkpoint_fingerprint")==fingerprint(ident["checkpoint"])
           and receipt.get("transformers")==ident["transformers"] and receipt.get("torch")==ident["device"]["torch"],
           "reference weights/environment mismatch")
    owners,calls=receipt.get("owners"),receipt.get("calls")
    demand(isinstance(owners,dict) and owners and isinstance(calls,dict) and owners.keys()==calls.keys()
           and all(type(x) is int and x>0 for x in [*owners.values(),*calls.values()]),
           "missing reference owner/concrete calls")
    demand(expected_mode!=OFFLOAD or isinstance(receipt.get("accelerate"),str) and receipt["accelerate"],
           "missing reference offload runtime")
    return receipt

def fingerprint(inventory):
    import hashlib,json
    return hashlib.sha256(json.dumps(inventory,sort_keys=True,separators=(",",":")).encode()).hexdigest()

def compare_reference_rows(case, left, right, *, layers, vocab, require_cuda):
    """Compare independent official HF forward outputs, not aggregate summaries."""
    import torch
    from .release_d2_evidence import case_check
    requests=case_check(case,vocab)
    demand(left["producer"]==right["producer"]=="transformers.independent.cache" and
           left["hf_source"]==right["hf_source"] and left["class"]==right["class"],"different HF model code")
    counts={}
    for arm in ("teacher","free"):
        counts[arm]=0
        demand(set(left[arm])==set(right[arm])=={r["id"] for r in requests},"HF calibration owners")
        for req in requests:
            a,b=left[arm][req["id"]],right[arm][req["id"]]
            p,f=req["prompt_ids"],req["forced_ids"]; n=len(p)+len(f)
            for seq in (a,b):
                logits=seq["logits"]
                demand(logits.shape==(n,vocab) and logits.dtype==torch.float32 and torch.isfinite(logits).all().item(),
                       "missing/nonfinite full-vocabulary calibration rows")
                demand(seq["positions"]==list(range(n)) and len(seq["tokens"])==len(f)+1 and
                       seq["inputs"]==p+(f if arm=="teacher" else seq["tokens"][:-1]),"HF calibration trajectory")
                demand(seq["tokens"]==logits[len(p)-1:].argmax(-1).tolist(),"HF calibration greedy differs")
                if require_cuda:
                    ops=[{"layer":i,"ops":{"aten::_scaled_dot_product_flash_attention":1}} for i in range(layers)]
                    demand(seq["ops"]==[ops]*(1+len(f)),"missing actual HF CUDA Attention operators/layers")
            demand(a["tokens"]==b["tokens"] and torch.equal(a["logits"],b["logits"]),"offload calibration changed actual outputs")
            counts[arm]+=n
    return counts
