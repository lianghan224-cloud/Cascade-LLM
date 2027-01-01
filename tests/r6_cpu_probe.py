"""Tiny BF16 identity probe. This has no CUDA kernel, HF or performance claim."""
from contextlib import contextmanager
import json
from unittest.mock import patch

import torch
from tools.practical_score import aggregate, measure
from . import test_r6_projection as ref


def probe():
    result=dict(scope="CPU_TINY_BF16_VS_D",qualification=False,seed=619,
                rotary="cpu_rotary + real CPU pages",head="selected RMS + torch Linear",
                models={})
    torch.set_num_threads(1)
    with torch.inference_mode():
        for cls in (ref.Llama31DecodeExecutor,ref.Qwen3DecodeExecutor):
            torch.random.default_generator.manual_seed(result["seed"])
            cfg,weights=ref.model(cls)
            check=ref.TinyProjectionIntegration()
            capture=ref.capture_gemm_shapes
            output=result["models"][cls.__name__]={}
            @contextmanager
            def observed(sink):
                def both(e):
                    if e["layer"] is not None:
                        projections.append((e["operation"],e["m"],e["n"],e["k"]))
                    sink(e)
                with capture(both):
                    yield
            for names in [(),*((k,) for k in ref.NAMES),("qkv","rope_kv"),("gate_up","silu_mul"),
                          ("residual_rms","final_head"),ref.NAMES]:
                projections=[]
                with patch.object(ref,"capture_gemm_shapes",observed):
                    logits=check.run_arm(cls,cfg,weights,names)[0]
                assert logits.size(0)==4
                if not names:
                    baseline=logits.clone()
                phases={}
                for name,part in (("prefill",slice(2)),("decode",slice(2,None))):
                    data=aggregate([measure(a,b) for a,b in zip(logits[part],baseline[part],strict=True)])
                    data["mean_kl_D_to_variant"]=data.pop("mean_kl_hf_to_cascade_nats")
                    phases[name]=data
                output["+".join(names) or "D"]=dict(phases=phases,projections=projections,
                    per_layer_step=len(projections)//6)
    return result


if __name__=="__main__":
    print(json.dumps(probe(),allow_nan=False))
