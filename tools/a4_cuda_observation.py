"""Explicit CUDA diagnostics only. Never import or call a fake numerical leaf here."""
from collections import Counter
from contextlib import nullcontext
from importlib.metadata import version

import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten

from tools.a4_operator_fixture import require
from layer_streaming.attention.paged.flash2_physical import OP as FA2
from layer_streaming.attention.paged.native_flash_sdpa_b2 import VARLEN_OP


def storage(x):
    return x.untyped_storage().data_ptr()


class PoolObserver(TorchDispatchMode):
    """Observe actual FA2 arguments and provenance of any tensor derived from its two live pools."""
    def __init__(self,pools):
        super().__init__()
        self.pools=tuple(pools)
        self.ptrs=tuple(storage(x) for x in pools)
        self.copies=[0,0]; self.materialized=[]; self.leaves=[]

    def __torch_dispatch__(self,func,types,args=(),kwargs=None):
        name=func._schema.name
        if name=="aten::copy_" and isinstance(args[0],torch.Tensor):
            for j,ptr in enumerate(self.ptrs):
                if storage(args[0])==ptr: self.copies[j]+=1
        inputs=[x for x in tree_flatten((args,kwargs))[0] if isinstance(x,torch.Tensor)]
        has_pool=any(storage(x) in self.ptrs for x in inputs)
        if name==FA2:
            q,k,v,out,cu,_,used,_,table=args[:9]
            for arg,original in zip((k,v),self.pools):
                view=original.transpose(1,2)
                require((arg.data_ptr(),arg.stride(),tuple(arg.shape))==
                        (view.data_ptr(),view.stride(),tuple(view.shape)),
                        "FA2 did not consume the original strided HND page pool")
            require(q.is_cuda and q.device==k.device==v.device==out.device
                    and table.ndim==2 and table.shape[0]==1 and cu.numel()==2 and used.numel()==1,
                    "wrong direct FA2 physical width/ABI")
            self.leaves.append((table,used,cu,str(func._schema)))
        result=func(*args,**(kwargs or {}))
        if has_pool and name!=FA2:
            new=[x for x in tree_flatten(result)[0] if isinstance(x,torch.Tensor)
                 and x.dtype==self.pools[0].dtype and x.ndim>0 and storage(x) not in self.ptrs]
            if new:
                self.materialized.append(name)
        return result


def kernel_evidence(profile):
    trace=profile.events()
    device=Counter(e.name for e in trace if e.device_type==torch.autograd.DeviceType.CUDA)
    require(bool(device),"CUPTI returned no physical CUDA event (cannot qualify)")
    return trace,device


def descendant_kernels(event):
    names=[k.name for k in event.kernels]
    for child in event.cpu_children:
        names.extend(descendant_kernels(child))
    return names


def capture(fn, observer=None):
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                           torch.profiler.ProfilerActivity.CUDA]) as prof:
        with (observer if observer is not None else nullcontext()):
            result=fn()
        torch.cuda.synchronize(0)
    trace,kernels=kernel_evidence(prof)
    return result,trace,kernels


class GPUWitness:
    def __init__(self,arm,scope):
        from tools.qualify_generic_decode import gpu_driver_id
        require(arm in ("native","fa2"),"not a CUDA arm")
        actual=torch.cuda.get_device_capability(0)
        require("sm%d%d"%actual==scope["target_sm"],"actual SM differs from frozen matrix")
        self.identity=dict(gpu_driver_id(),device=torch.cuda.get_device_name(0),
                           torch=torch.__version__,cuda_build=torch.version.cuda,sm=list(actual))
        self.arm=arm
        if arm=="fa2":
            from layer_streaming.attention.paged.flash2_bf16 import flash2_kernel
            op=flash2_kernel().keywords["op"]
            self.identity["vllm"]=version("vllm")
        else:
            from layer_streaming.attention.paged.native_flash_sdpa_b2 import native_varlen_flash_op
            op=native_varlen_flash_op()
        self.identity["leaf_schema"]=str(op._schema)
        self.identity["cuda_dispatch"]=bool(torch._C._dispatch_has_kernel_for_dispatch_key(
            FA2 if arm=="fa2" else VARLEN_OP,"CUDA"))
        require(self.identity["cuda_dispatch"],"missing CUDA dispatch")
        self.start_alloc=torch.cuda.memory_allocated(0);self.start_reserved=torch.cuda.memory_reserved(0)
        torch.cuda.reset_peak_memory_stats(0)
        self.prior_peak_alloc=self.start_alloc; self.prior_peak_reserved=self.start_reserved
        self.writer=None; self.stages=[]

    def sample_writer(self,kv,fn):
        pools=kv.store.layer_view(0)
        obs=PoolObserver(pools) if self.arm=="fa2" else None
        _,events,kernels=capture(fn,obs)
        if self.arm=="fa2":
            require(kv.kv_kernel_backend.name=="torch_paged_kv" and obs.copies==[1,1],
                    "not exactly one observed in-pool K and V write")
            device_copy=[e for e in events if e.name=="aten::copy_" and descendant_kernels(e)]
            require(bool(device_copy),"no physical CUDA copy attributed to writer probe")
        else:
            require(kv.kv_kernel_backend.name=="generic_cuda_kv_kernel" and
                    any("append_kv_u16" in key for key in kernels),
                    "paired CUDA writer missing actual append_kv_u16 launch")
        self.writer={"provider":kv.kv_kernel_backend.name,"probe_tokens":1,"CUDA":dict(kernels),
                     "physical_pool_writes":obs.copies if obs else None,
                     "other_appends":"payload checked by physical readback, not individually profiled"}

    def observe(self,kv,phase,fn,tables,qlens,stops):
        obs=PoolObserver(kv.store.layer_view(0)) if self.arm=="fa2" else None
        # Isolate per-call process allocator high-water marks; keep maxima from all earlier intervals.
        torch.cuda.synchronize(0)
        self.prior_peak_alloc=max(self.prior_peak_alloc,torch.cuda.max_memory_allocated(0))
        self.prior_peak_reserved=max(self.prior_peak_reserved,torch.cuda.max_memory_reserved(0))
        before_alloc=torch.cuda.memory_allocated(0); before_reserved=torch.cuda.memory_reserved(0)
        torch.cuda.reset_peak_memory_stats(0)
        result,events,kernels=capture(fn,obs)
        allocator={"allocated_at_entry":before_alloc,"reserved_at_entry":before_reserved,
                   "peak_allocated":torch.cuda.max_memory_allocated(0),"peak_reserved":torch.cuda.max_memory_reserved(0),
                   "incremental_peak_allocated":torch.cuda.max_memory_allocated(0)-before_alloc,
                   "scope":"entire runtime call with output, profiler and metadata; not scratch alone"}
        operator=FA2 if self.arm=="fa2" else VARLEN_OP if phase=="decode" else "aten::scaled_dot_product_attention"
        host=[e for e in events if e.name==operator]
        count=len(stops) if self.arm=="fa2" or phase=="prefill" else 1
        require(len(host)==count and all(descendant_kernels(e) for e in host),
                f"{operator}: missing exact count or correlated CUDA kernel activity")
        metrics=result.provider_metrics
        if self.arm=="fa2":
            require(not obs.materialized and len(obs.leaves)==count and metrics.get("requestwise_calls")==count
                    and metrics.get("full_kv_workspace") is False,"FA2 materialized KV or wrong physical calls")
            for j,(tab,used,cu,schema) in enumerate(obs.leaves):
                require(tab.tolist()==[tables[j]] and used.tolist()==[stops[j]]
                        and cu.tolist()==[0,qlens[j]] and schema==self.identity["leaf_schema"],
                        "FA2 actual operator operands differ from runtime request")
        elif phase=="decode":
            require(metrics.get("attention_batch_size")==len(stops) and metrics.get("native_op")==operator
                    and metrics.get("attention_operator_calls")==1,"wrong actual packed Native width/operator")
        self.stages.append({"phase":phase,"operator":operator,"logical_request_count":len(stops),
            "physical_widths":[1]*count if count==len(stops) else [len(stops)],"operator_count":len(host),
            "correlated_cuda_kernels":[dict(Counter(descendant_kernels(e))) for e in host],
            "all_cuda_events":dict(kernels),"allocator":allocator,"materialized_pool_ops":obs.materialized if obs else None,
            "consumed_original_page_strides":True if obs else None})
        return result

    def finish(self):
        require(self.writer and len(self.stages)==2,"incomplete CUDA physical witnesses")
        return {"writer":self.writer,"stages":self.stages,"hardware":self.identity,
            "allocator":{"before_allocated":self.start_alloc,"before_reserved":self.start_reserved,
                "max_allocated":max(self.prior_peak_alloc,torch.cuda.max_memory_allocated(0)),
                "max_reserved":max(self.prior_peak_reserved,torch.cuda.max_memory_reserved(0)),
                "scope":"whole diagnostic case; process PyTorch allocator only, not board memory or kernel-only workspace"}}
