"""Conservative domain of Cascade's pinned, direct-page vLLM FA2 adapter; not qualification."""
from dataclasses import dataclass
import torch
from ...kv.errors import KVUnsupportedError
from ...attention_target import AttentionTarget

INT32=(1<<31)-1
# Pinned third-party operator build; NOT the generic paged physical domain.
DIRECT_FA2_TARGET=AttentionTarget("sm86")
SM=DIRECT_FA2_TARGET.capability
VLLM="0.10.1"
TORCH_CUDA={"2.7.1+cu126":"12.6","2.7.1+cu128":"12.8"}
OP="_vllm_fa2_C::varlen_fwd"
# Upstream vLLM 0.10.1 / flash-attention 57b4e68, flash_api_torch_lib.cpp:99-105.
_SCHEMA=(OP+"(Tensor! q, Tensor k, Tensor v, Tensor!? out, Tensor cu_seqlens_q, "
         "Tensor cu_seqlens_k, Tensor? seqused_k, Tensor? leftpad_k, Tensor? block_table, Tensor? alibi_slopes, "
         "int max_seqlen_q, int max_seqlen_k, float p_dropout, float softmax_scale, bool zero_tensors, "
         "bool is_causal, int window_size_left, int window_size_right, float softcap, bool return_softmax, Generator? gen) -> Tensor[]")

def bound(condition, message):
    if not condition: raise KVUnsupportedError(message)

def verify_build(vllm,torch_build,cuda_build):
    bound(vllm==VLLM and torch_build in TORCH_CUDA and TORCH_CUDA[torch_build]==cuda_build,
          "unrecognized vLLM/Torch/CUDA build for direct paged FA2")

def verify_operator(op):
    # Do not load/retry a different implementation when a local wheel is incompatible.
    bound(callable(op) and str(getattr(op,"_schema",""))==str(torch._C.parse_schema(_SCHEMA))
          and torch._C._dispatch_has_kernel_for_dispatch_key(OP,"CUDA"),"unrecognized direct paged FA2 registered CUDA operator/schema")
    return op

@dataclass(frozen=True)
class Flash2PagedResearchPlan:
    device_index:int
    geometry:tuple
    page_size:int
    max_batch_requests:int
    max_visible_length:int
    max_query_tokens:int
    workspace_bytes:int

    def __post_init__(self):
        bound(type(self) is Flash2PagedResearchPlan and type(self.device_index) is int and self.device_index>=0,
              "actual ordinal required")
        bound(type(self.geometry) is tuple and len(self.geometry)==3 and
              all(type(i) is int and 0<i<=INT32 for i in (*self.geometry,self.page_size,self.max_batch_requests,
                  self.max_visible_length,self.max_query_tokens)) and type(self.workspace_bytes) is int
              and 0<self.workspace_bytes<1<<63,"invalid bounded FA2 dimensions")
        h,k,d=self.geometry
        bound(k<=h and h%k==0 and d%8==0 and d<=256 and self.page_size%16==0,
              "FA2 requires divisible GQA, 8-aligned head size <=256, and 16-aligned pages")
        n,q,s=self.max_batch_requests,self.max_query_tokens,self.max_visible_length
        bound(q<=s and s<=INT32-128 and n*q*h*d<=INT32 and self.page_size*k*d<=INT32,
              "query/context bounds exceed conservative index domain")
        bound(self.workspace_bound(n,q,s)<=self.workspace_bytes,"insufficient bounded direct FA2 workspace")

    def workspace_bound(self,n,q,s):
        h,k,d=self.geometry
        rounded=((d+31)//32)*32 if d<=192 else 256
        # One in-order current stream, one request per call: returned batch output plus a single live
        # row's LSE/reshape/split temporaries. Does not measure allocator, library context or driver.
        out=2*n*q*h*d
        split=(128*h*(1+rounded)*4+4*h*d) if h!=k else 0
        per_row=max(split,4*q*h)+4*q*h+4*((s+self.page_size-1)//self.page_size)+128
        return out+per_row

    def registry(self):
        """Build a private explicit provider bundle only within the real KV writer domain."""
        from .dispatcher import PagedAttentionRegistry
        from .flash2_bf16 import Flash2PagedBF16Research
        from ...kv.kernel_backend import TorchPagedKVKernelBackend
        from ...providers.base import PagedProviderBundle
        kv=TorchPagedKVKernelBackend()
        cap=kv.capability()
        bound(self.page_size in cap.page_sizes and "bf16" in cap.dtypes and DIRECT_FA2_TARGET.sm in cap.architectures
              and (not cap.head_dims or self.geometry[-1] in cap.head_dims) and cap.supports_append,
              "direct FA2 plan exceeds paired KV writer compatibility")
        reg=PagedAttentionRegistry();att=Flash2PagedBF16Research(self)
        reg.register(PagedProviderBundle(name=att.name,attention_backend=att,kv_kernel_backend=kv))
        return reg
