"""Optional SM86 paged BF16 kernels, using Cascade's validated dense page tables."""

from functools import lru_cache
from importlib.metadata import distribution, version

import torch

from ...kv.errors import KVUnsupportedError
from .abi import PagedAttentionOutput
from .base import PagedAttentionBackend
from .capability import PagedAttentionCapability
from .workspace import PagedWorkspaceEstimate


from .flash2_physical import (Flash2PagedResearchPlan, DIRECT_FA2_TARGET, INT32, SM, bound,
                              verify_build, verify_operator)
from .routing import classify_paged_workload


@lru_cache(maxsize=1)
def flash2_kernel():
    verify_build(version("vllm"), torch.__version__, torch.version.cuda)
    if torch.__version__ == "2.7.1+cu126":
        dist = distribution("vllm")
        for lib in ("_C", "vllm_flash_attn/_vllm_fa2_C"):
            torch.ops.load_library(str(dist.locate_file(f"vllm/{lib}.abi3.so")))
    else:
        # Install the pinned vLLM binding; never choose FA3 or another operator.
        from vllm.vllm_flash_attn import _vllm_fa2_C  # noqa: F401
    op=verify_operator(torch.ops._vllm_fa2_C.varlen_fwd.default)
    from functools import partial
    return partial(_paged_varlen, op=op)


def _paged_varlen(*, op, q, k, v, out, cu_seqlens_q, max_seqlen_q, seqused_k,
                  max_seqlen_k, causal, block_table, fa_version, softmax_scale, window_size):
    if fa_version != 2 or not causal or window_size != (-1, -1):
        raise KVUnsupportedError("expected full causal FlashAttention2")
    op(
        q, k, v, out, cu_seqlens_q, torch.zeros_like(cu_seqlens_q), seqused_k,
        None, block_table, None, max_seqlen_q, max_seqlen_k, 0.0, softmax_scale,
        False, True, -1, -1, 0.0, False, None)


def dense_ranges(request, *, expected_geometry=(32, 8, 128), page_size=16, max_batch=16, max_query=512, max_visible=16384):
    """Accept only dense, contiguous logical pages and a strictly causal suffix."""
    batch = request.batch_view
    if request.value_pool_view.dtype != torch.bfloat16:
        raise KVUnsupportedError("expected BF16 values")
    for vector in (request.flat_block_table, request.block_table_indptr,
                   request.logical_block_ids, request.page_valid_tokens,
                   batch.sequence_lengths, batch.query_lengths, batch.query_indptr,
                   request.query_positions):
        if vector.ndim != 1 or vector.dtype not in (torch.int32, torch.int64):
            raise KVUnsupportedError("expected integer page and token vectors")
    if request.causal is not True or request.return_logsumexp is not False or request.selected_pages.exact is not True:
        raise KVUnsupportedError("FlashAttention2 requires exact dense causal attention")
    if request.selected_pages.selection_name != "dense":
        raise KVUnsupportedError("sparse selection is not supported")
    if request.query.dtype != torch.bfloat16 or request.key_pool_view.dtype != torch.bfloat16:
        raise KVUnsupportedError("expected BF16 query and KV")
    geometry = (request.num_query_heads, request.num_kv_heads, request.head_dim)
    if geometry != expected_geometry:
        kind = "MHA" if expected_geometry[0] == expected_geometry[1] else "GQA"
        raise KVUnsupportedError("unsupported {} geometry".format(kind))
    if request.page_size != page_size or type(batch.batch_size) is not int or not 1 <= batch.batch_size <= max_batch:
        raise KVUnsupportedError("invalid block size or batch size")
    for actual, expected in (
        (request.flat_block_table, batch.flat_block_table),
        (request.block_table_indptr, batch.block_table_indptr),
        (request.logical_block_ids, batch.flat_logical_block_ids),
        (request.page_valid_tokens, batch.flat_page_valid_tokens),
    ):
        if not torch.equal(actual, expected):
            raise KVUnsupportedError("selected page mapping does not match dense batch")
    lengths = batch.host_sequence_lengths or tuple(batch.sequence_lengths.tolist())
    queries = batch.host_query_lengths or tuple(batch.query_lengths.tolist())
    if tuple(batch.sequence_lengths.tolist()) != lengths or tuple(batch.query_lengths.tolist()) != queries:
        raise KVUnsupportedError("lengths do not match host metadata")
    boundaries, qbound = batch.block_table_indptr.tolist(), batch.query_indptr.tolist()
    physical = request.flat_block_table.tolist()
    logical = request.logical_block_ids.tolist()
    valid = request.page_valid_tokens.tolist()
    positions = request.query_positions.tolist()
    if not (len(lengths) == len(queries) == batch.batch_size
            and len(boundaries) == len(qbound) == batch.batch_size + 1
            and len(logical) == len(valid) == len(physical)
            and len(positions) == request.query.shape[0]):
        raise KVUnsupportedError("incomplete or oversized batch metadata")
    if (boundaries[0] != 0 or boundaries[-1] != len(physical) or qbound[0] != 0
            or qbound[-1] != request.query.shape[0]
            or any(p < 0 or p >= request.key_pool_view.shape[0] for p in physical)):
        raise KVUnsupportedError("page table outside KV pool")
    rows = []
    for index, (n, q) in enumerate(zip(lengths, queries)):
        left, right = boundaries[index:index + 2]
        start, end = qbound[index:index + 2]
        count = (n + page_size - 1) // page_size
        if not (1 <= q <= min(n, max_query) and n <= max_visible and right - left == count
                and end - start == q and logical[left:right] == list(range(count))
                and valid[left:right] == [page_size] * (count - 1) + [n - page_size * (count - 1)]
                and positions[start:end] == list(range(n - q, n))):
            raise KVUnsupportedError("non-dense table, invalid causal positions or unsupported length")
        rows.append((start, end, left, right, n))
    return rows


class Flash2PagedBF16(PagedAttentionBackend):
    """Execute one independent attention shape per sequence on existing paged KV."""

    name = "flash2_paged_bf16"
    # Bound includes one FP32 split accumulation tile per split, LSE, page metadata
    # and output for one active sequence. Keep the budget independent of context.
    scratch_limit = 256 * 1024 ** 2

    def capability(self):
        return PagedAttentionCapability(
            provider_name=self.name, provider_version="1", provider_abi=1,
            architectures=(DIRECT_FA2_TARGET.sm,), dtypes=("bf16",), page_sizes=(16,), head_dims=(128,),
            supports_mha=False, supports_gqa=True, supports_mqa=False,
            supports_decode=True, supports_prefill=True, supports_ragged_batch=True,
            supports_partial_tail=True, supports_cuda_graph=False,
            numerical_contract_version=1, requires_full_kv_workspace=False,
            requires_full_score_matrix=False, qualification_status="experimental")

    # An immutable historical admission envelope, NOT the mathematical FA2 limit.
    plan = Flash2PagedResearchPlan(0,(32,8,128),16,16,16384,512,scratch_limit)

    def _check_dimensions(self,n,s,q,geometry,page_size):
        plan=self.plan
        bound(all(type(x) is int for x in (n,s,q,*geometry,page_size))
              and 1<=n<=plan.max_batch_requests and 1<=q<=min(s,plan.max_query_tokens)
              and s<=plan.max_visible_length and tuple(geometry)==plan.geometry and page_size==plan.page_size,
              "outside declared direct FA2 batch/context/query/geometry domain")
        bound(plan.workspace_bound(n,q,s)<=plan.workspace_bytes,"insufficient direct FA2 workspace")

    def estimate_workspace_shape(self, shape):
        self.validate_shape(shape)
        q=getattr(shape,"max_query_length",None)
        self._check_dimensions(shape.batch_size, shape.max_sequence_length,
                              min(shape.max_sequence_length,self.plan.max_query_tokens) if q is None else q,
                              (shape.num_query_heads,shape.num_kv_heads,shape.head_dim),shape.page_size)
        bound(shape.dtype_bytes==2 and shape.dtype=="bf16","BF16 paged FA2 requires 2-byte elements")
        return PagedWorkspaceEstimate(self.plan.workspace_bytes,self.name,False,False,False)

    def prepare_rows(self,request,phase=None):
        plan=self.plan; batch=request.batch_view
        kind=classify_paged_workload(batch,phase=phase)
        bound(phase is None or phase==kind.backend_method,"paged FA2 phase does not match host work item")
        rows=dense_ranges(request,expected_geometry=plan.geometry,page_size=plan.page_size,
                          max_batch=plan.max_batch_requests,max_query=plan.max_query_tokens,max_visible=plan.max_visible_length)
        if phase=="decode":
            bound(all(end-start==1 and n>1 for start,end,_,_,n in rows),"Decode cannot include an initial Prefill row")
        h,k,d=plan.geometry; p=plan.page_size
        q,key,val=request.query,request.key_pool_view,request.value_pool_view
        self._check_dimensions(len(rows),max(r[4] for r in rows),max(r[1]-r[0] for r in rows),
                               (request.num_query_heads,request.num_kv_heads,request.head_dim),request.page_size)
        bound(q.ndim==3 and tuple(q.shape[1:])==(h,d) and key.ndim==4 and tuple(key.shape[1:])==(k,p,d)
              and key.shape==val.shape and q.device==key.device==val.device,"invalid or mixed-device Q/K/V geometry")
        for tensor in (key,val):
            st=tensor.stride()
            bound(tensor.data_ptr()%16==0 and st[0]%8==0 and st[1:]==(p*d,d,1) and st[0]>=k*p*d
                  and (tensor.shape[0]-1)*st[0]+k*p*d<=INT32,
                  "expected nonoverlapping HND layer page view within index bound")
        st=q.stride()
        bound(q.data_ptr()%16==0 and st[2]==1 and st[1]%8==st[0]%8==0
              and st[1]>=d and st[0]>=(h-1)*st[1]+d
              and (q.shape[0]-1)*st[0]+(h-1)*st[1]+d<=INT32, "unsupported query layout or span")
        bound(getattr(request,"kv_dtype",None)=="bf16" and getattr(request,"output_dtype",None)=="bf16"
              and type(request.softmax_scale) in (int,float) and 0<request.softmax_scale<=torch.finfo(torch.float32).max,"invalid attention dtype/scale")
        ids=request.flat_block_table.tolist()
        bound(all(len(set(ids[left:right]))==right-left for _,_,left,right,_ in rows),"duplicate page in logical request")
        return rows

    def estimate_workspace(self, request):
        self.prepare_rows(request)
        return PagedWorkspaceEstimate(self.plan.workspace_bytes,self.name,False,False,False)

    def _check_device(self,device):
        bound(device.type=="cuda" and device.index is not None,"direct paged FA2 requires a concrete CUDA device")
        bound(torch.cuda.get_device_capability(device)==SM,"unrecognized architecture for direct paged FA2")

    def _execute(self, request, phase):
        request.validate()
        self._check_device(request.query.device)
        rows=self.prepare_rows(request,phase)
        kernel=flash2_kernel()
        output=self._launch_rows(request,rows,kernel)
        return PagedAttentionOutput(output,None,dict(provider=self.name,phase=phase,workspace_bytes=self.plan.workspace_bytes,
            full_kv_workspace=False,full_score_matrix=False,requestwise_calls=len(rows),
            scheduled_request_count=len(rows),attention_batch_size=1,attention_operator_calls=len(rows),
            gathers_full_visible_kv=False))

    def _launch_rows(self,request,rows,kernel):
        output = torch.empty_like(request.query,memory_format=torch.contiguous_format)
        # Only transpose the two page dimensions. The backend consumes strides
        # directly; there is no full KV gather and no per-request copy of the pool.
        key = request.key_pool_view.transpose(1, 2)
        value = request.value_pool_view.transpose(1, 2)
        for i, (start, end, left, right, n) in enumerate(rows):
            table = request.flat_block_table[left:right].to(torch.int32).contiguous().reshape(1, -1)
            ptr = request.query_indptr[i:i + 2].to(torch.int32) - start
            used = request.sequence_lengths[i:i + 1].to(torch.int32)
            kernel(q=request.query[start:end], k=key, v=value, out=output[start:end],
                   cu_seqlens_q=ptr, max_seqlen_q=end - start, seqused_k=used,
                   max_seqlen_k=n, causal=True, block_table=table, fa_version=2,
                   softmax_scale=float(request.softmax_scale), window_size=(-1, -1))
            # Without explicit release Python still holds this row while allocating
            # the next cast; same-stream device reuse needs no extra barrier.
            del table,ptr,used
        return output

    def prefill(self, request):
        return self._execute(request, "prefill")

    def decode(self, request):
        return self._execute(request, "decode")


class Flash2PagedBF16Research(Flash2PagedBF16):
    """Explicit provider construction only. Physical feasibility is not model/GPU numerical qualification."""
    name="flash2_paged_bf16_physical_research"

    def __init__(self,plan):
        bound(type(plan) is Flash2PagedResearchPlan,"explicit frozen FA2 research plan required")
        self._research_plan=plan

    @property
    def plan(self):
        return self._research_plan

    def _check_device(self,device):
        bound(device.type=="cuda" and device.index==self.plan.device_index,"wrong bound research CUDA ordinal")
        super()._check_device(device)

    def capability(self):
        from dataclasses import replace
        h,k,d=self.plan.geometry
        return replace(super().capability(),page_sizes=(self.plan.page_size,),head_dims=(d,),
                       supports_mha=h==k,supports_mqa=h>k==1,supports_gqa=h>k>1,
                       supports_ragged_batch=self.plan.max_batch_requests>1)
    @property
    def admission(self):
        """Bind physical research limits at the runtime boundary, not only launch."""
        return self

    def validate_runtime(self, runtime, allow_reference=False):
        from ...kv_policy import KVStoragePolicy, KVAccuracy, KVSelectionPolicy, KVReusePolicy
        plan=self.plan
        policy=runtime.policy
        bound(policy.attention_backend==self.name
              and runtime.dispatcher.prefill_provider_name==self.name
              and runtime.dispatcher.attention_backend is self and not allow_reference
              and policy.storage==KVStoragePolicy.GPU and policy.accuracy==KVAccuracy.EXACT
              and policy.selection==KVSelectionPolicy.DENSE and policy.reuse==KVReusePolicy.REQUEST_ONLY
              and runtime.dtype==torch.bfloat16
              and (runtime.num_query_heads,runtime.num_kv_heads,runtime.head_dim)==plan.geometry
              and runtime.page_size==plan.page_size,
              "direct FA2 research requires exact bound runtime and explicit same provider phases")
        self._check_device(runtime.device)
        # Verify the real registered operator before allocating a physical pool.
        flash2_kernel()

    def validate_page_capacity(self,count,reserved):
        from .flash2_physical import INT32
        k,d=self.plan.geometry[1:]
        bound(type(count) is int and type(reserved) is int and 0<=reserved<count
              and count*k*self.plan.page_size*d<=INT32,
              "direct FA2 physical page pool exceeds index/span bound")

    def validate_request_length(self,length):
        bound(type(length) is int and 1<=length<=self.plan.max_visible_length,
              "direct FA2 request reserve exceeds explicit context")

    def admit_append(self,requests,query_lengths):
        plan=self.plan
        n=len(requests)
        bound(1<=n<=plan.max_batch_requests and len(query_lengths)==n
              and len({r.request_id for r in requests})==n,
              "direct FA2 append width or owner invalid")
        for state,q in zip(requests,query_lengths):
            pending=state.pending_append
            start=state.sequence_length if pending is None else pending.start
            bound(type(q) is int and 1<=q<=plan.max_query_tokens
                  and type(start) is int and start>=0
                  and (pending is None or pending.token_count==q)
                  and start+q<=plan.max_visible_length,
                  "direct FA2 append exceeds query/context bound")

    def admit_stream(self,device):
        self._check_device(device)
        with torch.cuda.device(device):
            bound(not torch.cuda.is_current_stream_capturing(),
                  "direct FA2 CUDA Graph capture not supported")

    def admit_attention(self,batch,query,device,causal,return_logsumexp,workload,page_count):
        plan=self.plan
        n=batch.batch_size
        q,s=batch.host_query_lengths,batch.host_sequence_lengths
        bound(type(n) is int and 1<=n<=plan.max_batch_requests
              and type(q) is tuple and type(s) is tuple and len(q)==len(s)==n
              and all(type(x) is int and x>0 for x in (*q,*s))
              and all(x<=y for x,y in zip(q,s))
              and causal is True and return_logsumexp is False
              and workload in self.workload_kinds
              and (workload!="decode" or (q==(1,)*n and min(s)>=2))
              and query.shape==(sum(q),plan.geometry[0],plan.geometry[2])
              and query.dtype==torch.bfloat16 and query.device==device,
              "direct FA2 invalid owner, workload, or query before selection")
        self.validate_page_capacity(page_count,0)
        self._check_dimensions(n,max(s),max(q),plan.geometry,plan.page_size)
