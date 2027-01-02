"""Validate CPU physical operands; the direct FA2 numerical leaf is explicitly a test substitute."""
import torch

from layer_streaming.attention.paged.flash2_physical import Flash2PagedResearchPlan
from layer_streaming.attention.paged.flash2_bf16 import Flash2PagedBF16Research
from layer_streaming.attention.paged.reference import GatherSDPAPrefillBackend
from tools.a4_operator_fixture import check_native_pack, require


def physical_inputs(req,rows,stops,gold,scope,scheduled):
    lm=scope["limits"]; h,k,d=scope["geometry"]
    require(req.query.device.type=="cpu","CPU-only operand check")
    out={}
    if scheduled=="prefill":
        g=GatherSDPAPrefillBackend()
        prepared=g.prepare_budgeted_ragged_prefill(req, g.estimate_ragged_prefill_bound(
            len(rows),max(stops),max(req.batch_view.host_query_lengths),
            sum(req.batch_view.host_query_lengths),h,k,d,2))
        actual=prepared().output.double()
        torch.testing.assert_close(actual,gold,rtol=.05,atol=.05)
        out["actual_cpu_gather_sdpa_max_abs"]=float((actual-gold).abs().max())
    else:
        out["cpu_native_packed_bytes"]=check_native_pack(req,rows,stops,scope["decode_workspace_bytes"])
    # Independent of the dense logical oracle: gather physical HND table sent to the substituted leaf,
    # then apply the absolute-position causal mask via a single FP32 SDPA per actual row.
    plan=Flash2PagedResearchPlan(0,(h,k,d),lm["page_size"],lm["max_batch_requests"],
                                 scope["max_context"],lm["prefill_chunk_tokens"],scope["decode_workspace_bytes"])
    backend=Flash2PagedBF16Research(plan); physical=backend.prepare_rows(req,scheduled)
    calls=[]
    def cpu_leaf(**args):
        q,keys,vals,tab,used=(args[t] for t in ("q","k","v","block_table","seqused_k"))
        require(tab.shape[0]==1 and keys.data_ptr()==req.key_pool_view.data_ptr()
                and vals.data_ptr()==req.value_pool_view.data_ptr(),
                "direct physical ABI did not retain original pool")
        s=int(used[0]);l=q.shape[0]
        require(args["cu_seqlens_q"].tolist()==[0,l] and s==args["max_seqlen_k"]
                and args["causal"] and args["fa_version"]==2,"invalid direct row ABI")
        ids=tab.flatten().long()
        def logical(t):
            return t.index_select(0,ids).reshape(-1,k,d)[:s].repeat_interleave(h//k,1).transpose(0,1)
        mask=torch.arange(s)[None,:] <= torch.arange(s-l,s)[:,None]
        answer=torch.nn.functional.scaled_dot_product_attention(q.transpose(0,1).float(),
            logical(keys).float(),logical(vals).float(),attn_mask=mask,scale=args["softmax_scale"])
        args["out"].copy_(answer.transpose(0,1)); calls.append(ids.tolist())
    actual=backend._launch_rows(req,physical,cpu_leaf).double()
    torch.testing.assert_close(actual,gold,rtol=.05,atol=.05)
    return dict(out,cpu_fa2_substituted_leaf_max_abs=float((actual-gold).abs().max()),cpu_fa2_tables=calls)
