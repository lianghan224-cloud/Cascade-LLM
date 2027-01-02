"""Diagnostic-only physical page fixture; CPU evidence is never Native/FA2 qualification."""
from contextlib import nullcontext
from itertools import accumulate
import math

import torch

from layer_streaming.attention.paged import PagedAttentionInput, default_paged_registry
from layer_streaming.attention.paged.native_flash_sdpa_b2_pack import prepare_lookup_torch, pack_torch_operands
from layer_streaming.kv.runtime import PagedKVRuntime
from layer_streaming.kv_policy import KVPolicy


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def logical_inputs(n, geometry, seed):
    h, k, d = geometry
    g = torch.Generator(device="cpu").manual_seed(seed)
    q, key, value = (torch.randn(n, heads, d, generator=g).bfloat16()
                     for heads in (h, k, k))
    # A dominant *future* key next to the suffix makes causality observable even at 2K.
    q[:, :, 0] = 2 * math.sqrt(d)
    key[:, :, 0].clamp_(-.5, .5)
    for i in range(min(3, n)):
        key[n-1-i, :, 0] = 13-4*i
        value[n-1-i, :, 0] = (1 if i % 2 else -1) * (1+torch.arange(k).float())
    return q, key, value


def oracle(rows, starts, stops):
    """Only logical CPU tensors and absolute token positions. Never consult a page table."""
    answer = []
    for (q, k, v), start, stop in zip(rows, starts, stops):
        h, d = q.shape[1:]
        require(h % k.shape[1] == 0, "invalid GQA")
        group = h // k.shape[1]
        for t in range(start, stop):
            heads = []
            for z in range(h):
                logits = (k[:t+1,z//group].double() @ q[t,z].double()) / math.sqrt(d)
                p = logits.softmax(0)
                heads.append(p @ v[:t+1,z//group].double())
            answer.append(torch.stack(heads))
    return torch.stack(answer)


def physical_check(kv, states, rows, ends):
    pk, pv = kv.store.layer_view(0)
    ids = []
    for st, (_, k, v), n in zip(states, rows, ends):
        handles = st.block_table.handles
        pages = [x.page_id for x in handles]
        require(len(set(pages)) == len(pages) == (n+kv.page_size-1)//kv.page_size, "bad page count/alias")
        if len(pages)>1 and not ids:
            require(pages[0] >= pages[1]+2, "fragmentation/reordering was not exercised")
        require(not any(set(pages).intersection(x) for x in ids), "distinct owners share physical pages")
        ids.append(pages)
        for slab, src in ((pk,k),(pv,v)):
            valid = (n-1)%kv.page_size+1
            slab[pages[-1],:,valid:,:].fill_(float("nan"))
            # Read back the actual writer payload, including the invalid tail, without using Native pack.
            chunks = slab[pages].detach().cpu().transpose(1,2).reshape(-1,kv.num_kv_heads,kv.head_dim)
            require(torch.equal(chunks[:n],src[:n]), "paired writer logical payload mismatch")
            require(torch.isnan(chunks[n:]).all().item(), "nonempty invalid tail not poisoned")
    return ids


def check_native_pack(req, rows, ends, cap):
    geom = (req.num_query_heads,req.num_kv_heads,req.head_dim)
    lookup = prepare_lookup_torch(req, expected_device="cpu", host_abi_type=PagedAttentionInput,
        rows=len(rows), max_visible=max(ends), geometry=geom, page_size=req.page_size, workspace_bytes=cap)
    (_, k, v, cuq, cuk, mq, mk), stats = pack_torch_operands(req,lookup)
    require(cuq.tolist()==list(range(len(ends)+1)) and cuk.tolist()==list(accumulate((0,*ends)))
            and (mq,mk)==(1,max(ends)), "ragged packed Native offsets mismatch")
    for i,actual in ((1,k),(2,v)):
        expected=torch.cat([row[i][:s].repeat_interleave(geom[0]//geom[1],1) for row,s in zip(rows,ends)])
        require(torch.equal(actual,expected), "Native packed data differs from logical K/V")
    return stats["repeated_kv_payload_bytes"]


def run_case(scope, target, registry, names, gpu=None):
    h,k,d = geom = tuple(scope["geometry"])
    lm = scope["limits"]
    p, maxq = lm["page_size"], lm["prefill_chunk_tokens"]
    n = min(2,lm["max_batch_requests"])
    ends = [target] + ([min(5,target)] if n==2 else [])
    require(min(ends)>=2 and max(ends)<=scope["max_context"], "unsafe operator length")
    # Two one-token sentinels force page 2 first; release physical 0 after the first page.
    pages = sum((s+p-1)//p for s in ends)+2
    fixture_bytes=sum(ends)*2*(h+2*k)*d + pages*p*k*d*4
    require(fixture_bytes<=512<<20, "operator fixture exceeds its 512 MiB input/pool safety cap")
    name,prefill = names
    cpu = gpu is None
    device = torch.device("cpu" if cpu else "cuda:0")
    kv=PagedKVRuntime(1,h,k,d,pages,page_size=p,dtype=torch.bfloat16,device=device,
        policy=KVPolicy(dtype="bf16",page_size=p,attention_backend=name),provider_registry=registry,
        allow_reference=cpu,prefill_backend=prefill)
    events=[]
    class Sink:
        def record(self,event):
            events.append(dict(event)); return len(events)-1
        def transition(self,idx,status,error=None,unresolved_error=False):
            require(events[idx]["status"]=="submitted" and status=="completed" and error is None
                    and not unresolved_error,"unproved attention completion")
            events[idx]["status"]=status
    kv.enable_attention_route_events(Sink())
    try:
        rows=[logical_inputs(s,geom,7300+target+i) for i,s in enumerate(ends)]
        states=[kv.create_request(s,request_id=10+i) for i,s in enumerate(ends)]
        hold=[kv.create_request(1,request_id=100+i) for i in (0,1)]
        def append(state, row, a, b):
            for start in range(a,b,maxq):
                stop=min(start+maxq,b)
                kv.append((state,),0,row[1][start:stop].to(device),row[2][start:stop].to(device),(stop-start,))
        for i,st in enumerate(hold):
            append(st,rows[0],0,1)
        prefix=min(p,ends[0]-1)
        if gpu: gpu.sample_writer(kv,lambda:append(states[0],rows[0],0,1))
        else: append(states[0],rows[0],0,1)
        append(states[0],rows[0],1,prefix)
        for st,row,end in zip(states[1:],rows[1:],ends[1:]):
            append(st,row,0,end-1)
        kv.quiesce(); kv.release(hold[0])
        append(states[0],rows[0],prefix,ends[0]-1)

        record={"visible":target,"writer":kv.kv_kernel_backend.name,"stages":[]}
        for phase in ("prefill","decode"):
            if phase=="decode":
                for st,row,end in zip(states,rows,ends):
                    append(st,row,end-1,end)
            stops=[s-(phase=="prefill") for s in ends]
            # Always execute row 2 too. Select the largest <=4 suffix fitting the real token budget.
            lens=[1]*n
            if phase=="prefill":
                for i,s in enumerate(stops):
                    lens[i]=min(4,maxq,s,lm["max_batch_tokens"]-sum(lens)+1)
            starts=[e-q for e,q in zip(stops,lens)]
            positions=[tuple(range(a,b)) for a,b in zip(starts,stops)]
            tables=physical_check(kv,states,rows,stops)
            query=torch.cat([r[0][a:b] for r,a,b in zip(rows,starts,stops)]).to(device)
            gold=oracle(rows,starts,stops)
            pack=[]
            if cpu:
                from tools.a4_cpu_operand_checks import physical_inputs
                original=kv.dispatcher.execute
                scheduled=phase
                def checked(req, phase=None):
                    pack.append(physical_inputs(req,rows,stops,gold,scope,scheduled))
                    return original(req,phase=phase)
                kv.dispatcher.execute=checked
            try:
                def call():
                    return kv.attend(states,0,query,tuple(lens),query_positions=tuple(positions),phase=phase)
                result=call() if cpu else gpu.observe(kv,phase,call,tables,lens,stops)
            finally:
                if cpu: kv.dispatcher.execute=original
            kv.quiesce()
            got=result.output.detach().cpu().double()
            torch.testing.assert_close(got,gold,atol=.05,rtol=.05,check_dtype=True)
            ev=events[-1]
            require(len(events)==len(record["stages"])+1 and ev["status"]=="completed" and
                    ev["fallback"] is False and ev["engine_invoked"] and
                    ev["request_ids"]==[st.request_id for st in states], "incomplete/wrong route")
            require(ev["dispatcher_selected"]==(prefill if phase=="prefill" else name),
                    "provider not the explicitly selected leaf")
            if not cpu:
                require(ev["completion_fence_id"] not in (None,"unavailable","") and ev["fence_pending"],
                        "missing submitted and completed CUDA fence")
            record["stages"].append({"phase":phase,"query_positions":positions,"visible_lengths":stops,
                "physical_pages":tables,"tail_invalid_slots":[(-s)%p for s in stops],
                "max_abs":float((gold-got).abs().max()),"elements":gold.numel(),"route":ev,
                "runtime_metrics":result.provider_metrics,"cpu_operand_checks":pack[0] if pack else None})
        for st in [*states,hold[1]]: kv.release(st)
        idle=kv.quiesce()
        require(idle["active_requests"]==idle["kv_pool_allocated_pages"]==0,
                "requests or pages not released")
        record["after_release"]={"requests":idle["active_requests"],"pages":idle["kv_pool_allocated_pages"]}
        if gpu: record["physical_cuda"]=gpu.finish()
        return record
    finally:
        kv.close()
