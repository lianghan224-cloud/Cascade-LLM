"""CPU-only contracts for the separate Generic route qualification tool; not CUDA."""
from copy import deepcopy
from dataclasses import replace
import math
import unittest
from unittest.mock import patch

import torch
from layer_streaming.attention.paged.abi import PagedAttentionInput, DevicePagedAttentionInput
from layer_streaming.attention.paged.dispatcher import PagedAttentionDispatcher
from layer_streaming.attention.paged.reference import ReferencePagedExactBackend
from layer_streaming.kv.batch_state import PagedBatchView
from layer_streaming.kv.page_view import SelectedPageView, DeviceSelectedPageView
from layer_streaming.kv.slot_mapping import SlotMapping
from tools.generic_decode_route import (GenericDecodeWitness, SOURCE_SHA256, inspect_request,
                                        validate_witness_receipt, _route_ok, _visible_layer0_inputs)


def _req(n, q, h=4, k=2, dev=False):
    i32 = lambda v: torch.tensor(v,dtype=torch.int32)
    blocks=(n+15)//16
    logical=list(range(blocks))
    physical=[2*(blocks-j)-1 for j in logical]
    counts=[min(16,n-j*16) for j in logical]
    gen=torch.Generator().manual_seed(711+n)
    query=torch.randn(q,h,4,generator=gen).bfloat16()
    keys=torch.randn(n,k,4,generator=gen).bfloat16()
    values=torch.randn(n,k,4,generator=gen).bfloat16()
    kp=torch.full((2*blocks,k,16,4),float("nan"),dtype=torch.bfloat16)
    vp=torch.full_like(kp,float("nan"))
    slots=list(reversed(physical)) if dev else physical
    for j,(p,t) in enumerate(zip(slots,counts)):
        kp[p,:,:t,:]=keys[16*j:16*j+t].transpose(0,1)
        vp[p,:,:t,:]=values[16*j:16*j+t].transpose(0,1)
    b=PagedBatchView(request_ids=("r",),query_indptr=i32([0,q]),block_table_indptr=i32([0,blocks]),
                     flat_block_table=i32(physical), flat_logical_block_ids=i32(logical),flat_page_valid_tokens=i32(counts),
                     sequence_lengths=i32([n]),query_lengths=i32([q]),tail_valid_tokens=i32([counts[-1]]),
                     slot_mapping=SlotMapping(i32([]),i32([])),query_positions=i32(list(range(n-q,n))),
                     page_size=16,layer=0,host_query_lengths=(q,),host_sequence_lengths=(n,))
    kw=dict(flat_page_ids=i32(physical),block_table_indptr=b.block_table_indptr, logical_block_ids=i32(logical),
            page_valid_tokens=i32(counts),selection_name="dense",exact=True,metadata={})
    if dev:
        s=DeviceSelectedPageView(**kw,gpu_physical_slots=i32(slots),expected_epochs=i32([2]*blocks),
            current_epochs=i32([2]*blocks),expected_generations=i32([3]*blocks),current_generations=i32([3]*blocks),
            location_flags=i32([1]*blocks),valid_mask=torch.ones(blocks,dtype=torch.bool),error_mask=i32([0]*blocks),
            selection_count=blocks)
    else:
        s=SelectedPageView(**kw)
    cls=DevicePagedAttentionInput if dev else PagedAttentionInput
    return cls(query=query,key_pool_view=kp,value_pool_view=vp,batch_view=b,page_size=16,num_query_heads=h,num_kv_heads=k,
               head_dim=4,softmax_scale=.5,causal=True,kv_dtype="bf16",output_dtype="bf16",selected_pages=s),keys,values


def _inspect(req):
    n=int(req.sequence_lengths[0]); q=req.query.shape[0]
    return inspect_request(req,phase="prefill" if n==q else "decode",query_len=q,sequence_len=n)


def _receipt():
    # Synthetic structural fixture (not a real evidence producer or hardware pass).
    steps=[dict(index=0,phase="prefill",start=0,stop=2,input_ids=[1,2],prediction=3),
           dict(index=1,phase="decode",start=2,stop=3,input_ids=[3],prediction=4)]
    rows=[]; schedule=[]
    for s in steps:
        i=s["index"]; n=s["stop"]; q=len(s["input_ids"])
        schedule.append(dict(step_index=i,phase=s["phase"],query_len=q,sequence_len=n))
        r=_inspect(_req(n,q)[0]); target="generic_cuda" if i else "reference_paged_exact"
        rows.append(dict(**r,step_index=i,phase=s["phase"],requested="generic_cuda",selected=target,returned=target,
                         workload="decode" if i else "full_prefill",selection_mode="direct" if i else "fallback",
                         fallback_reason=None if i else "generic_cuda has no full_prefill kernel; using correctness prefill fallback reference_paged_exact",
                         completion="cuda_event_on_observed_stream",device="cuda:0", stream=0,
                         physical=(dict(kind="nvrtc_driver_launch",source_sha256=SOURCE_SHA256,retained_ptx_buffer_sha256="b"*64,
                                        symbol="paged_attention_bf16",architecture="sm86",grid=[1,1,4],block=[32,1,1])
                                   if i else dict(kind="prefill_provider_call",provider_class="ReferencePagedExactBackend",
                                                  aten_operator_counts={"aten.mv.default":3},compiled_kernel="NOT_ATTRIBUTED_FOR_PREFILL"))))
    return dict(schema="generic-decode-route-v1",prefill_provider="reference_paged_exact",layer_count=1,steps=schedule,
                observed_decode_launches=1, rows=rows),steps


class GenericRouteCPU(unittest.TestCase):
    def test_logical_and_physical_maps_at_requested_boundaries(self):
        for n in (1,15,16,17,31,32,33,127,128,129,2047,2048,2049):
            for device in (False,True):
                with self.subTest(n=n,device=device):
                    req,_,_=_req(n,1,dev=device); info=_inspect(req)
                    self.assertEqual(sum(info["valid_tokens"]),n)
                    self.assertEqual(info["view"],"device" if device else "host_v1")
                    self.assertTrue(all(s%2 for s in info["physical_slots"]))

    def test_physical_slot_alias_tail_and_logical_swap_rejected(self):
        r,_,_=_req(17,1)
        for attr,vals in (("flat_page_ids",[1,3]),("flat_page_ids",[3,3]),("logical_block_ids",[1,0]),
                          ("page_valid_tokens",[16,2]),("page_valid_tokens",[15,2])):
            with self.subTest(attr=attr,vals=vals),self.assertRaises(ValueError):
                _inspect(replace(r,selected_pages=replace(r.selected_pages,**{attr:torch.tensor(vals,dtype=torch.int32)})))

    def test_device_view_requires_matching_generations_and_bound_slots(self):
        r,_,_=_req(17,1,dev=True)
        for attr,val in (("current_generations",[2,3]),("current_epochs",[2,1]),("gpu_physical_slots",[1,99]),("location_flags",[1,2]),("error_mask",[0,1])):
            with self.subTest(field=attr), self.assertRaises(ValueError):
                _inspect(replace(r,selected_pages=replace(r.selected_pages,**{attr:torch.tensor(val,dtype=torch.int32)})))

    def test_noncontiguous_hnd_or_forged_positions_rejected(self):
        r,_,_=_req(17,1)
        ramp=r.key_pool_view.transpose(0,3).contiguous().transpose(0,3)
        self.assertFalse(ramp.is_contiguous())
        with self.assertRaises(ValueError): _inspect(replace(r,key_pool_view=ramp))
        with self.assertRaises(ValueError): _inspect(replace(r,batch_view=replace(r.batch_view,query_positions=torch.tensor([15],dtype=torch.int32),
                                                                               host_query_lengths=(1,),host_sequence_lengths=(17,))))

    def test_reference_math_fragments_tail_poison_gqa_mha_and_causality(self):
        for n,q,h,k in ((17,1,4,2),(33,1,4,4),(17,17,4,2),(15,15,4,4)):
            with self.subTest(n=n,q=q,h=h,k=k):
                r,K,V=_req(n,q,h,k); _inspect(r)
                backend=ReferencePagedExactBackend()
                got=(backend.prefill(r) if q==n else backend.decode(r)).output
                out=torch.empty_like(got)
                for j in range(q):
                    for head in range(h):
                        kh=head//(h//k); upto=n-q+j+1
                        score=K[:upto,kh].double() @ r.query[j,head].double() * .5
                        out[j,head]=torch.softmax(score,0) @ V[:upto,kh].double()
                self.assertTrue(torch.isfinite(got).all())
                torch.testing.assert_close(got.float(),out.float(),atol=.008,rtol=.008)

    def test_post_rope_snapshots_use_only_live_kv_and_executable_slots(self):
        for device in (False, True):
            for n, q, h, k in ((17, 1, 4, 2), (33, 33, 4, 4)):
                req, expected_k, expected_v = _req(n, q, h=h, k=k, dev=device)
                # Change the selected view enumeration order without changing the table.
                s = req.selected_pages
                rev = {"flat_page_ids": s.flat_page_ids.flip((0,)),
                       "logical_block_ids": s.logical_block_ids.flip((0,)),
                       "page_valid_tokens": s.page_valid_tokens.flip((0,))}
                if device:
                    rev["gpu_physical_slots"] = s.physical_slot_tensor.flip((0,))
                req = replace(req, selected_pages=replace(s, **rev))
                meta = _inspect(req)
                x, y, z = _visible_layer0_inputs(req, meta)
                self.assertTrue(torch.equal(x, req.query.transpose(0, 1).unsqueeze(0)))
                self.assertTrue(torch.equal(y, expected_k.transpose(0, 1).unsqueeze(0)))
                self.assertTrue(torch.equal(z, expected_v.transpose(0, 1).unsqueeze(0)))
                self.assertEqual(y.size(1), k)  # no repeat_kv
                self.assertTrue(torch.isfinite(y).all() and torch.isfinite(z).all())
                x.fill_(float("nan")); y.zero_(); z.zero_()
                self.assertTrue(torch.isfinite(req.query).all())
                self.assertFalse(torch.equal(y, _visible_layer0_inputs(req, meta)[1]))
                with self.assertRaisesRegex(ValueError, "layer 0"):
                    _visible_layer0_inputs(req, dict(meta, layer=1))

    def test_only_declared_prefill_is_allowed(self):
        base=dict(requested="generic_cuda",selected="reference_paged_exact",attention_backend="reference_paged_exact",architecture="sm86",
                  workload="full_prefill",supported=True,is_reference=True,unsupported_reason=None,selection_mode="fallback",
                  fallback_reason="generic_cuda has no full_prefill kernel; using correctness prefill fallback reference_paged_exact")
        metrics=dict(provider="reference_paged_exact",phase="prefill")
        _route_ok(base,metrics,"prefill","reference_paged_exact")
        for k,v in (("is_reference",False),("workload","decode"),("fallback_reason",None),("selected","gather_sdpa_prefill")):
            with self.subTest(field=k),self.assertRaises(ValueError):
                _route_ok(dict(base,**{k:v}),metrics,"prefill","reference_paged_exact")

    def test_no_submitted_cpu_native_or_wrong_layer_qualifies(self):
        rc,ss=_receipt()
        verify=lambda x: validate_witness_receipt(x,prefill_provider="reference_paged_exact",layer_count=1,steps=ss)
        self.assertTrue(verify(rc))
        for k,v in (("completion","submitted"),("completion","cpu_return"),("selected","native_flash_sdpa_decode"),
                    ("returned","gather_sdpa_prefill"),("layer",1),("step_index",0),("workload","short_suffix"),
                    ("fallback_reason","retry"),("physical_slots",[19])):
            changed=deepcopy(rc); changed["rows"][1][k]=v
            with self.subTest(field=k),self.assertRaises(ValueError): verify(changed)

    def test_nvrtc_digest_symbol_geometry_and_count_required(self):
        rc,ss=_receipt()
        for k,v in (("symbol","paged_attention_fp16"),("architecture","sm80"),("source_sha256","0"*64),("block",[256,1,1]),
                    ("grid",[2,1,4]),("retained_ptx_buffer_sha256",""),("kind","cpu_replay")):
            c=deepcopy(rc); c["rows"][1]["physical"][k]=v
            with self.subTest(field=k),self.assertRaises(ValueError):
                validate_witness_receipt(c,prefill_provider="reference_paged_exact",layer_count=1,steps=ss)
        rc["rows"].pop()
        with self.assertRaises(ValueError): validate_witness_receipt(rc,prefill_provider="reference_paged_exact",layer_count=1,steps=ss)

    def test_cpu_return_or_empty_step_never_qualifies_hooks_restored(self):
        original=PagedAttentionDispatcher.execute
        with GenericDecodeWitness(prefill_provider="gather_sdpa_prefill",layer_count=1) as w:
            with self.assertRaises(ValueError):
                with w.step("prefill",0,2,2): pass
            with self.assertRaises(ValueError): w.finish()
            with self.assertRaises(ValueError):
                with GenericDecodeWitness(prefill_provider="reference_paged_exact",layer_count=1): pass
        self.assertIs(PagedAttentionDispatcher.execute,original)

    def test_generic_rejects_cpu_tensor_before_any_cuda_probe(self):
        from layer_streaming.attention.paged.dispatcher import default_paged_registry
        d=PagedAttentionDispatcher(provider_name="generic_cuda",registry=default_paged_registry(load_cuda=True),
                                   allow_reference=True,prefill_provider_name="reference_paged_exact")
        r,_,_=_req(2,2)
        with GenericDecodeWitness(prefill_provider="reference_paged_exact",layer_count=1) as w:
            with self.assertRaisesRegex(ValueError,"real SM86"):
                with w.step("prefill",0,2,2): d.execute(r,phase="full_prefill")


    def test_one_token_prefill_and_next_decode_through_real_request_adapter(self):
        from layer_streaming import KVPolicy, PagedKVRuntime
        from layer_streaming.kv.api import RequestKVCacheV1
        from layer_streaming.attention.paged.routing import classify_paged_workload
        with PagedKVRuntime(layer_count=2,num_query_heads=4,num_kv_heads=2,head_dim=4,page_count=4,page_size=16,
                dtype=torch.bfloat16,device="cpu",policy=KVPolicy(page_size=16,dtype="bf16",attention_backend="reference_paged_exact"),
                allow_reference=True) as rt:
            cache=RequestKVCacheV1(rt,rt.create_request(32))
            seen=[]
            original=rt.dispatcher.execute
            def observe(req,phase=None):
                p=classify_paged_workload(req,phase).value
                info=inspect_request(req,phase="prefill" if p=="full_prefill" else "decode",query_len=1,sequence_len=pos+1)
                seen.append((p,info["layer"],info["valid_tokens"]))
                return original(req,phase)
            with patch.object(rt.dispatcher,"execute",observe):
                # Same direct adapter as model entry; this exercises the actual CPU reference, not NVRTC.
                for pos in range(17):
                    k=torch.full((1,2,1,4),float(pos),dtype=torch.bfloat16)
                    q=torch.ones((1,4,1,4),dtype=torch.bfloat16)
                    for layer in range(2):
                        cache.append_only(layer,k,k+1)
                        result=cache.attend(layer,q,kv_groups=2,position_ids=torch.tensor([[pos]]))
                        self.assertTrue(torch.isfinite(result).all())
            cache.close()
            self.assertEqual(rt.page_pool.allocated_pages,0)
        self.assertEqual(seen[:2],[("full_prefill",0,[1]),("full_prefill",1,[1])])
        self.assertEqual(seen[-2:],[("decode",0,[16,1]),("decode",1,[16,1])])
        self.assertEqual(len(seen),34)

    def test_prefill_operator_capture_uses_real_aten_cpu_reference_not_gpu(self):
        from tools.generic_decode_route import _LeafOps
        req,_,_=_req(2,2)
        with _LeafOps() as ops:
            ReferencePagedExactBackend().prefill(req)
        self.assertTrue(any(op.startswith("aten.exp.") for op in ops.counts))
        self.assertTrue(any(op.startswith(("aten.mv.","aten.mm.","aten.dot.")) for op in ops.counts))
        self.assertTrue(all(v>0 for v in ops.counts.values()))

