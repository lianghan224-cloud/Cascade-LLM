"""Independent per-owner FP64 attention and score oracle; physical CPU tier slots only."""
import unittest
import torch

from layer_streaming.attention.paged.tiered_ragged_research import TieredDenseRaggedPlan
from layer_streaming.kv.runtime import PagedKVRuntime
from layer_streaming.kv_policy import KVPolicy


def fixture(name):
    p=16; h=4; k=2; d=8; layers=2; hot=5; capacity=20; sz=2*layers*k*p*d*2
    r=PagedKVRuntime(layer_count=layers,num_query_heads=h,num_kv_heads=k,head_dim=d,page_count=capacity,
        page_size=p,dtype=torch.bfloat16,device="cpu",allow_reference=True,
        policy=KVPolicy(accuracy="sparse",storage="gpu_cpu",selection=("rgkv" if name.startswith("rgkv") else name),
            reuse="request_only",dtype="bf16",page_size=p,page_budget=2,recent_window=p,
            attention_backend="reference_paged_exact",gpu_hot_budget_bytes=hot*sz,cpu_budget_bytes=capacity*sz,
            gpu_high_watermark_bytes=hot*sz,gpu_low_watermark_bytes=(hot-1)*sz),
        tier_tensor_factory=lambda shape,**k:torch.full(shape,float("nan"),dtype=k["dtype"],device="cpu"))
    return r


def scores(kind,q,keys,p):
    pages=keys.double().split(p)
    scored=[]
    for i,page in enumerate(pages[:-1]):
        if kind.startswith("quest"):
            data=page.mean(1); probe=q.double().mean(0)
        else:
            data=page; probe=q.double().view(2,2,8).mean(1)
        bound=torch.maximum(data.amin(0)*probe,data.amax(0)*probe).sum().item()
        scored.append((-bound,i))
    return sorted([i for _,i in sorted(scored)[:2 if kind.startswith("quest") else 1]]+[len(pages)-1])


def witness(name):
    r=fixture(name); history={}; owners={}; seen=[]; rows=[]; released=[]
    migrations=[]; receipts=[]
    submit,terminal=r.active_tier._trace_submit,r.active_tier._trace_terminal
    def observe_submit(operation,key,slot,direction,owner,context):
        migrations.append(dict(id=operation,kind="submitted",key=str(key),slot=str(slot),direction=direction,owner=str(owner)))
        return submit(operation,key,slot,direction,owner,context)
    def observe_terminal(operation,status,byte_count=None,error=None):
        migrations.append(dict(id=operation,kind=str(status),bytes=byte_count,error=None if error is None else str(error)))
        return terminal(operation,status,byte_count,error)
    r.active_tier._trace_submit,r.active_tier._trace_terminal=observe_submit,observe_terminal
    rng=torch.Generator().manual_seed(312)
    def rand(n,h):return torch.randn((n,h,8),generator=rng).to(torch.bfloat16)
    try:
        TieredDenseRaggedPlan("cpu",2,128,35,32,8<<20,True).bind_sparse(r,strategy=name)
        for i in (17,29):owners[i]=r.create_request(128,request_id=i)
        def tick(ids,lengths,decode=False):
            states=tuple(owners[i] for i in ids); total=sum(lengths)
            for layer in range(2):
                q,k,v=rand(total,4),rand(total,2),rand(total,2)
                r.append(states,layer,k,v,lengths)
                actual=r.attend(states,layer,q,lengths,phase="decode" if decode else "prefill",return_logsumexp=True)
                manifest=actual.provider_metrics["selected_request_pages"]; base=0
                for i,count,record in zip(ids,lengths,manifest):
                    oldk,oldv=history.get((i,layer),(k[:0],v[:0]))
                    allk=torch.cat((oldk,k[base:base+count])); allv=torch.cat((oldv,v[base:base+count]))
                    history[i,layer]=(allk,allv)
                    selected=[x[0] for x in record[3]]
                    receipts.append(dict(owner=i,layer=layer,phase="decode" if decode else "prefill",
                        query_start=len(oldk), query_length=count, visible_length=len(allk),
                        pages=[dict(logical=logical,handle=handle,epoch=epoch,valid=valid)
                               for logical,handle,epoch,valid in record[3]]))
                    oracle=scores(name,q[base],allk,r.page_size) if decode else list(range((len(allk)+15)//16))
                    if oracle!=selected:
                        raise AssertionError((name,layer,i,oracle,selected))
                    for t in range(count):
                        visible=[j for j in range(len(oldk)+t+1) if j//16 in oracle]
                        kk=allk[visible].double().repeat_interleave(2,dim=1);vv=allv[visible].double().repeat_interleave(2,dim=1)
                        dots=torch.einsum("hd,thd->ht",q[base+t].double(),kk)/8**.5
                        expect=torch.einsum("ht,thd->hd",dots.softmax(-1),vv)
                        torch.testing.assert_close(actual.output[base+t].double(),expect,atol=.008,rtol=.008)
                        torch.testing.assert_close(actual.logsumexp[base+t].double(),dots.logsumexp(-1),atol=2e-5,rtol=2e-5)
                        rows.append((i,layer,len(visible),float((expect-actual.output[base+t]).abs().max())))
                    seen.append((i,layer,tuple(selected)));base+=count
        for _ in range(4):tick((17,29),(16,13))
        tick((29,17),(1,1),True); tick((17,29),(1,1),True)
        victim=owners.pop(17); handles=list(victim.block_table.handles);r.release(victim)
        cancel_stats=r.profile_stats()
        after_cancel=dict(released_owner=17,live_owners=len(r.request_table),remaining_pages=r.page_pool.allocated_pages,
                          expected_remaining_pages=len(owners[29].block_table.handles),pins=cancel_stats["total_pin_count"])
        assert after_cancel["remaining_pages"]==after_cancel["expected_remaining_pages"] and not after_cancel["pins"]
        released=[h.identity() for h in handles]; owners[41]=r.create_request(96,request_id=41)
        tick((41,),(17,));tick((29,41),(1,1),True)
        if not ({h.page_id for h in handles}&{h.page_id for h in owners[41].block_table.handles}):
            raise AssertionError("no physical logical-handle slot was reused")
        if not any(rid==29 and len(x)<4 for rid,_,x in seen):raise AssertionError("no sparse subset")
        for state in owners.values():r.release(state)
        s=r.profile_stats()
        if not (s["prefetch_count"]>0 and s["eviction_count"]>0 and s["total_pin_count"]==0 and r.page_pool.allocated_pages==0):
            raise AssertionError(s)
        return dict(algorithm=name,migration_trace=migrations,selection_receipts=receipts,after_cancel=after_cancel,
                    prefetch_bytes=s["prefetch_bytes"],eviction_bytes=s["eviction_bytes"],rows=rows,selected=seen,released=released,prefetch=s["prefetch_count"],
                    evictions=s["eviction_count"],page_bytes=r._logical_page_bytes,pins=s["total_pin_count"],
                    allocated_pages=r.page_pool.allocated_pages)
    finally:r.close()


class RaggedSparse(unittest.TestCase):
    def test_quest(self): witness("quest_headmean_research")
    def test_rgkv(self): witness("rgkv_ragged_research")

    def test_each_sparse_scope_rejects_forged_owner_duplicate_generation_before_pin(self):
        from unittest.mock import patch
        from dataclasses import replace
        from layer_streaming.kv.selection import ragged_sparse as rs
        from layer_streaming.kv.errors import KVLifecycleError
        for name in ("rgkv_ragged_research","quest_headmean_research"):
            for kind in ("owner","duplicate","epoch","generation","end","phase","algorithm"):
                with self.subTest(name=name,kind=kind):
                    r=fixture(name)
                    try:
                        TieredDenseRaggedPlan("cpu",2,96,35,32,8<<20,True).bind_sparse(r,strategy=name)
                        states=tuple(r.create_request(48,request_id=i) for i in (7,9))
                        key=torch.ones(4,2,8,dtype=r.dtype)
                        for layer in range(r.layer_count):
                            r.append(states,layer,key,key,(2,2))
                        original=rs.select_owners
                        def forge(*args):
                            view=original(*args); snaps=list(view.metadata["request_pages"])
                            first,second=snaps; items=list(first[-1]); i,h,e,t=items[0]
                            if kind=="phase":
                                return replace(view, exact=True, metadata={**view.metadata, "phase":"prefill"})
                            if kind=="algorithm":
                                return replace(view, metadata={**view.metadata, "algorithm":"dense"})
                            if kind=="owner": snaps[0]=second
                            elif kind=="duplicate":snaps[0]=(*first[:3],tuple(items*2))
                            elif kind=="generation":snaps[0]=(*first[:3],((i,("absent",),e,t),))
                            elif kind=="epoch":snaps[0]=(*first[:3],((i,h,e+1,t),))
                            elif kind=="end":snaps[0]=(*first[:3],((i,h,e,t+1),))
                            return replace(view,metadata={**view.metadata,"request_pages":tuple(snaps)})
                        with patch.object(rs,"select_owners",forge),patch.object(r.active_tier,"acquire_wave",
                                side_effect=AssertionError("attempted a page read before owner validation")) as pin:
                            with self.assertRaises(KVLifecycleError):
                                r.attend(states,0,torch.ones(2,4,8,dtype=r.dtype),(1,1),phase="decode")
                            self.assertEqual(pin.call_count,0)
                        self.assertEqual(r.profile_stats()["total_pin_count"],0)
                    finally:r.close()

    def test_exact_or_unbound_quest_not_an_authorization(self):
        from layer_streaming.kv.errors import KVUnsupportedError
        for name in ("quest_headmean_research","rgkv_ragged_research"):
            with fixture(name) as r:
                plan=TieredDenseRaggedPlan("cpu",2,128,35,32,8<<20,True)
                with self.assertRaises(KVUnsupportedError):plan.bind(r)
                if name=="quest_headmean_research":
                    with self.assertRaises(KVUnsupportedError):r.create_request(16)
                with self.assertRaises(ValueError):plan.bind_sparse(r,strategy="generic")
                wrong="quest_headmean_research" if name.startswith("rgkv") else "rgkv_ragged_research"
                with self.assertRaises(ValueError):plan.bind_sparse(r,strategy=wrong)
                self.assertFalse(len(r.request_table))

    def test_old_receipt_after_cancel_and_actual_reuse_is_rejected(self):
        from unittest.mock import patch
        from layer_streaming.kv.selection import ragged_sparse as rs
        from layer_streaming.kv.errors import KVLifecycleError
        for name in ("rgkv_ragged_research","quest_headmean_research"):
            with self.subTest(name=name),fixture(name) as r:
                TieredDenseRaggedPlan("cpu",2,96,35,32,8<<20,True).bind_sparse(r,strategy=name)
                q=torch.ones(1,4,8,dtype=r.dtype);k=torch.ones(2,2,8,dtype=r.dtype)
                def add(value):
                    st=r.create_request(16,request_id=7)
                    for layer in range(r.layer_count):r.append((st,),layer,k,value,(2,))
                    return st
                st=add(k)
                batch=r.prepare_batch((st,),(1,),0)
                old=rs.select_owners(r,(st,),0,q,batch,"decode")
                h=st.block_table.handles[0]
                r.release(st)
                st=add(-k); current=st.block_table.handles[0]
                self.assertEqual(h.page_id,current.page_id)
                self.assertNotEqual(h.generation,current.generation)
                with patch.object(rs,"select_owners",return_value=old),patch.object(r.active_tier,"acquire_wave",
                        side_effect=AssertionError("read stale slot before validating its generation")) as pin:
                    with self.assertRaises(KVLifecycleError):
                        r.attend((st,),0,q,(1,),phase="decode")
                    self.assertEqual(pin.call_count,0)

    def test_sparse_budget_binding_and_release_boundary(self):
        from layer_streaming.kv.selection.rgkv_index import RGKVBudget
        from layer_streaming.kv.errors import KVLifecycleError
        for name in ("rgkv_ragged_research","quest_headmean_research"):
            with self.subTest(name=name),fixture(name) as r:
                scope=TieredDenseRaggedPlan("cpu",2,96,35,32,8<<20,True).bind_sparse(r,strategy=name)
                original=r.selection.budget
                r.selection.budget=RGKVBudget(4,recent_pages=1)
                try:
                    with self.assertRaisesRegex(KVLifecycleError,"budget"):r.create_request(16)
                finally:r.selection.budget=original
                self.assertEqual(r.page_pool.allocated_pages,0)
                from layer_streaming.kv.errors import KVUnsupportedError
                with self.assertRaisesRegex(KVUnsupportedError,"public service"):
                    scope.bind_service(None,None,None)

    def test_decode_rejects_over_budget_and_missing_recent_before_read(self):
        from dataclasses import replace
        from unittest.mock import patch
        from layer_streaming.kv.errors import KVLifecycleError
        from layer_streaming.kv.selection import ragged_sparse as rs

        for name in ("quest_headmean_research", "rgkv_ragged_research"):
            with self.subTest(name=name), fixture(name) as runtime:
                TieredDenseRaggedPlan("cpu", 2, 96, 35, 32, 8 << 20, True).bind_sparse(
                    runtime, strategy=name)
                st = runtime.create_request(80, request_id=21)
                key = torch.ones(16, 2, 8, dtype=runtime.dtype)
                for _ in range(4):
                    for layer in range(2):
                        runtime.append((st,), layer, key, key, (16,))
                query = torch.ones(1, 4, 8, dtype=runtime.dtype)
                batch = runtime.prepare_batch((st,), (1,), 0)
                all_pages = rs.select_owners(runtime, (st,), 0, query, batch, "prefill")
                self.assertEqual(len(all_pages.flat_page_ids), 4)
                total = runtime.selection.budget.total_page_budget
                # Each physical page, owner, epoch and tail remains valid.
                # Only the bound Decode selection contract is wrong.
                for size in (4, total):
                    owner, layer, seq, receipts = all_pages.metadata["request_pages"][0]
                    wrong = replace(all_pages, exact=False,
                        flat_page_ids=all_pages.flat_page_ids[:size],
                        logical_block_ids=all_pages.logical_block_ids[:size],
                        page_valid_tokens=all_pages.page_valid_tokens[:size],
                        block_table_indptr=torch.tensor([0, size], dtype=torch.int64),
                        metadata={**all_pages.metadata, "phase":"decode",
                            "request_pages":((owner, layer, seq, receipts[:size]),)})
                    with patch.object(rs, "select_owners", return_value=wrong), patch.object(
                            runtime.active_tier, "acquire_wave") as read:
                        with self.assertRaisesRegex(KVLifecycleError, "recent or total-page budget"):
                            runtime.attend((st,), 0, query, (1,), phase="decode")
                        read.assert_not_called()
                runtime.release(st)
                self.assertEqual(runtime.page_pool.allocated_pages, 0)

    def test_other_owner_physical_slot_rejected_before_read(self):
        from dataclasses import replace
        from unittest.mock import patch
        from layer_streaming.kv.selection import ragged_sparse as rs
        for name in ("quest_headmean_research", "rgkv_ragged_research"):
            with self.subTest(name=name), fixture(name) as runtime:
                TieredDenseRaggedPlan("cpu", 2, 96, 35, 32, 8 << 20, True).bind_sparse(runtime, strategy=name)
                states = tuple(runtime.create_request(32, request_id=rid) for rid in (7, 9))
                keys = torch.ones(4, 2, 8, dtype=runtime.dtype)
                query = torch.ones(2, 4, 8, dtype=runtime.dtype)
                for layer in range(2):
                    runtime.append(states, layer, keys, keys, (2, 2))
                batch = runtime.prepare_batch(states, (1, 1), 0)
                correct = rs.select_owners(runtime, states, 0, query, batch, "decode")
                wrong = replace(correct, flat_page_ids=correct.flat_page_ids[:1].repeat(2))
                with patch.object(rs, "select_owners", return_value=wrong), patch.object(
                        runtime.active_tier, "acquire_wave") as read:
                    with self.assertRaisesRegex(ValueError, "physical page"):
                        runtime.attend(states, 0, query, (1, 1), phase="decode")
                    read.assert_not_called()
                for st in states:
                    runtime.release(st)
                self.assertEqual(runtime.profile_stats()["total_pin_count"], 0)

    def test_research_policy_validation_public_admission_and_runtime_report(self):
        from layer_streaming.kv.errors import KVUnsupportedError
        from layer_streaming.kv_policy import KVSelectionPolicy, normalize_selection
        self.assertIs(KVSelectionPolicy.QUEST_FLAT, KVSelectionPolicy.RGKV)
        for spelling in ("quest", "quest_flat", "quest-flat", "rgkv"):
            self.assertIs(normalize_selection(spelling), KVSelectionPolicy.RGKV)
        for name in ("quest_headmean_research", "rgkv_ragged_research"):
            with self.subTest(name=name), fixture(name) as runtime:
                if name.startswith("quest"):
                    with self.assertRaisesRegex(NotImplementedError, "not a public execution policy"):
                        runtime.policy.require_executable_supported()
                    q = runtime.policy.capability()
                    self.assertEqual(q["qualification_status"], "declared")
                    self.assertFalse(q["public_execution_qualified"])
                    self.assertTrue(q["private_research_scope_required"])
                    self.assertFalse(runtime.profile_stats()["sparse_research_admission"]["scope_bound"])
                    with self.assertRaisesRegex(KVUnsupportedError, "explicit sparse tier scope"):
                        runtime.create_request(16)
                    self.assertEqual(len(runtime.request_table), 0)
                else:
                    self.assertIs(runtime.policy.require_executable_supported(), runtime.policy)
                    self.assertNotIn("sparse_research_admission", runtime.profile_stats())
                scope = TieredDenseRaggedPlan("cpu", 2, 96, 35, 32, 8 << 20, True).bind_sparse(runtime, strategy=name)
                self.assertEqual(runtime.profile_stats()["sparse_research_admission"],
                    dict(scope_bound=True, public_execution_qualified=False, gpu_numerical_qualification="NOT_RUN"))
                with self.assertRaisesRegex(KVUnsupportedError, "public service"):
                    scope.bind_service(None, None, None)

    def test_invalid_quest_storages_and_budgets_reject_before_allocation(self):
        from unittest.mock import patch
        base = dict(accuracy="sparse", selection="quest_headmean_research",
                    storage="gpu_cpu", reuse="request_only", page_budget=2, recent_window=16)
        for bad in ({"storage":"gpu"}, {"storage":"gpu_cpu_nvme"}, {"reuse":"session"},
                    {"page_budget":0}, {"recent_window":0}, {"experimental_dense_decode":True}):
            with self.subTest(bad=bad), patch("layer_streaming.kv.runtime.default_paged_registry") as registry:
                with self.assertRaisesRegex(ValueError, "Quest research needs"):
                    PagedKVRuntime(layer_count=1,num_query_heads=2,num_kv_heads=1,head_dim=8,
                                   page_count=4,page_size=16,device="cpu",policy=KVPolicy(**{**base, **bad}))
                registry.assert_not_called()

    def test_public_cli_and_json_refuse_private_quest(self):
        from contextlib import redirect_stderr
        from pathlib import Path
        import io, json, sys, tempfile
        from unittest.mock import patch
        from tools.run_llama31 import parse_args
        with tempfile.TemporaryDirectory() as d:
            config=Path(d)/"run.json"
            config.write_text(json.dumps({"kv_selection":"quest_headmean_research"}))
            for args in (["--kv-selection","quest_headmean_research"],["--config",str(config)]):
                msg=io.StringIO()
                with patch.object(sys,"argv",["run","--checkpoint",d]+args), redirect_stderr(msg):
                    with self.assertRaises(SystemExit) as e:
                        parse_args()
                self.assertEqual(e.exception.code,2)
                self.assertIn("invalid choice",msg.getvalue())
                self.assertIn("quest_headmean_research",msg.getvalue())
