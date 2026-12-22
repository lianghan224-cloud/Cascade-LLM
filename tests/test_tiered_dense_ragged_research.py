import unittest
from unittest.mock import Mock, patch
from contextlib import ExitStack
import torch
from layer_streaming.attention.paged.tiered_ragged_research import TieredDenseRaggedPlan
from layer_streaming.kv import PagedKVRuntime
from layer_streaming.kv.errors import KVCapacityError, KVLifecycleError
from layer_streaming.kv_policy import KVPolicy


def make(dtype=torch.float16, layers=2, hot=6, logical=32, h=4, k=2, d=8):
    p=16
    n=2*layers*k*p*d*dtype.itemsize
    def cpu_store(shape, **kwargs):
        # NaN-poison unused slots to catch full-last-page reads.
        return torch.full(shape,float("nan"),dtype=kwargs["dtype"],device="cpu")
    return PagedKVRuntime(layer_count=layers,num_query_heads=h,num_kv_heads=k,head_dim=d,
            page_size=p,page_count=logical,dtype=dtype,device="cpu",allow_reference=True,
            policy=KVPolicy(storage="gpu_cpu",selection="none",reuse="request_only",
                dtype="bf16" if dtype==torch.bfloat16 else "fp16",page_size=p,
                attention_backend="reference_paged_exact",gpu_hot_budget_bytes=hot*n,
                gpu_high_watermark_bytes=hot*n,gpu_low_watermark_bytes=(hot-1)*n,cpu_budget_bytes=logical*n),
            tier_tensor_factory=cpu_store,prefetch_timeout_seconds=5.0)


def plan(n=3, pre=40, ctx=96):
    return TieredDenseRaggedPlan("cpu",n,ctx,max(n,pre),pre,4<<20)


class TieredDenseGroup(unittest.TestCase):
    def test_physical_cold_pages_fp64_nonuniform_grouped_heads_and_mixed_rows(self):
        # Actual paged storage/coordinator, independent dense FP64 oracle per owner.
        r=make()
        self.addCleanup(r.close)
        p=plan();p.bind(r)
        owners=[r.create_request(80,request_id=i) for i in (10,11,12)]
        hist={}; g=torch.Generator().manual_seed(731)
        def tensor(n,h):return torch.randn(n,h,r.head_dim,generator=g).to(r.dtype)
        cold=0
        for ids,lens in [((2,),(35,)),((0,),(17,)),((1,),(31,)),((1,2,0),(1,1,1)),((1,0),(2,3))]:
            sts=tuple(owners[x] for x in ids)
            for layer in range(r.layer_count):
                q=tensor(sum(lens),4);k=tensor(sum(lens),2);v=tensor(sum(lens),2)
                with patch.object(r.kv_kernel_backend,"append_kv",wraps=r.kv_kernel_backend.append_kv) as writer:
                    slots=r.append(sts,layer,k,v,lens)
                    self.assertEqual(writer.call_count,1)
                self.assertEqual(len(slots),len(lens))
                o=r.attend(sts,layer,q,lens,return_logsumexp=True)
                self.assertEqual(o.provider_metrics["request_ids"],tuple(st.request_id for st in sts))
                self.assertEqual(o.provider_metrics["temporary_attention_pin_peak"],1)
                self.assertFalse(o.provider_metrics["full_kv_workspace"])
                if len(sts)>1:cold+=o.provider_metrics["prefetch_page_submissions"]
                off=0
                for i,l in zip(ids,lens):
                    oldk,oldv=hist.get((i,layer),(k[:0],v[:0]))
                    nk=torch.cat((oldk,k[off:off+l]));nv=torch.cat((oldv,v[off:off+l]))
                    hist[i,layer]=(nk,nv)
                    for j in range(l):
                        end=len(oldk)+j+1
                        for h in range(4):
                            logits=nk[:end,h//2].double()@q[off+j,h].double()*r.softmax_scale
                            expected=logits.softmax(0)@nv[:end,h//2].double()
                            torch.testing.assert_close(o.output[off+j,h].double(),expected,atol=.001,rtol=.001)
                            torch.testing.assert_close(o.logsumexp[off+j,h].double(),logits.logsumexp(0),atol=1e-5,rtol=1e-5)
                    off+=l
        self.assertGreater(cold,0)
        for st in owners:r.release(st)
        self.assertEqual(r.page_pool.allocated_pages,0)
        self.assertEqual(r.profile_stats()["total_pin_count"],0)

    def test_scope_fail_closed_and_budget_before_resources(self):
        with make(hot=3) as r:
            with self.assertRaises(KVCapacityError):plan(3).bind(r)
            with self.assertRaises(KVCapacityError):
                TieredDenseRaggedPlan("cpu",2,70,10,10,10).bind(r)
            plan(2,16,32).bind(r)
            with self.assertRaises(ValueError):r.create_request(33)
            a,b=(r.create_request(32) for _ in range(2))
            x=torch.zeros(2,2,8,dtype=r.dtype)
            with self.assertRaises((ValueError,KVLifecycleError)):r.append((a,a),0,x,x,(1,1))
            with self.assertRaises(ValueError):r.append((a,b),0,x,x,(16,1))
            self.assertEqual(r.page_pool.allocated_pages,0)
        with make() as r:
            a,b=(r.create_request(16) for _ in range(2))
            with self.assertRaises(NotImplementedError):r.append((a,b),0,x,x,(1,1))

    def test_post_submit_failure_quarantines_group_until_safe_drain(self):
        with make() as r:
            scope=plan().bind(r)
            rows=tuple(r.create_request(16) for _ in range(2))
            x=torch.zeros(2,2,8,dtype=r.dtype)
            original=r.kv_kernel_backend.append_kv
            def partial(inp):
                original(inp);raise RuntimeError("post-submit writer failure")
            with patch.object(r.kv_kernel_backend,"append_kv",side_effect=partial):
                with self.assertRaisesRegex(RuntimeError,"post-submit"):
                    r.append(rows,0,x,x,(1,1))
            with self.assertRaises(KVLifecycleError):r.append(rows,0,x,x,(1,1))
            with self.assertRaises(KVLifecycleError):r.create_request(8)
            self.assertEqual(scope.poisoned[0],rows)
            for st in rows:r.release(st)
            self.assertEqual(r.page_pool.allocated_pages,0)

    def test_actual_common_scheduler_model_run_once_per_step(self):
        from transformers import LlamaConfig,LlamaForCausalLM
        from layer_streaming import ContinuousBatchScheduler,Llama31DecodeExecutor,SamplingConfig
        from tests.test_tiny_ragged_batch_e2e import ResidentCPUModelRuntime,ResidentWeights
        torch.manual_seed(771)
        cfg=LlamaConfig(hidden_size=16,intermediate_size=32,num_attention_heads=4,num_key_value_heads=2,
                        num_hidden_layers=1,vocab_size=64,max_position_embeddings=96,torch_dtype="bfloat16")
        hf=LlamaForCausalLM(cfg).to(torch.bfloat16).eval(); w=ResidentWeights(hf.state_dict())
        with make(dtype=torch.bfloat16,layers=1,d=4,hot=6,logical=32) as r:
            scope=plan(3,32,72).bind(r)
            exe=Llama31DecodeExecutor(cfg,w,kv_cache=r,top_k=3,requestwise_linear=True)
            model=ResidentCPUModelRuntime(w)
            opts=dict(max_batch_size=3,prefill_chunk_tokens=32,max_active=3,max_context_tokens=72)
            with self.assertRaises(ValueError):ContinuousBatchScheduler(r,exe,model,**opts)
            from layer_streaming.backend_plan import resolve_backend_plan
            from dataclasses import replace
            for invalid in (resolve_backend_plan(cfg,"run",device="cpu"),
                            resolve_backend_plan(cfg,"serve",device="cpu",plan_only=True),
                            resolve_backend_plan(cfg,"serve",device="cuda:0",plan_only=True),
                            resolve_backend_plan(cfg,"serve",device="cpu",decode="reference_paged_exact")):
                with self.assertRaises(ValueError):scope.bind_service(invalid,exe,model)
            live=resolve_backend_plan(cfg,"serve",device="cpu")
            from layer_streaming.adapter import LlamaModelAdapter
            from layer_streaming.model_contracts import TIERED_DENSE_RAGGED_RESEARCH
            facts=LlamaModelAdapter().declare_research_batch_model(cfg)
            self.assertIn(TIERED_DENSE_RAGGED_RESEARCH,facts.decode_providers)
            # Same model, dimensions, executor and BF16. Only the model-owned
            # research permission changes. Neither empty nor Native alone can
            # authorize a physical Tiered route.
            for narrow in ((),("native_flash_sdpa_decode_varlen_research",),("tiered_streaming_exact_torch",)):
                with patch.object(LlamaModelAdapter,"declare_research_batch_model",return_value=replace(facts,decode_providers=narrow)):
                    with self.assertRaisesRegex(ValueError,"provider declaration"):
                        scope.bind_service(live,exe,model)
            binding=scope.bind_service(live,exe,model)
            self.assertEqual(binding.as_dict()["research_provider"],TIERED_DENSE_RAGGED_RESEARCH)
            with patch.object(LlamaModelAdapter,"declare_research_batch_model",return_value=replace(facts,decode_providers=())):
                with self.assertRaisesRegex(ValueError,"provider declaration"):
                    ContinuousBatchScheduler(r,exe,model,schedule_binding=binding,**opts)
            self.assertEqual(binding.as_dict()["compute_provider"],"tiered_streaming_exact_torch")
            self.assertFalse(binding.as_dict()["production"])
            with self.assertRaises(ValueError):
                ContinuousBatchScheduler(r,exe,model,schedule_binding=replace(binding),**opts)
            sched=ContinuousBatchScheduler(r,exe,model,schedule_binding=binding,**opts)
            sampler=SamplingConfig(top_k=3,max_new_tokens=5)
            prompts={7:(1,2,5),9:(3,7,11,15),11:(6,10,12,17,22)}
            widths=[]
            orig=r._tier_streaming_attention.execute_ragged_dense
            def tick(req,*args,**kwargs):
                widths.append((tuple(req.batch_view.request_ids),req.batch_view.host_query_lengths))
                return orig(req,*args,**kwargs)
            try:
                with patch.object(r._tier_streaming_attention,"execute_ragged_dense",side_effect=tick),torch.inference_mode():
                    for i,ids in list(prompts.items())[:2]:sched.submit(i,ids,sampler)
                    sched.step()
                    sched.submit(11,prompts[11],sampler)
                    for _ in range(18):
                        sched.step()
                        if all(x.status=='finished' for x in sched.requests.values()):break
                    self.assertTrue(any(len(ids)>=2 and all(q==1 for q in lens) for ids,lens in widths),widths)
                    self.assertEqual(model.calls,len(widths))
                    for i,ids in prompts.items():
                        self.assertEqual(sched.requests[i].status,"finished")
                        for token in sched.requests[i].generated:
                            expected=int(hf(torch.tensor([ids])).logits[0,-1].argmax())
                            self.assertEqual(token,expected);ids=(*ids,token)
                    self.assertEqual(r.page_pool.allocated_pages,0)
            finally:
                sched.close();exe.close()

    def test_multi_layer_membership_stable_and_partial_commit_is_quarantined(self):
        with make() as r:
            scope=plan().bind(r)
            rows=tuple(r.create_request(48,request_id=i) for i in (29,18,7))
            payload=torch.ones(3,2,8,dtype=r.dtype)
            r.append(rows,0,payload,payload,(1,1,1))
            with self.assertRaisesRegex(KVLifecycleError,"membership"):
                r.append((rows[2],rows[1],rows[0]),1,payload,payload,(1,1,1))
            self.assertIsNone(scope.poisoned)
            original=r.ownership.commit
            def injected(st):
                if st is rows[1]: raise RuntimeError("second owner cannot commit")
                return original(st)
            with patch.object(r.ownership,"commit",side_effect=injected):
                with self.assertRaisesRegex(RuntimeError,"second owner"):r.append(rows,1,payload,payload,(1,1,1))
            self.assertEqual(rows[0].sequence_length,1)
            self.assertEqual(rows[1].sequence_length,0)
            with self.assertRaises(KVLifecycleError):r.request(rows[0].request_id)
            with self.assertRaises(KVLifecycleError):
                r.attend((rows[0],),0,torch.zeros(1,4,8,dtype=r.dtype),(1,))
            for st in rows:r.release(st)
            self.assertEqual(r.page_pool.allocated_pages,0)

    def test_unproved_failure_prevents_release_and_rethrows_original_writer(self):
        with make() as r:
            scope=plan().bind(r)
            rows=tuple(r.create_request(32) for _ in range(2))
            x=torch.zeros(2,2,8,dtype=r.dtype)
            with patch.object(r.kv_kernel_backend,"append_kv",side_effect=RuntimeError("writer")):
                with patch.object(scope,"drain_for_cleanup",side_effect=RuntimeError("not proven")):
                    with self.assertRaisesRegex(RuntimeError,"writer") as caught:r.append(rows,0,x,x,(1,1))
                    self.assertIs(caught.exception,scope.poisoned[1])
                    self.assertTrue(any(str(err)=="not proven" for err in caught.exception.kv_cleanup_errors))
                    before=r.page_pool.allocated_pages
                    self.assertGreater(before,0)
                    with self.assertRaises(RuntimeError):r.release(rows[0])
                    with self.assertRaises(RuntimeError):r.close()
                    self.assertEqual(r.page_pool.allocated_pages,before)
            r.close()
            self.assertEqual(r.page_pool.allocated_pages,0)

    def test_event_owner_and_handles_associated_at_submission_mock_only(self):
        from types import SimpleNamespace
        from layer_streaming.kv import execution
        # No CUDA API/device is accessed: inject a local fake module only.
        owner=Mock()
        device=SimpleNamespace(type="cuda")
        fake=SimpleNamespace(cuda=Mock())
        event=fake.cuda.Event.return_value
        fake_stream=object()
        fake.cuda.current_stream.return_value=fake_stream
        owner._fence.return_value.operation_id="receipt-1"
        result=SimpleNamespace(provider_metrics={})
        coordinator=SimpleNamespace(runtime=SimpleNamespace(device=device,ownership=owner))
        with patch.object(execution,"torch",fake):
            f=execution.KVExecutionCoordinator._attention_completion_fence(coordinator,result,"tiered",
                    request_ids=("r9","r2"),source_handles=("p2","p5","p3"))
        event.record.assert_called_once_with(fake_stream)
        owner._fence.assert_called_once_with("tiered",cuda_event=event,request_id=("r9","r2"),
                                              source_handles=("p2","p5","p3"))
        self.assertIs(f,owner._fence.return_value)
        self.assertEqual(result.provider_metrics["attention_completion_fence_id"],"receipt-1")

    def test_returned_compute_cannot_replay_on_event_registration_or_diagnostics_error(self):
        for phase in ("completion_event","completion_registration","diagnostic_publication"):
            with self.subTest(phase=phase), make() as r:
                scope=plan().bind(r)
                rows=tuple(r.create_request(16,request_id=i) for i in (8,4,6))
                x=torch.ones(3,2,8,dtype=r.dtype); q=torch.ones(3,4,8,dtype=r.dtype)
                for layer in range(r.layer_count):r.append(rows,layer,x,x,(1,1,1))
                fault=RuntimeError(phase)
                if phase=="completion_event":
                    target=(r.execution,"_attention_completion_fence"); hook=Mock(side_effect=fault)
                elif phase=="completion_registration":
                    target=(r.ownership,"_remember_fence"); hook=Mock(side_effect=fault)
                else:
                    target=(r._metrics,"record_attention_execution"); orig=r._metrics.record_attention_execution
                    def hook(**kw):
                        if kw.get("emit_route",True):raise fault
                        return orig(**kw)
                with patch.object(*target,side_effect=hook), patch.object(r._tier_streaming_attention,"execute_ragged_dense",
                        wraps=r._tier_streaming_attention.execute_ragged_dense) as compute:
                    with self.assertRaisesRegex(RuntimeError,phase):r.attend(rows,0,q,(1,1,1))
                    self.assertEqual(compute.call_count,1)
                    with self.assertRaises(KVLifecycleError):r.attend(rows,0,q,(1,1,1))
                    with self.assertRaises(KVLifecycleError):r.create_request(4)
                    self.assertEqual(compute.call_count,1)
                rec=scope.failed_attention
                self.assertEqual(rec["request_ids"],(8,4,6))
                self.assertEqual(len(rec["handles"]),3);self.assertIs(rec["error"],fault)
                self.assertEqual(rec["phase"],phase)
                self.assertEqual(sum(v for k,v in r._metrics._attention_executions.items() if k[3]=="failed"),1)
                r.close();self.assertEqual(r.page_pool.allocated_pages,0)

    def test_late_registered_failure_and_query_error_quarantine_group_not_normal_pending(self):
        class FakeEvent:
            ready=False
            error=None
            def query(self):
                if self.error:raise self.error
                return self.ready
            def synchronize(self):
                if not self.ready:raise RuntimeError("not completed")
        for mode in ("ordinary","late","query_error"):
            with self.subTest(mode=mode), make() as r:
                scope=plan().bind(r);sts=tuple(r.create_request(16,request_id=i) for i in (7,42))
                x=torch.ones(2,2,8,dtype=r.dtype);q=torch.ones(2,4,8,dtype=r.dtype)
                for layer in range(r.layer_count):r.append(sts,layer,x,x,(1,1))
                event=FakeEvent();handles=tuple(st.block_table.handles[0] for st in sts)
                fence=r.ownership._fence("attention_tiered_call",request_id=(7,42),source_handles=handles,cuda_event=event)
                with patch.object(r.execution,"_attention_completion_fence",return_value=fence):
                    r.attend(sts,0,q,(1,1))
                self.assertFalse(r.confirm_attention_execution(fence.operation_id))
                self.assertIsNone(scope.poisoned)
                self.assertIs(scope._pending_groups[fence.operation_id][0],fence)
                if mode=="ordinary":
                    event.ready=True
                    self.assertTrue(r.confirm_attention_execution(fence.operation_id))
                    self.assertFalse(scope._pending_groups)
                    r.create_request(8,request_id=11)
                    continue
                if mode=="late":fence.mark_failed(RuntimeError("late"))
                else:event.error=RuntimeError("cannot query")
                self.assertFalse(r.confirm_attention_execution(fence.operation_id))
                self.assertIs(scope.failed_attention["fence"],fence)
                self.assertEqual(scope.failed_attention["handles"],handles)
                self.assertEqual(scope.failed_attention["request_ids"],(7,42))
                with patch.object(r._tier_streaming_attention,"execute_ragged_dense") as compute:
                    with self.assertRaises(KVLifecycleError):r.create_request(24,request_id=11)
                    with self.assertRaises(KVLifecycleError):r.append(sts,0,x,x,(1,1))
                    with self.assertRaises(KVLifecycleError):r.attend(sts,0,q,(1,1))
                    compute.assert_not_called()
                with patch.object(scope,"drain_for_cleanup",side_effect=RuntimeError("still unproven")):
                    with self.assertRaises(RuntimeError):r.release(sts[0])
                    self.assertEqual(r.page_pool.allocated_pages,2)
                r.close();self.assertEqual(r.page_pool.allocated_pages,0)
