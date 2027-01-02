"""Real CPU tensor/state and scheduler regressions; no CUDA or real checkpoint."""
import unittest
from dataclasses import replace
from unittest.mock import patch

import torch

from layer_streaming.batch_scheduler import ContinuousBatchScheduler
from layer_streaming.chat import SamplingConfig
from layer_streaming.state_resources import StateSpec, StateCoordinator, Lease, resource_demand
from layer_streaming.qualification import ExecutionIdentity, ProductionEvidence
from layer_streaming.qwen4_state_adapter import Qwen4ResearchCPU, qwen4_cpu_state_specs
from layer_streaming.qwen4_text_cpu import qwen4_text_logits_cpu


class SharedBatchStateTransactionTest(unittest.TestCase):
    def coordinator(self):
        return StateCoordinator((StateSpec("pages", per_unit=1, unit_tokens=4),),
                                {"pages": 12})

    def test_atomic_ragged_batch_commit_and_next_step(self):
        c = self.coordinator()
        leases = [c.reserve(i, 8) for i in range(5)]
        batch, old = c.begin_batch((lease, 0, i+1) for i, lease in enumerate(leases))
        self.assertEqual(old, (None,)*5)
        with self.assertRaisesRegex(ValueError, "batch owner"):
            c.mark_submitted(batch.steps[0])
        c.mark_batch_submitted(batch)
        checked = []
        def complete():
            checked.append(tuple(c.position(lease) for lease in leases))
            with self.assertRaises(RuntimeError):
                c.release(leases[2])
        c.publish_batch(batch, tuple(range(5)), wait=complete)
        self.assertEqual(checked, [(0,)*5])
        self.assertEqual([c.position(lease) for lease in leases], [1,2,3,4,5])
        follow, prior = c.begin_batch((lease,i+1,1) for i, lease in enumerate(leases))
        self.assertEqual(prior, tuple(range(5)))
        c.abort_batch_staged(follow)
        for lease in leases:
            c.release(lease)
        self.assertEqual(c.snapshot()["owners"], 0)
        self.assertEqual(c.snapshot()["used"], {"pages": 0})

    def test_invalid_group_is_all_or_none_and_fence_failure_quarantines_all(self):
        c = self.coordinator()
        a, b, d = (c.reserve(i, 8) for i in range(3))
        for invalid in (((a,0,1),(b,1,1)), ((a,0,1),(a,0,2)),
                        ((a,0,1),(d,0,9))):
            with self.assertRaises(ValueError):
                c.begin_batch(invalid)
        batch, _ = c.begin_batch(((a,0,1),(b,0,2),(d,0,3)))
        c.mark_batch_submitted(batch)
        with self.assertRaises(RuntimeError):
            c.abort_batch_staged(batch)
        def fail():
            raise RuntimeError("completion missing")
        with self.assertRaisesRegex(RuntimeError, "completion missing"):
            c.publish_batch(batch, (object(),object(),object()), wait=fail)
        self.assertEqual(set(c.snapshot()["quarantined"]), {0,1,2})
        self.assertEqual(c.snapshot()["used"], {"pages": 6})
        for lease in (a,b,d):
            with self.assertRaises(RuntimeError):
                c.release(lease)
        with self.assertRaises(RuntimeError):
            c.reserve(4,1)


class StateAccountingTest(unittest.TestCase):
    def setUp(self):
        self.co = StateCoordinator((StateSpec("pages", per_unit=1, unit_tokens=4),
                                    StateSpec("history", fixed=8)), {"pages": 2, "history": 12})

    def test_joint_capacity_and_single_generation_release(self):
        a = self.co.reserve(3, 4)
        before = self.co.snapshot()
        with self.assertRaises(BufferError):
            self.co.reserve(4, 4)
        self.assertEqual(self.co.snapshot(), before)
        with self.assertRaises(ValueError):
            self.co.release(Lease(a.request_id, a.generation))
        self.co.release(a)
        b = self.co.reserve(3, 5)
        self.assertGreater(b.generation, a.generation)
        with self.assertRaises(ValueError):
            self.co.release(a)
        self.assertEqual(self.co.position(b), 0)
        self.assertEqual(self.co.snapshot()["used"], {"pages": 2, "history": 8})

    def test_atomic_visibility_abort_and_fence_quarantine(self):
        a = self.co.reserve(3, 5)
        tx, old = self.co.begin(a, 0, 3)
        self.assertIsNone(old)
        with self.assertRaises(RuntimeError):
            self.co.release(a)
        self.co.abort_staged(tx)
        with self.assertRaises(ValueError):
            self.co.publish(tx, 8, wait=lambda: None)
        tx, old = self.co.begin(a, 0, 3)
        self.co.publish(tx, (1,2,3), wait=lambda: self.assertEqual(self.co.position(a), 0))
        tx, old = self.co.begin(a, 3, 1)
        self.assertEqual(old, (1,2,3))

        def fail():
            raise IOError("unknown fence")
        with self.assertRaises(IOError):
            self.co.publish(tx, (4,), wait=fail)
        self.assertEqual(self.co.snapshot()["quarantined"], {3: "unknown fence"})
        with self.assertRaises(RuntimeError):
            self.co.release(a)
        with self.assertRaises(RuntimeError):
            self.co.reserve(4, 1)
        with self.assertRaises(RuntimeError):
            self.co.begin(a, 3, 1)

    def test_wait_reentry_cannot_replace_outstanding_generation(self):
        c=self.co
        a=c.reserve(3,4)
        tx,_=c.begin(a,0,2)
        def wait():
            self.assertEqual(c.position(a),0)
            with self.assertRaisesRegex(RuntimeError,"publication"):
                c.abort_staged(tx)
            with self.assertRaisesRegex(RuntimeError,"publication"):
                c.publish(tx,123,wait=lambda:None)
            with self.assertRaisesRegex(RuntimeError,"in-flight"):
                c.release(a)
            with self.assertRaisesRegex(ValueError,"duplicate"):
                c.reserve(3,4)
        c.publish(tx,(5,6),wait=wait)
        self.assertEqual(c.position(a),2)
        nxt,old=c.begin(a,2,1)
        self.assertEqual(old,(5,6))
        c.abort_staged(nxt)
        c.release(a)

    def test_no_alias_after_cancel_or_stale_step(self):
        c = StateCoordinator((StateSpec("scalar", fixed=1),), {"scalar":2})
        a,b = c.reserve(5,4),c.reserve(6,4)
        x,_ = c.begin(a,0,2)
        c.publish(x, [5], wait=lambda: None)
        y, old = c.begin(b,0,1)
        self.assertIsNone(old)
        c.abort_staged(y)
        c.release(a)
        a2 = c.reserve(5,4)
        x2, old = c.begin(a2,0,1)
        self.assertIsNone(old)
        with self.assertRaises(ValueError):
            c.publish(x, [9], wait=lambda: None)
        c.abort_staged(x2)
        c.release(a2)
        c.release(b)
        self.assertEqual(c.snapshot()["used"], {"scalar":0})



class HybridSchedulerTest(unittest.TestCase):
    def setUp(self):
        from tests.test_qwen4_text_cpu import mini
        self.cfg,self.weights = mini()
        self.specs = qwen4_cpu_state_specs(self.cfg, dtype=torch.float32, page_size=4, workspace_bytes=8192)
        self.b = Qwen4ResearchCPU(self.cfg,self.weights,dtype=torch.float32,
                                  capacity=resource_demand(self.specs,16),workspace_bytes=8192,page_size=4,state_host_bytes=65536)
        self.opts = dict(max_active=1,max_batch_size=1,prefill_chunk_tokens=2,max_context_tokens=16,
                         hybrid_binding=self.b,hybrid_mode="research")

    def scheduler(self, **updates):
        return ContinuousBatchScheduler(None,self.b,self.b,**(self.opts | updates))

    def test_existing_scheduler_executes_real_cpu_prefill_decode(self):
        s=self.scheduler()
        cfg=SamplingConfig(top_k=1,max_new_tokens=2,temperature=0)
        s.submit(10,[2,5,7],cfg)
        s.submit(11,[5],cfg)
        self.assertEqual(s.step(),{10:None})
        self.assertEqual(s.requests[10].state.sequence_length,2)
        self.assertEqual(s.requests[11].status,"queued")
        row=[2,5,7]
        for i in range(2):
            expected=qwen4_text_logits_cpu(torch.tensor([row]),self.cfg,self.weights)[0,-1].argmax().item()
            self.assertEqual(s.step(),{10:expected})
            row.append(expected)
        self.assertEqual(s.requests[10].status,"finished")
        self.assertEqual(self.b.coordinator.snapshot()["owners"],0)
        self.assertEqual(s.admit(),[11])
        self.assertEqual(s.requests[11].state.sequence_length,0)
        s.cancel(11); s.close()
        self.assertFalse(any(self.b.coordinator.snapshot()["used"].values()))

    def test_config_weight_and_resource_identity(self):
        s = self.scheduler()
        with self.assertRaisesRegex(ValueError, "already belongs"):
            self.scheduler()
        self.cfg["text_config"]["layer_types"][0]="not-a-layer"
        self.weights["lm_head.weight"].fill_(float("nan"))
        s.submit(5,[2],SamplingConfig(top_k=1,max_new_tokens=1))
        self.assertEqual(list(s.step()),[5])
        self.b._c["hidden_size"] += 1
        with self.assertRaisesRegex(ValueError,"binding changed"):
            s.submit(6,[2],SamplingConfig(top_k=1,max_new_tokens=1))
        self.b._c["hidden_size"] -= 1
        self.b.coordinator.specs += (StateSpec("undeclared",fixed=1),)
        with self.assertRaisesRegex(ValueError,"binding changed"):
            s.submit(6,[2],SamplingConfig(top_k=1,max_new_tokens=1))
        self.assertEqual(self.b.coordinator.snapshot()["owners"],0)

    def test_partial_admit_rollback_queue_order(self):
        s=self.scheduler()
        cfg=SamplingConfig(top_k=1,max_new_tokens=2)
        s.submit(10,[2],cfg); s.submit(11,[1],cfg)
        with patch("layer_streaming.qwen4_state_adapter._RequestState",side_effect=MemoryError("mock fail")):
            with self.assertRaises(MemoryError):
                s.admit()
        self.assertFalse(any(self.b.coordinator.snapshot()["used"].values()))
        self.assertEqual([x.request_id for x in s.queued],[10,11])
        self.assertEqual(s.admit(),[10])
        s.close()

    def test_staged_cpu_exception_does_not_publish_partial_state(self):
        s=self.scheduler()
        s.submit(10,[2],SamplingConfig(top_k=1,max_new_tokens=2))
        with patch("layer_streaming.qwen4_state_adapter._compute",side_effect=RuntimeError("layer failed")):
            with self.assertRaisesRegex(RuntimeError,"layer failed"):
                s.step()
        self.assertEqual(s.requests[10].status,"cancelled")
        self.assertEqual(self.b.coordinator.snapshot()["owners"],0)
        s.close()

    def test_uncertain_completion_stops_admission_retains_owner(self):
        s=self.scheduler()
        s.submit(10,[2],SamplingConfig(top_k=1,max_new_tokens=2))
        original=self.b.quiesce
        calls=[]
        def quiesce():
            calls.append(1)
            if len(calls)==1:
                raise RuntimeError("ambiguous completion")
            original()
        with patch.object(self.b,"quiesce",side_effect=quiesce):
            with self.assertRaisesRegex(RuntimeError,"ambiguous completion"):
                s.step()
        self.assertEqual(s.shutdown_state,"close_failed")
        self.assertFalse(s.can_retry_cancel(10))
        self.assertEqual(self.b.coordinator.snapshot()["owners"],1)
        with self.assertRaisesRegex(RuntimeError,"closed"):
            s.submit(11,[2],SamplingConfig(top_k=1,max_new_tokens=2))
        with self.assertRaisesRegex(RuntimeError,"shutdown failed"):
            s.close()

    def test_queued_identity_drift_blocks_actual_admit_before_kv_or_work(self):
        from layer_streaming import qualification as q
        i=ExecutionIdentity(*(["a"*64]*12),"float32","text",4,16,16,(1,),8192)
        live=[i]
        ev=ProductionEvidence(i,*(["b"*64]*6))
        probe=lambda binding,executor,runtime: (live[0],lambda:live[0])
        # Test-only release catalog. Real runtime has no accepted entry.
        with patch.object(q,"_TRUSTED_PROBES",((type(self.b),probe),)),patch.object(q,"_APPROVED_PROFILES",(ev,)):
            s=self.scheduler(hybrid_mode="production")
            s.submit(10,[2],SamplingConfig(top_k=1,max_new_tokens=2))
            live[0]=replace(i,decode_route="e"*64)
            with self.assertRaisesRegex(ValueError,"identity changed"):
                s.admit()
            self.assertFalse(s.active)
            self.assertEqual(s.requests[10].status,"queued")
            self.assertEqual(self.b.coordinator.snapshot()["owners"],0)
            s.close()

    def test_production_and_undeclared_width_rejected_before_allocation(self):
        with self.assertRaisesRegex(ValueError,"no exact production qualification"):
            self.scheduler(hybrid_mode="production")
        with self.assertRaisesRegex(ValueError,"B1"):
            self.scheduler(max_active=2,max_batch_size=2)
        self.assertEqual(self.b.coordinator.snapshot()["owners"],0)



class QualificationTest(unittest.TestCase):
    def identity(self):
        return ExecutionIdentity(*(["a"*64]*12),"float32","text",4,16,8,(1,),8192)

    def test_no_wildcards_or_missing_evidence(self):
        i=self.identity()
        with self.assertRaises(ValueError):
            replace(i,placement="native")
        with self.assertRaises(ValueError):
            replace(i,widths=(1,True))
        with self.assertRaises(ValueError):
            ProductionEvidence(i,*([""]*6))

    def test_release_record_exact_match_for_every_axis(self):
        from layer_streaming import qualification as q
        i=self.identity()
        live=[i]
        class E: pass
        b=E()
        evidence=ProductionEvidence(i,*(["b"*64]*6))
        def probe(binding,executor,runtime):
            if not (b is binding is executor is runtime):
                raise ValueError("foreign execution instance")
            return live[0],lambda:live[0]
        with patch.object(q,"_TRUSTED_PROBES",((E,probe),)),patch.object(q,"_APPROVED_PROFILES",(evidence,)):
            target=q.require_hybrid_service(b,b,b,mode="production")
            target.check(context=16,prefill=8,widths=(1,))
            with self.assertRaisesRegex(ValueError,"exceeds"):
                target.check(context=17,prefill=8,widths=(1,))
            with self.assertRaisesRegex(ValueError,"exceeds"):
                target.check(context=16,prefill=8,widths=(2,))
            for ctx,pref,widths in ((True,1,(1,)),(-1,1,(1,)),(1,2,(1,)),(1,False,(1,)),(1,1,()),(1,1,(True,))):
                with self.assertRaisesRegex(ValueError,"invalid"):
                    target.check(context=ctx,prefill=pref,widths=widths)
            mutations=dict.fromkeys(("checkpoint","config","tokenizer","chat_template","source","software",
                                     "device","layer_geometry","state_layout","prefill_route","decode_route",
                                     "placement"),"c"*64)
            mutations.update(dtype="bfloat16",task="chat",page_size=8,max_context=32,
                             max_prefill=4,widths=(1,2),workspace_bytes=8193)
            for key,value in mutations.items():
                with self.subTest(key=key):
                    live[0]=replace(i,**{key:value})
                    with self.assertRaisesRegex(ValueError,"changed"):
                        target.check(context=1,prefill=1,widths=(1,))
                    with self.assertRaisesRegex(ValueError,"no exact"):
                        q.require_hybrid_service(b,b,b,mode="production")

    def test_real_weight_content_tokenizer_and_in_memory_mutation(self):
        from pathlib import Path
        import tempfile
        from safetensors.torch import save_file
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from transformers import PreTrainedTokenizerFast
        from layer_streaming.qualification import VerifiedCheckpointFrontend
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            tok=PreTrainedTokenizerFast(tokenizer_object=Tokenizer(WordLevel({"[UNK]":0},unk_token="[UNK]")),
                                        unk_token="[UNK]")
            tok.save_pretrained(root)
            tok=PreTrainedTokenizerFast.from_pretrained(root,local_files_only=True)
            (root/"config.json").write_text('{"model_type":"unittest"}')
            save_file({"w":torch.ones(1)},root/"model.safetensors")
            receipt=VerifiedCheckpointFrontend.capture(root,tok)
            receipt.verify()
            tok.chat_template="different"
            with self.assertRaisesRegex(ValueError,"live tokenizer"):
                receipt.verify()
            tok.chat_template=None
            save_file({"w":torch.zeros(1)},root/"model.safetensors")
            with self.assertRaisesRegex(ValueError,"checkpoint changed"):
                receipt.verify()



class AggregateBudgetTest(unittest.TestCase):
    def test_per_resource_fit_can_exhaust_shared_envelope(self):
        from layer_streaming.state_resources import BudgetGroup
        c=StateCoordinator((StateSpec("a",fixed=4), StateSpec("b",fixed=6)),
                           {"a":8,"b":12},groups=(BudgetGroup("host",("a","b"),21,shared=2),))
        a=c.reserve(1,1)
        before=c.snapshot()
        with self.assertRaises(BufferError):
            c.reserve(2,1)
        self.assertEqual(c.snapshot(),before)
        c.release(a)
        c.reserve(2,1)

    def test_persistent_metadata_matches_cpu_state_tensor_storage(self):
        from tests.test_qwen4_text_cpu import mini
        from layer_streaming.qwen4_text_cpu import _compute, _config
        from layer_streaming.qwen4_state_adapter import qwen4_cpu_persistent_specs
        config,w=mini()
        for dtype in (torch.float32, torch.bfloat16):
            specs=qwen4_cpu_persistent_specs(config,dtype=dtype,page_size=4)
            c=_config(config)
            n=5
            with torch.inference_mode():
                _,actual=_compute(torch.tensor([[2,5,3,7,9]]),c,w,{},0,dtype)
            by_kind={}
            def count(kind,v):
                by_kind[kind]=by_kind.get(kind,0)+v.untyped_storage().nbytes()
            for (idx,role),bufs in actual.items():
                if role=="ple":
                    names=("ngram_history","ple_conv")
                elif c["layer_types"][idx]=="linear_attention":
                    names=("conv_history","delta_recurrent")
                else:
                    names=("kv_backing","kv_backing","sparse_index","tail")
                for kind,value in zip(names,bufs,strict=True):
                    count(kind,value)
            reserved=resource_demand(specs,n)
            self.assertGreater(reserved["paged_kv"],0)
            self.assertEqual(set(by_kind),set(reserved)-{"paged_kv"})
            for kind,size in by_kind.items():
                self.assertLessEqual(2*size,reserved[kind],(kind,dtype))



class HybridEpochTest(unittest.TestCase):
    def test_same_store_reopened_after_file_replacement_cannot_continue_old_request(self):
        import tempfile
        from pathlib import Path
        from safetensors.torch import save_file
        from tests.test_qwen4_text_cpu import mini
        from layer_streaming.qwen4_text_weights import Qwen4TextTensorStore
        cfg,w=mini()
        with tempfile.TemporaryDirectory() as d:
            file=Path(d,"model.safetensors")
            save_file(w,file)
            store=Qwen4TextTensorStore(d,cfg)
            opts=dict(dtype=torch.float32,workspace_bytes=2048,page_size=4)
            with store:
                b=Qwen4ResearchCPU(cfg,store,**opts,capacity=resource_demand(
                    qwen4_cpu_state_specs(cfg,**opts),8),state_host_bytes=65536)
                s=ContinuousBatchScheduler(None,b,b,hybrid_binding=b,hybrid_mode="research",
                     prefill_chunk_tokens=1,max_batch_size=1,max_active=1,max_context_tokens=8)
                s.submit(2,[2,5,7],SamplingConfig(top_k=1,max_new_tokens=2))
                self.assertEqual(s.step(),{2:None})
            w["lm_head.weight"].neg_()
            save_file(w,file)
            with store, patch("layer_streaming.qwen4_state_adapter._compute",
                              side_effect=AssertionError("new weights were executed")):
                with self.assertRaisesRegex(ValueError,"store changed"):
                    s.step()
                self.assertEqual(s.requests[2].state.sequence_length,1)
            s.close()
            self.assertEqual(b.coordinator.snapshot()["owners"],0)

    def test_misrouted_live_lease_rejects_before_compute_or_release(self):
        from tests.test_qwen4_text_cpu import mini
        cfg,w=mini()
        opts=dict(dtype=torch.float32,workspace_bytes=2048,page_size=4)
        caps={k:v*2 for k,v in resource_demand(qwen4_cpu_state_specs(cfg,**opts),8).items()}
        b=Qwen4ResearchCPU(cfg,w,**opts,capacity=caps,state_host_bytes=65536)
        s=ContinuousBatchScheduler(None,b,b,hybrid_binding=b,hybrid_mode="research",
                 prefill_chunk_tokens=1,max_batch_size=1,max_active=1,max_context_tokens=8)
        one=s.submit(1,[2,5],SamplingConfig(top_k=1,max_new_tokens=2))
        s.admit()
        original=one.state
        two=b.create_request(4,2)
        one.state=two
        with patch("layer_streaming.qwen4_state_adapter._compute", side_effect=AssertionError("misrouted work")):
            with self.assertRaisesRegex(ValueError,"ownership mismatch"):
                s.step()
        self.assertEqual(original.sequence_length,0)
        self.assertEqual(two.sequence_length,0)
        self.assertEqual(b.coordinator.snapshot()["owners"],2)
        self.assertEqual(s.shutdown_state,"close_failed")
        self.assertFalse(s.can_retry_cancel(1))
