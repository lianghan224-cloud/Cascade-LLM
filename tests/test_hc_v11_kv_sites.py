"""v1.1 CPU behavior and boundary negatives. No CUDA receipts."""
import unittest
from dataclasses import replace
from types import SimpleNamespace as NS
from unittest.mock import patch
import torch
from layer_streaming.attention.paged import native_varlen_research as nv, reference
from layer_streaming.attention.paged.dispatcher import default_paged_registry
from layer_streaming.kv.api import FixedBatchKVCache
from layer_streaming.kv.errors import KVLifecycleError, KVUnsupportedError
from layer_streaming.kv.selection import LogicalKVBlockId, QuestCPUIndex, QuestFlatSelection, TorchTensorizedQuestScorer
from layer_streaming.kv.selection.rgkv_index import RGKVIndex
from layer_streaming.kv_policy import KVPolicy
from tests.test_fixed_batch_kv import runtime
from tests.test_gather_sdpa_absolute_positions import fixture
from tests.test_native_varlen_research import plan

class KVSiteBoundaries(unittest.TestCase):
    def test_05_speculative_suffix_and_wrong_owner(self):
        with runtime(8) as r, runtime(8) as other:
            st,wrong=r.create_request(64),other.create_request(64)
            for obj,s in ((r,st),(other,wrong)):
                x=torch.arange(80,dtype=torch.float16).reshape(20,1,4)
                obj.append((s,),0,x,x,(20,))
            for start,n in ((16,-1),(-1,4),(17,4),(16,-.25),(16,True)):
                with self.subTest(start=start,n=n):
                    before=st.version,st.sequence_length,tuple(st.block_table.handles)
                    with self.assertRaises((ValueError,TypeError)):r.commit_speculative(st,start,n)
                    self.assertEqual(before,(st.version,st.sequence_length,tuple(st.block_table.handles)))
            with self.assertRaises((ValueError,RuntimeError,KeyError)):r.commit_speculative(wrong,16,0)
            self.assertEqual(wrong.sequence_length,20)
            r.commit_speculative(st,16,4);r.commit_speculative(st,16,0)
            self.assertEqual((st.sequence_length,len(st.block_table.handles)),(16,1))

    def test_06_rgkv_empty_stale_and_nonuniform_tail(self):
        ix=RGKVIndex();base=torch.tensor([[[1.,4.]],[[6.,-2.]]])
        item=ix.build_page(4,base,data_epoch=3)
        for page,tail,epoch in ((4,base[:0],4),(4,base[:1],3),(8,base[:1],4)):
            with self.subTest(page=page,epoch=epoch),self.assertRaises((RuntimeError,ValueError,KeyError)):
                ix.append(page,tail,data_epoch=epoch)
        self.assertIs(item,ix.get(4))
        more=base[1:]+7;after=ix.append(4,more,data_epoch=4);x=torch.cat((base,more))
        torch.testing.assert_close(after.values,torch.stack((x.amin(0),x.amax(0),x.mean(0))))
        self.assertEqual((after.valid_tokens,after.data_epoch,ix.append_updates),(3,4,1))

    def test_07_hot_page_copy_boundaries(self):
        from tests.test_gpu_hot_cache import GPUHotKVCacheTest
        _,_,cache=GPUHotKVCacheTest().make_pages(count=4)
        try:
            cache.keys.fill_(-20);cache.values.fill_(-50)
            cache.keys[:,0].fill_(2);cache.values[:,0].fill_(17)
            for args in ((0,1,-1),(0,1,5),(-1,1,0),(0,4,1),(0,1,-.25)):
                with self.subTest(args=args),self.assertRaises((ValueError,IndexError,TypeError)):
                    cache.copy_page(*args)
            cache.copy_page(0,1,0);self.assertTrue(torch.all(cache.keys[:,1]==-20))
            cache.copy_page(0,1,3);self.assertTrue(torch.all(cache.keys[:,1,:,:3]==2))
            self.assertTrue(torch.all(cache.values[:,1,:,3:]==-50))
            cache.copy_page(0,1,4);self.assertTrue(torch.all(cache.values[:,1]==17))
            self.assertEqual(cache.used_pages,0)
        finally:cache.close()

    def test_08_authority_layer_tail_epoch_handle(self):
        from tests.test_tensor_migration import TensorMigrationTest
        m,g,c,p,h,k=TensorMigrationTest().make_fixture()
        import copy
        stale=copy.copy(h);stale.generation+=1
        try:
            for layer,n,epoch,handle in ((0,-1,1,h),(0,5,1,h),(0,1,2,h),
                    (0,1,1,stale),(-1,1,1,h),(1,1,1,h),(0,-.2,1,h)):
                with self.subTest(layer=layer,n=n),self.assertRaises((TypeError,ValueError,KVLifecycleError)):
                    m.register_gpu_authority("other",layer,handle,n,epoch)
            self.assertEqual(len(m._records),1)
            self.assertEqual((m.record(k).valid_tokens,m.record(k).authority),(4,"gpu"))
            with self.assertRaises(KVLifecycleError):m.register_gpu_authority("block",0,h,4,1)
            q=p.allocate(owner_hint="other");p.activate(q,0);p.mark_data_updated(q,version=1)
            empty=m.register_gpu_authority("empty",0,q,0,1)
            self.assertEqual(m.record(empty).valid_tokens,0)
        finally:m.close();c.close();g.close()

    def test_16_page_local_absolute_cutoff(self):
        backend=reference.PageLocalSDPABackend()
        for pos,want,masked in ((16,33.,True),(17,34.,True),(18,35.,False)):
            req=fixture((19,(pos,),(1,)))
            with patch.object(reference.F,"scaled_dot_product_attention",wraps=reference.F.scaled_dot_product_attention) as op:
                out=backend.decode(req)
                self.assertTrue(torch.all(out.output==want),pos)
                self.assertEqual(op.call_args.kwargs["attn_mask"] is not None,masked)
        invalid=fixture((19,(18,),(0,1)))
        with self.assertRaisesRegex(ValueError,"query geometry"):
            backend.decode(replace(invalid,query=invalid.query[:,:1]))
        with self.assertRaises(KVUnsupportedError):backend.decode(fixture((19,(18,),(0,1))))
        with patch.object(reference.F,"scaled_dot_product_attention", wraps=reference.F.scaled_dot_product_attention) as op:
            for bad in (15,19):
                with self.subTest(position=bad),self.assertRaises(KVUnsupportedError):backend.decode(fixture((19,(bad,),(1,))))
            op.assert_not_called()

    def test_17_quest_rollback_bounds_identity(self):
        ix=QuestCPUIndex()
        meta={"logical_block_id":LogicalKVBlockId("m","s","b",0,1),"data_version":2}
        rows=[[1.,2.],[3.,4.]]; rec=ix.build(rows,meta)
        for n in (-1,3,-.2):
            with self.subTest(n=n),self.assertRaises((ValueError,TypeError)):ix.rollback(rec,n,3)
        with self.assertRaises(KVLifecycleError):ix.rollback(replace(rec),1,3)
        self.assertEqual(ix.rollback(rec,1,3).mean,(1.,2.))
        self.assertEqual(ix.rollback(rec,0,4).token_count,0)
        compact=ix.build_compact(torch.tensor(rows),dict(meta,data_version=5))
        with self.assertRaises(KVLifecycleError):ix.rollback(compact,1,6)
        self.assertEqual(ix.rollback(compact,2,6).data_version,6)

    def test_18_21_quest_multiowner_local_abi(self):
        with runtime(10) as r:
            states=tuple(r.create_request(64) for _ in range(2));counts=(33,40)
            x=torch.arange(sum(counts)*4,dtype=torch.float16).reshape(-1,1,4)
            r.append(states,0,x,x,counts);cpu=QuestFlatSelection(budget=1)
            flat=QuestFlatSelection(budget=1,scorer=TorchTensorizedQuestScorer())
            for impl in (cpu,flat):
                for st in states:impl.build_request_layer(r,st,0)
            batch=r.prepare_batch(states,(1,1),0);q=torch.ones(2,2,4)
            pref=r.prepare_batch(states,(2,1),0)
            self.assertTrue(flat.select(states,0,q.new_ones(3,2,4),pref).exact)
            many=cpu.select(states,0,q,batch)
            self.assertEqual(tuple(many.block_table_indptr.tolist()),(0,1,2))
            for row,st in enumerate(states):
                b=r.prepare_batch((st,),(1,),0)
                got=flat.select((st,),0,q[row:row+1],b)
                self.assertEqual(got.flat_page_ids.tolist(),many.flat_page_ids[row:row+1].tolist())
                self.assertEqual(got.flat_page_ids.tolist(),[st.block_table.handles[-1].page_id])
            one=r.prepare_batch((states[0],),(1,),0)
            for sts,view in ((states,one),((states[0],),batch)):
                with self.assertRaises((ValueError,RuntimeError,NotImplementedError)):flat._select_tensorized(sts,0,q,view)
            with self.assertRaises((ValueError,RuntimeError)):cpu.select(states[::-1],0,q,batch)
            with self.assertRaises((ValueError,RuntimeError)):flat.select((states[1],),0,q[:1],one)
            result=flat.scorer.select((states[0].request_id,0),q[:1],scored_budget=1,recent_window=0,page_size=16)
            with patch.object(flat.scorer,"select",return_value=replace(result,candidate_count=2)):
                with self.assertRaisesRegex(RuntimeError,"does not match"):flat.select((states[0],),0,q[:1],one)

    def test_35_37_disable_fixed_cache_in_dynamic_scheduler(self):
        from tests.test_hc_ragged_contract import HardcodeRaggedTest
        with patch.object(FixedBatchKVCache,"__init__",side_effect=AssertionError("fixed cache called")) as forbidden:
            HardcodeRaggedTest().test_real_cpu_scheduler_six_active_four_rows_and_15_plus_one()
            forbidden.assert_not_called()
        with runtime(4) as r:
            a,b=(r.create_request(32) for _ in range(2));cache=FixedBatchKVCache(r,(a,b))
            x=torch.ones(2,1,1,4,dtype=torch.float16)
            cache.append_only(0,x,x);self.assertEqual(cache._pending_phase,"prefill")
            cache.append_only(0,x,x);self.assertEqual(cache._pending_phase,"decode")
            xx=x.expand(-1,-1,2,-1)
            cache.append_only(0,xx,xx);self.assertEqual(cache._pending_phase,"prefill")
            with self.assertRaises(ValueError):cache.append_only(0,x[:1],x[:1])
            r.append((a,),0,x[0].transpose(0,1),x[0].transpose(0,1),(1,))
            with self.assertRaisesRegex(ValueError,"different sequence"):cache.sequence_length()

    def test_45_46_scoped_varlen_and_ragged_prefill(self):
        self.assertNotIn(nv.NAME,default_paged_registry().list())
        old,new=(plan(**kw) for kw in ({},{"max_prefill_tokens":8,"max_prefill_batch_tokens":12}))
        for bound in (old,new):
            b=bound.registry().get(nv.NAME).attention_backend
            self.assertEqual(b._bound_target().sm,"sm89")
            p=KVPolicy(attention_backend=nv.NAME,page_size=16,dtype="bf16")
            with patch.object(type(bound),"check_device") as device,patch.object(nv.abi,"native_varlen_flash_op",return_value="cpu-capture") as abi:
                self.assertEqual(b.validate_profile(p,nv.PREFILL,"cuda:0",bound.geometry),"cpu-capture")
                device.assert_called_once();abi.assert_called_once()
                with self.assertRaises(KVUnsupportedError):
                    b.validate_profile(replace(p,attention_backend="generic_cuda"),nv.PREFILL,"cuda:0",bound.geometry)
                self.assertEqual(abi.call_count,1)
            st=lambda i,s:NS(request_id=i,pending_append=None,sequence_length=s)
            b.admit_append([st(1,0)],(7,));b.admit_append([st(2,18),st(1,32),st(3,63)],(1,1,1))
            if bound is new:
                b.admit_append([st(1,0),st(2,16)],(7,5))
                with self.assertRaises(KVUnsupportedError):b.admit_append([st(1,0),st(2,16)],(8,5))
            else:
                with self.assertRaises(KVUnsupportedError):b.admit_append([st(1,0),st(2,16)],(7,5))
            with self.assertRaises(KVUnsupportedError):b.admit_append([st(1,12),st(1,16)],(1,1))
            with self.assertRaises(KVUnsupportedError):b.admit_append([st(1,64)],(1,))
