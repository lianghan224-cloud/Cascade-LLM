import unittest
import torch

from layer_streaming.qwen4_dispatch import pack_dispatch_indices


class PackDispatchCPUTests(unittest.TestCase):
    def check_reference(self, raw, e, cap, out=None):
        q,k=raw.shape
        plan=pack_dispatch_indices(raw,num_experts=e,top_k=k,max_query_tokens=cap,out=out)
        self.assertEqual(plan.expert_ids,tuple(sorted(set(raw.flatten().tolist()))))
        self.assertEqual(plan.payload.shape,(2*q*k,))
        self.assertTrue(plan.payload.is_contiguous())
        self.assertEqual((plan.payload.dtype,plan.payload.device.type),(torch.int64,"cpu"))
        self.assertEqual(plan.offsets[0],0);self.assertEqual(plan.offsets[-1],q*k)
        rebuilt=torch.full_like(raw,-1)
        for j,eid in enumerate(plan.expert_ids):
            got=plan.group(j);want=torch.where(raw.T==eid)
            self.assertTrue(torch.equal(want[0],got[0]));self.assertTrue(torch.equal(want[1],got[1]))
            self.assertEqual(len(got[0]),plan.offsets[j+1]-plan.offsets[j])
            self.assertGreater(len(got[0]),0)
            rebuilt[got[1],got[0]]=eid
        self.assertTrue(torch.equal(raw,rebuilt));return plan

    def test_exact_nonuniform_rows_and_unequal_expert_counts(self):
        raw=torch.tensor([[4,1,6],[2,4,1],[4,2,1],[2,0,4]])
        p=self.check_reference(raw,8,32)
        self.assertEqual(p.expert_ids,(0,1,2,4,6))
        self.assertEqual(p.offsets,(0,1,4,7,11,12))
        for x in (-1,True,1.0,5):
            with self.assertRaises(ValueError):p.group(x)

    def test_noncontiguous_rows_and_nonsorted_slots(self):
        raw=torch.tensor([[7,5,2,1],[1,7,4,6],[3,1,6,7]]).T
        self.assertFalse(raw.is_contiguous());self.check_reference(raw,8,4)
        backing=torch.tensor([[7,99,3,99],[3,99,7,99]])
        self.check_reference(backing[:,::2],8,2)

    def test_max_shape_and_all_tokens_reuse_experts(self):
        for q,k,e in [(1,1,1),(1,8,256),(32,8,256),(32,8,8)]:
            raw=torch.tensor([[(slot*3+i)%e for slot in range(k)] for i in range(q)])
            self.check_reference(raw,e,32)

    def test_seeded_differential_and_order_sensitive_weighted_combine(self):
        g=torch.Generator(device="cpu").manual_seed(954)
        for q,k,e in [(2,3,11),(15,4,17),(32,8,256)]:
            raw=torch.stack([torch.randperm(e,generator=g)[:k] for _ in range(q)])
            weights=torch.randn(q,k,generator=g);values=torch.randn(q,3,generator=g)
            p=self.check_reference(raw,e,q);before=torch.zeros_like(values);after=before.clone()
            for j,eid in enumerate(p.expert_ids):
                s,t=torch.where(raw.T==eid);ss,tt=p.group(j)
                before.index_add_(0,t,(values[t]+eid)*weights[t,s,None])
                after.index_add_(0,tt,(values[tt]+eid)*weights[tt,ss,None])
            self.assertTrue(torch.equal(before,after))

    def test_active_prefix_outviews_and_sparse_id_space(self):
        raw=torch.tensor([[2**48,1],[1,2**48]],dtype=torch.int64)
        out=torch.full((20,),-77,dtype=torch.int64)
        p=self.check_reference(raw,2**52,2,out=out)
        self.assertEqual(out.data_ptr(),p.payload.data_ptr());self.assertTrue((out[8:]==-77).all())
        self.assertEqual(p.group(0)[0].untyped_storage().data_ptr(),out.untyped_storage().data_ptr())

    def test_invalid_values_or_duplicate_row_never_write_output(self):
        out=torch.full((12,),71,dtype=torch.int64)
        for raw in [torch.tensor([[1,-1]]),torch.tensor([[1,4]]),torch.tensor([[1,1]])]:
            with self.assertRaises(ValueError):pack_dispatch_indices(raw,num_experts=4,top_k=2,max_query_tokens=1,out=out)
        self.assertTrue((out==71).all())

    def test_type_geometry_and_device_guards(self):
        raw=torch.tensor([[1,0]]);kw=dict(num_experts=3,top_k=2,max_query_tokens=3)
        for bad in (raw.float(),raw.bool(),raw.short(),raw.int(),raw.bfloat16(),raw.flatten(),
                    raw.unsqueeze(0),raw[:0],raw.to_sparse(),[[1,0]],torch.empty((1,2),device="meta",dtype=torch.long)):
            with self.assertRaises(ValueError):pack_dispatch_indices(bad,**kw)
        for key in kw:
            for value in (False,0,-1,1.5,2**64):
                with self.assertRaises(ValueError):pack_dispatch_indices(raw,**dict(kw,**{key:value}))
        for other in (dict(top_k=1),dict(num_experts=1)):
            with self.assertRaises(ValueError):pack_dispatch_indices(raw,**dict(kw,**other))
        with self.assertRaises(ValueError):pack_dispatch_indices(raw.expand(4,2),**kw)

    def test_invalid_output_rejects_before_mutating_source(self):
        big=torch.arange(20);raw=big[:2].reshape(1,2);orig=big.clone()
        for out in (torch.zeros(4),torch.zeros(3,dtype=torch.long),torch.empty((4,),device="meta",dtype=torch.long),
                    torch.ones((2,2),dtype=torch.long),torch.ones(10,dtype=torch.long)[::2],big[8:]):
            with self.assertRaises(ValueError):
                pack_dispatch_indices(raw,num_experts=2,top_k=2,max_query_tokens=1,out=out)
        self.assertTrue(torch.equal(big,orig))

    def test_partially_overlapping_external_buffers_rejected(self):
        from array import array
        backing=array("q",range(20));raw=torch.frombuffer(backing,dtype=torch.int64,count=4,offset=8).reshape(2,2)
        out=torch.frombuffer(backing,dtype=torch.int64,count=10,offset=16);old=raw.clone()
        self.assertNotEqual(raw.untyped_storage().data_ptr(),out.untyped_storage().data_ptr())
        with self.assertRaises(ValueError):
            pack_dispatch_indices(raw,num_experts=8,top_k=2,max_query_tokens=2,out=out)
        self.assertTrue(torch.equal(raw,old))
