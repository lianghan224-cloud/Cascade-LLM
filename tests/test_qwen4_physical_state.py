import unittest
import torch
from layer_streaming.qwen4_paged_state import QSAPagePool
from layer_streaming.state_resources import Lease,Step,StateCoordinator,StateSpec


def pool(n=4):
    return QSAPagePool(("linear_attention","indexed_attention")*2,pages=n,page_size=2,
                       kv_heads=2,head_dim=1,dtype=torch.float32,device="cpu")


def data(start,stop,off=0):
    return torch.arange(start*2,stop*2,dtype=torch.float32).reshape(1,-1,2,1)+off


def fill(p,lease,start,stop,off=0):
    tx=p.begin(Step(lease,start,stop)); tx.mark_submitted()
    for layer in (1,3):
        k=data(start,stop,off+layer)
        tx.append(layer,k,k+50)
    return tx


class PhysicalStates(unittest.TestCase):
    def test_ragged_group_physical_pages_and_state_publish(self):
        c=StateCoordinator([StateSpec("physical_pages",per_unit=1,unit_tokens=2)],
                           {"physical_pages":12})
        p=pool(12)
        leases=[c.reserve(i,6) for i in range(3)]
        batch,_=c.begin_batch(zip(leases,(0,0,0),(1,3,5)))
        group=p.begin_batch(batch)
        with self.assertRaises(RuntimeError):
            group.transactions[0].mark_submitted()
        c.mark_batch_submitted(batch);group.mark_submitted()
        for i,tx in enumerate(group.transactions):
            for layer in (1,3):
                k=data(tx.step.start,tx.step.stop,i*100+layer)
                tx.append(layer,k,k+50)
                self.assertTrue(torch.equal(tx.read(layer)[0],k))
        waits=[]
        c.publish_batch(batch,(1,2,3),wait=lambda:group.commit(lambda:waits.append(True)))
        self.assertEqual(waits,[True])
        self.assertEqual([c.position(l) for l in leases],[1,3,5])
        self.assertEqual(p.snapshot()["allocated_pages"],6)
        for lease in leases:
            p.validate_release(lease);c.validate_release(lease)
            p.release(lease);c.release(lease)
        self.assertEqual(p.snapshot()["allocated_pages"],0)
        self.assertEqual(c.snapshot()["owners"],0)

    def test_batch_submission_mark_failure_retains_prepared_pages(self):
        c=StateCoordinator([StateSpec("physical_pages",per_unit=1,unit_tokens=2)],
                           {"physical_pages":4})
        a,b=c.reserve(1,2),c.reserve(2,2)
        batch,_=c.begin_batch(((a,0,1),(b,0,2)))
        p=pool(4); group=p.begin_batch(batch)
        c.mark_batch_submitted(batch)
        error=RuntimeError("page submission mark uncertain")
        group.quarantine(error);c.quarantine_batch(batch,error)
        group.quarantine(error) # repeated cleanup never frees/re-marks
        self.assertEqual(set(p.snapshot()["quarantined"]),{1,2})
        self.assertEqual(p.snapshot()["allocated_pages"],2)
        self.assertEqual(set(c.snapshot()["quarantined"]),{1,2})
        for lease in (a,b):
            with self.assertRaises(RuntimeError):p.release(lease)
            with self.assertRaises(RuntimeError):c.release(lease)

    def test_ragged_group_capacity_and_fence_fail_closed(self):
        c=StateCoordinator([StateSpec("physical_pages",per_unit=1,unit_tokens=2)],
                           {"physical_pages":12})
        leases=[c.reserve(i,6) for i in range(3)]
        batch,_=c.begin_batch(zip(leases,(0,0,0),(1,3,5)))
        p=pool(5)
        with self.assertRaises(BufferError):
            p.begin_batch(batch)
        self.assertEqual(p.snapshot()["allocated_pages"],0)
        self.assertEqual(p.snapshot()["pending"],0)
        c.abort_batch_staged(batch)
        p=pool(6)
        batch,_=c.begin_batch(zip(leases,(0,0,0),(1,3,5)))
        group=p.begin_batch(batch)
        group.abort();c.abort_batch_staged(batch)
        self.assertEqual(p.snapshot()["allocated_pages"],0)
        batch,_=c.begin_batch(zip(leases,(0,0,0),(1,3,5)))
        group=p.begin_batch(batch); c.mark_batch_submitted(batch);group.mark_submitted()
        for tx in group.transactions:
            for layer in (1,3):
                k=data(tx.step.start,tx.step.stop,layer)
                tx.append(layer,k,k)
        def fail():
            raise TimeoutError("batch fence")
        with self.assertRaises(TimeoutError):
            c.publish_batch(batch,(None,)*3,wait=lambda:group.commit(fail))
        self.assertEqual(set(p.snapshot()["quarantined"]),{0,1,2})
        self.assertEqual(set(c.snapshot()["quarantined"]),{0,1,2})
        self.assertEqual(p.snapshot()["allocated_pages"],6)
        for lease in leases:
            with self.assertRaises(RuntimeError):
                p.release(lease)


    def test_noncontiguous_absolute_reads_and_two_live_owners(self):
        p=pool()
        a,b=Lease(4,1),Lease(8,2)
        t=fill(p,a,0,1); t.commit(lambda:None)
        t=fill(p,b,0,2,10); t.commit(lambda:None)
        t=fill(p,a,1,4)
        self.assertEqual([r.slot for r in t.refs],[0,2])
        for i in (1,3):
            k,v=t.read(i,[3,1,0])
            want=data(0,4,i)[:,[3,1,0]]
            self.assertTrue(torch.equal(k,want) and torch.equal(v,want+50))
        t.commit(lambda:None);p.release(a)
        t=fill(p,b,2,3,10)
        self.assertTrue(torch.equal(t.read(1)[0],data(0,3,11)))
        t.commit(lambda:None);p.release(b)
        self.assertEqual(p.snapshot()["allocated_pages"],0)

    def test_aborted_and_reused_page_rejects_prior_generation(self):
        p=pool(1);a=Lease(2,1);s=Step(a,0,1)
        t=p.begin(s);r=t.refs[0];t.abort();p.release(a)
        b=Lease(2,2);u=p.begin(Step(b,0,1))
        self.assertEqual(r.slot,u.refs[0].slot)
        self.assertGreater(u.refs[0].generation,r.generation)
        with self.assertRaises(ValueError): p._check(r,b)
        with self.assertRaises(RuntimeError): t.mark_submitted()
        u.abort();p.release(b)
        with self.assertRaises(ValueError): p.begin(s)

    def test_unknown_submission_cannot_abort_release_or_admit(self):
        p=pool();a=Lease(1,1);tx=fill(p,a,0,2)
        with self.assertRaises(RuntimeError): tx.abort()
        with self.assertRaises(RuntimeError): p.release(a)
        with self.assertRaises(TimeoutError): tx.commit(lambda: (_ for _ in ()).throw(TimeoutError("fence")))
        with self.assertRaises(RuntimeError): p.release(a)
        with self.assertRaises(RuntimeError): p.close()
        with self.assertRaises(RuntimeError): p.begin(Step(Lease(2,2),0,1))
        self.assertEqual(p.snapshot()["quarantined"],{1:"fence"})
        self.assertEqual(p.snapshot()["allocated_pages"],1)

    def test_incomplete_duplicate_wrong_layer_and_out_of_range_reject(self):
        p=pool();a=Lease(2,1);s=Step(a,0,1);tx=p.begin(s);tx.mark_submitted()
        k=data(0,1)
        with self.assertRaises(ValueError): tx.read(1)
        with self.assertRaises(ValueError): tx.append(0,k,k)
        tx.append(1,k,k)
        with self.assertRaises(ValueError): tx.append(1,k,k)
        with self.assertRaises(ValueError): tx.append(3,k.to(torch.bfloat16),k)
        with self.assertRaises(ValueError): tx.read(1,[1])
        with self.assertRaises(ValueError): tx.commit(lambda:None)
        tx.append(3,k,k);tx.commit(lambda:None);p.release(a)

    def test_failed_record_and_cleanup_remain_owned(self):
        p=pool();a=Lease(99,1);tx=fill(p,a,0,1)
        tx.quarantine(RuntimeError("record failed"),object())
        for _ in range(2):
            with self.assertRaises(RuntimeError): p.close()
        self.assertEqual(p.snapshot()["quarantined"],{99:"record failed"})

    def test_coordinator_no_release_before_join(self):
        q=StateCoordinator([StateSpec("state",fixed=1)],{"state":1})
        a=q.reserve(1,2);s,_=q.begin(a,0,1);q.mark_submitted(s)
        with self.assertRaises(RuntimeError): q.abort_staged(s)
        with self.assertRaises(RuntimeError): q.mark_submitted(s)
        with self.assertRaises(RuntimeError): q.validate_release(a)
        q.publish(s,{"x":1},wait=lambda:None)
        s,payload=q.begin(a,1,1)
        self.assertEqual(payload,{"x":1});q.abort_staged(s);q.release(a)
        self.assertEqual(q.snapshot()["owners"],0)

    def test_1000_commit_release_or_cancel_cycles(self):
        p=pool(2)
        for i in range(1000):
            a=Lease(i,i+1)
            if i%5:
                tx=fill(p,a,0,3)
                self.assertTrue(torch.equal(tx.read(3)[1],data(0,3,53)))
                tx.commit(lambda:None)
            else:
                p.begin(Step(a,0,3)).abort()
            p.validate_release(a);p.release(a);p.release(a)
            self.assertEqual((p.snapshot()["owners"],p.snapshot()["allocated_pages"]),(0,0))
        p.close();p.close()
        with self.assertRaises(RuntimeError):p.begin(Step(Lease(1,9999),0,1))

    def test_sparse_boundary_groups_and_unfilled_tail_in_shuffled_pool(self):
        kinds=("linear_attention",)*3+("indexed_attention",)
        p=QSAPagePool(kinds,pages=130,page_size=16,kv_heads=1,head_dim=1,dtype=torch.float32,device="cpu")
        a,b=Lease(1,1),Lease(2,2)
        for lease in (a,b):
            t=p.begin(Step(lease,0,1));t.mark_submitted()
            k=torch.zeros(1,1,1,1);t.append(3,k,k);t.commit(lambda:None)
        t=p.begin(Step(a,1,2053));t.mark_submitted()
        k=torch.arange(1,2053,dtype=torch.float32).reshape(1,-1,1,1);t.append(3,k,k+1)
        for n in range(2047,2054):
            first=4 if n>=2052 else 0
            ix=list(range(first,n))
            read=t.read(3,ix)[0].reshape(-1)
            self.assertTrue(torch.equal(read,torch.tensor(ix,dtype=torch.float32)))
        t.commit(lambda:None);p.release(a);p.release(b)

    def test_same_owner_page_alias_and_reordering_rejected_before_write(self):
        p=pool(2); owner=Lease(2,1); tx=p.begin(Step(owner,0,3)); original=tx.refs
        for bad in ((original[0],original[0]),tuple(reversed(original))):
            with self.assertRaises(AttributeError):tx.refs=bad
            tx._refs=bad
            with self.assertRaises(ValueError):tx.mark_submitted()
            self.assertEqual(p.snapshot()["allocated_pages"],2)
            tx._refs=original
        with self.assertRaises(ValueError):p._free_refs((original[0],original[0]),owner)
        with self.assertRaises(ValueError):p._free_refs(tuple(reversed(original)),owner)
        self.assertEqual(p.snapshot()["allocated_pages"],2)
        tx.abort();p.release(owner);self.assertEqual(p.snapshot()["allocated_pages"],0)
