"""Independent physical + logical state transaction failure and concurrency witnesses."""
import threading
import unittest
from unittest.mock import patch
from layer_streaming.state_resources import StateCoordinator,StateSpec
from tests.test_qwen4_physical_state import pool,data

def setup_group(width=3):
    p=pool(width*4); c=StateCoordinator((StateSpec("p",per_unit=1,unit_tokens=2),),{"p":width*4})
    leases=tuple(c.reserve(40+i,6) for i in range(width))
    batch,_=c.begin_batch((l,0,i%3+1) for i,l in enumerate(leases))
    return p,c,leases,batch

class GroupIndependent(unittest.TestCase):
    def test_group_wait_holds_every_owner_and_advances_once(self):
        p,c,ls,b=setup_group(5);g=p.begin_batch(b);g.mark_submitted();c.mark_batch_submitted(b)
        for t in g.transactions:
            for layer in (1,3):
                k=data(0,t.step.stop,layer);t.append(layer,k,k+2)
        pending=threading.Event();go=threading.Event();done=[];errors=[]
        def wait():
            pending.set()
            if not go.wait(5):raise AssertionError("proof wait timed out")
        def worker():
            try:c.publish_batch(b,ls,wait=lambda:g.commit(wait))
            except BaseException as e:errors.append(str(e))
            else:done.append(True)
        thread=threading.Thread(target=worker);thread.start()
        try:
            self.assertTrue(pending.wait(5))
            self.assertEqual([c.position(l) for l in ls],[0]*len(ls))
            for l in ls:
                with self.assertRaises(RuntimeError):p.release(l)
                with self.assertRaises(RuntimeError):c.release(l)
            with self.assertRaises(RuntimeError):g.commit(lambda:None)
            with self.assertRaises(RuntimeError):c.abort_batch_staged(b)
        finally:go.set();thread.join(5)
        self.assertFalse(thread.is_alive());self.assertEqual(errors,[]);self.assertEqual(done,[True])
        self.assertEqual([c.position(l) for l in ls],[s.stop for s in b.steps])
        for l in ls:p.release(l);c.release(l)
        self.assertEqual(c.snapshot()["owners"],0);self.assertEqual(p.snapshot()["allocated_pages"],0);p.close()

    def test_failed_joint_fence_retains_all_members_no_new_reservations(self):
        p,c,ls,b=setup_group(5);g=p.begin_batch(b)
        c.mark_batch_submitted(b);g.mark_submitted()
        for t in g.transactions:
            for layer in (1,3):
                k=data(t.step.start,t.step.stop,layer);t.append(layer,k,k+50)
        def fail():raise RuntimeError("injected completion failure")
        with self.assertRaisesRegex(RuntimeError,"injected completion failure"):
            c.publish_batch(b,[object() for _ in ls],wait=lambda:g.commit(fail))
        self.assertEqual(set(c.snapshot()["quarantined"]),{l.request_id for l in ls})
        for l in ls:
            with self.assertRaises(RuntimeError):p.release(l)
            with self.assertRaises(RuntimeError):c.release(l)
        with self.assertRaises(RuntimeError):c.reserve(99,2)
        with self.assertRaises(RuntimeError):p.close()

    def test_failed_staging_group_does_not_leave_new_physical_owner(self):
        p,c,ls,b=setup_group();original=p.begin;calls=[]
        def partial(step):
            calls.append(step)
            if len(calls)==2:raise RuntimeError("injected staging failure")
            return original(step)
        with patch.object(p,"begin",side_effect=partial),self.assertRaisesRegex(RuntimeError,"injected staging failure"):
            p.begin_batch(b)
        c.abort_batch_staged(b)
        self.assertEqual(p.snapshot()["allocated_pages"],0)
        # Caller never received an initialized physical transaction; no hidden owner should block pool.close.
        p.close()
        for l in ls:c.release(l)

    def test_failed_third_staging_preserves_existing_history_at_same_generation(self):
        import torch
        p=pool(12);c=StateCoordinator((StateSpec("p",per_unit=1,unit_tokens=2),),{"p":12})
        ls=tuple(c.reserve(i,6) for i in range(3));a=ls[0]
        st,_=c.begin(a,0,2);tx=p.begin(st);c.mark_submitted(st);tx.mark_submitted()
        original_refs=tx.refs
        for layer in (1,3):tx.append(layer,data(0,2,layer),data(0,2,100+layer))
        c.publish(st,'prior',wait=lambda:tx.commit(lambda:None))
        batch,_=c.begin_batch(((a,2,1),(ls[1],0,3),(ls[2],0,2)))
        original=p.begin;calls=[]
        def stage(step):
            calls.append(step)
            if len(calls)==3:raise RuntimeError("injected third row staging failure")
            return original(step)
        with patch.object(p,'begin',side_effect=stage),self.assertRaisesRegex(RuntimeError,'third row'):
            p.begin_batch(batch)
        c.abort_batch_staged(batch)
        self.assertEqual(p.snapshot()['allocated_pages'],1)
        self.assertEqual(c.position(a),2)
        st,payload=c.begin(a,2,1);self.assertEqual(payload,'prior');xt=p.begin(st)
        self.assertEqual(xt.refs[:1],original_refs)
        c.mark_submitted(st);xt.mark_submitted()
        for layer in (1,3):
            xt.append(layer,data(2,3,layer),data(2,3,100+layer))
            k,v=xt.read(layer)
            self.assertTrue(torch.equal(k,data(0,3,layer)) and torch.equal(v,data(0,3,100+layer)))
        c.publish(st,'restored',wait=lambda:xt.commit(lambda:None))
        p.release(a);p.close()
        for l in ls:c.release(l)
