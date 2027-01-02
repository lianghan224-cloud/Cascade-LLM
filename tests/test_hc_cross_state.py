"""Independent CPU review controls. No network, GPU or external model."""
from types import SimpleNamespace
import unittest
from tests.test_pipeline_n_failure import FakeTransport,FakeKV
from layer_streaming.pipeline_n_runtime import serve_pipeline_batch_rank, pipeline_edges

class CrossState(unittest.TestCase):
    def test_worker_release_and_rollback_bind_to_admission_epoch(self):
        edges=pipeline_edges(2);controls,acks,_,_=edges
        class ObservedKV(FakeKV):
            def __init__(self):super().__init__();self.disposals=[]
            def release(self,st):
                self.disposals.append(len([e for e,_m in transport.sent if e==acks[0]]))
                super().release(st)
        # Same request admitted at epochs 0 and 2. Fresh command sequence, stale release intent.
        commands=[(1,0,7,16),(2,1,7,0),(1,2,7,16),(2,3,7,0),(5,4,7,0),(2,5,7,2),(5,6,9,5),(4,7,0,0)]
        transport=FakeTransport(controls[0],commands);kv=ObservedKV()
        errors=serve_pipeline_batch_rank(transport,*edges,SimpleNamespace(rank=1),None,None,None,kv)
        self.assertEqual(kv.disposals,[1,5]);self.assertEqual([n for _,n,_ in errors],[3,4])
        self.assertEqual([int(m.payload.item()) for e,m in transport.sent if e==acks[0]],[1,1,1,0,0,1,1,1])

    def test_old_epoch_without_protocol_upgrade_is_not_accepted_on_reused_id(self):
        edges=pipeline_edges(2);controls,acks,_,_=edges
        transport=FakeTransport(controls[0],[(1,0,7,16),(2,1,7,0),(1,2,7,16),(2,3,7,0),(4,4,0,0)])
        failures=serve_pipeline_batch_rank(transport,*edges,SimpleNamespace(rank=1),None,None,None,FakeKV())
        self.assertEqual([n for _,n,_ in failures],[3])
        self.assertEqual([int(m.payload.item()) for e,m in transport.sent if e==acks[0]],[1,1,1,0,1])

    def test_coordinator_rejects_previous_lease_and_quarantines_failed_rollback(self):
        from layer_streaming.pipeline_n_runtime import PipelineBatchRuntime
        rt=object.__new__(PipelineBatchRuntime)
        rt._owner_epochs={};rt.quarantined=False;commands=[];failed_ack=set()
        def command(*args,**kw):commands.append(args);return len(commands)-1
        def ack(s):
            if s in failed_ack:raise RuntimeError("partial acknowledgement")
        rt._command=command;rt._acks=ack
        old=rt.admit_request(7,16);rt.release_request(7,receipt=old)
        new=rt.admit_request(7,16)
        with self.assertRaisesRegex(ValueError,"stale"):rt.release_request(7,receipt=old)
        with self.assertRaisesRegex(ValueError,"foreign"):rt.release_request(7,receipt=type(new)(7,new.epoch))
        self.assertEqual(len(commands),3)
        rt.release_request(7,receipt=new)
        self.assertEqual(commands[-1],(2,7,2))
        failed_ack.update({4,5})
        with self.assertRaisesRegex(RuntimeError,"partial"):rt.admit_request(9,16)
        self.assertEqual(commands[-1],(5,9,4));self.assertTrue(rt.quarantined)
