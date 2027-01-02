"""Independent CPU check: a completed group publishes once; an unknown fence publishes nothing."""
from unittest import TestCase
from unittest.mock import patch
from layer_streaming.chat import SamplingConfig
from tests.test_qwen4_streaming_binding import fixture
from tests.test_qwen4_group_service import group


class GroupPublicationIndependent(TestCase):
    def warm(self,b,s,rids=(17,3,89)):
        states={}
        for rid,prompt in zip(rids,([2,5],[4,3,8],[11])):
            req=s.submit(rid,prompt,SamplingConfig(top_k=1,max_new_tokens=7,temperature=0))
            states[rid]=req
        for tick in range(10):
            s.step()
            if all(req.prefill_cursor==len(req.prompt) for req in states.values()):break
        assert all(req.prefill_cursor==len(req.prompt) for req in states.values())
        return {rid:req.state for rid,req in states.items()}

    def test_unknown_fence_blocks_all_sinks_retries_and_page_id_reuse(self):
        cfg,weights=fixture();rows=[]
        b,s=group(cfg,weights,width=3,live=3,sink=lambda rid,pos,row: rows.append((rid,pos)))
        states=self.warm(b,s)
        before=dict((rid,tuple(s.requests[rid].generated)) for rid in states)
        old_pages={rid:tuple(b.pool._live[rid][2]) for rid in states};published=b.completed_groups
        before_sinks=tuple(rows)
        actual=b._executor.step_batch;calls=[]
        def interrupted(*args,**kwargs):
            z,ns,proof=actual(*args,**kwargs);calls.append(tuple(kwargs['request_ids']))
            class Delayed:
                def wait(self):raise RuntimeError("unproved shared completion")
            return z,ns,Delayed()
        with patch.object(b._executor,'step_batch',side_effect=interrupted),self.assertRaisesRegex(RuntimeError,"unproved shared completion"):
            s.step()
        self.assertEqual(len(calls),1);self.assertEqual(set(calls[0]),set(states))
        self.assertEqual(tuple(rows),before_sinks);self.assertEqual(b.completed_groups,published)
        self.assertEqual({i:tuple(s.requests[i].generated) for i in states},before)
        self.assertEqual(set(b.coordinator.snapshot()["quarantined"]),set(states))
        self.assertEqual(set(b.pool._quarantine),set(states))
        for i,st in states.items():
            self.assertEqual(old_pages[i],b.pool._live[i][2])
            with self.assertRaises(RuntimeError):b.pool.release(st.lease)
        with self.assertRaises(RuntimeError):b.create_request(8,97)
        with self.assertRaises(RuntimeError):b.close()

    def test_partial_diagnostic_error_occurs_only_postcommit_and_is_not_replayed(self):
        cfg,weights=fixture();persisted=[];ctx={};fail=[False];before=[]
        def sink(rid,pos,z):
            if fail[0]:
                b=ctx['b'];s=ctx['s']
                # At callback time all members' logical AND physical positions must be published, not just mine.
                self.assertEqual(b.last_group.phase,"decode")
                ids=b.last_group.request_ids
                self.assertEqual(tuple(b.coordinator.position(s.requests[i].state.lease) for i in ids),b.last_group.sequence_lengths)
                self.assertEqual(tuple(b.pool._live[i][1] for i in ids),b.last_group.sequence_lengths)
                before.append((rid,pos))
                if len(before)==2:raise RuntimeError("intentional diagnostics sink failure")
            persisted.append((rid,pos))
        b,s=group(cfg,weights,width=3,live=3,sink=sink);ctx.update(b=b,s=s)
        states=self.warm(b,s);mark=b.completed_groups;lengths={i:len(s.requests[i].generated) for i in states};fail[0]=True
        with patch.object(b._executor,'step_batch',wraps=b._executor.step_batch) as model:
            result=s.step()
            self.assertEqual(set(result),set(states));self.assertEqual(model.call_count,1)
        self.assertEqual(len(before),2)
        self.assertEqual(b.completed_groups,mark+1)
        self.assertIn("intentional diagnostics sink failure",b.diagnostic_error)
        with self.assertRaises(RuntimeError):b.require_diagnostics()
        self.assertFalse(b.coordinator.snapshot()["quarantined"]);self.assertFalse(b.pool._quarantine)
        self.assertTrue(all(len(s.requests[i].generated)==lengths[i]+1 for i in states))
        while s.active or s.queued:s.step()
        self.assertEqual(b.coordinator.snapshot()["owners"],0)
        self.assertEqual(b.pool.snapshot()["allocated_pages"],0)
        s.close()
