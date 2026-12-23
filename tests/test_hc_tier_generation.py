"""Exact tier: cancel a cold owner, reuse its page, then verify independent rows."""
import unittest
from unittest.mock import patch
import torch
import numpy as np
from tests.test_tiered_group_independent import make, sample, ref
from layer_streaming.kv.errors import KVLifecycleError


class ExactTierGeneration(unittest.TestCase):
    def test_physical_reuse_after_cold_cancel_cannot_read_old_values(self):
        r=make(layers=1,hot=5,n=2); histories={}; live=[]
        def enter(rid):
            owner=r.create_request(48,request_id=rid);live.append(owner);return owner
        def advance(rows,lengths,phase,salt=0):
            keys=[];values=[];queries=[];refrows=[]
            for st,n in zip(rows,lengths):
                prev=histories.get(id(st))
                start=0 if prev is None else len(prev[0]); ix=st.request_id+salt
                q,k,v=(sample(ix,0,start,n,h,8,t) for h,t in ((6,1),(2,2),(2,3)))
                kk,vv=(k,v) if prev is None else (torch.cat((prev[0],k)),torch.cat((prev[1],v)))
                histories[id(st)]=kk,vv
                refrows.append(ref(q,kk,vv,start)[0]);keys.append(k);values.append(v);queries.append(q)
            r.append(rows,0,torch.cat(keys),torch.cat(values),lengths)
            out=r.attend(rows,0,torch.cat(queries),lengths,phase=phase)
            np.testing.assert_allclose(out.output.double().numpy(),np.concatenate(refrows),atol=.002,rtol=.0008)
        try:
            a,b=enter(5),enter(8)
            advance((a,b),(17,20),"prefill")
            advance((a,b),(16,14),"prefill")
            self.assertGreater(r.profile_stats()["eviction_count"],0)
            old={h.page_id:h.generation for h in a.block_table.handles}
            r.release(a); live.remove(a)
            replacement=enter(5)
            advance((replacement,),(19,),"prefill",11)
            self.assertTrue(any(h.page_id in old and old[h.page_id]!=h.generation for h in replacement.block_table.handles))
            with patch.object(r.active_tier,"acquire_wave",side_effect=AssertionError("pinned old generation")) as guard:
                with self.assertRaises((KVLifecycleError,ValueError)):
                    r.attend((a,),0,torch.zeros(1,6,8,dtype=torch.float16),(1,),phase="decode")
                self.assertEqual(guard.call_count,0)
            advance((b,replacement),(1,1),"decode",11)
            self.assertGreater(r.profile_stats()["prefetch_count"],0)
            self.assertEqual(r.profile_stats()["total_pin_count"],0)
        finally:
            r.close()
        self.assertEqual(r.page_pool.allocated_pages,0)
