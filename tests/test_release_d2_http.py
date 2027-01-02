"""Separate real loopback process: never place in the no-network profile."""
from threading import Thread
import unittest
from . import test_release_d2 as fixture
from layer_streaming.service import make_http_server, StreamingBatchService, BatchDemandPolicy
from tools.release_d2_http import live_free
from tools.release_d2_evidence import validate_runs,check_ordinary_projection

class ReleaseD2HTTP(unittest.TestCase):
    def test_sse_packed_ragged_admission_cancel_and_committed_delivery(self):
        f=fixture.ReleaseD2();self.addCleanup(f.doCleanups)
        _,_,scheduler=f.model()
        svc=StreamingBatchService(scheduler,pull_delivery=True,batch_demand_policy=BatchDemandPolicy(20));self.addCleanup(svc.close)
        server=make_http_server(svc);thread=Thread(target=server.serve_forever,daemon=True);thread.start()
        c=fixture.case(3,4,8);c["requests"][-1]["admit_tick"]=2;c["requests"][0]["cancel_tick"]=6
        c["assertions"]={"require_live_join":True,"require_post_cancel":True}
        try:
            result=live_free(server,svc,c,timeout=10,cuda=False)
            obs=validate_runs(c,result,"free")
            self.assertEqual(result["terminal"]["0"]["status"],"cancelled")
            self.assertNotEqual(obs["rows"]["0"],obs["rows"]["2"])
            self.assertTrue(any(w>1 for w in obs["widths"]))
            self.assertEqual(result["events"],[])
            _,_,other=f.model();s2=StreamingBatchService(other,pull_delivery=True,batch_demand_policy=BatchDemandPolicy(20))
            self.addCleanup(s2.close);h2=make_http_server(s2);t2=Thread(target=h2.serve_forever,daemon=True);t2.start()
            try:
                ordinary=live_free(h2,s2,c,timeout=10,cuda=False,selected_only=True)
                self.assertGreater(check_ordinary_projection(result,ordinary),0)
            finally:h2.shutdown();t2.join(5);h2.server_close()
        finally:
            server.shutdown();thread.join(5);server.server_close()
