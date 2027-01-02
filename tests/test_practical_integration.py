"""Exercise compact outputs on a real tiny CPU model. No CUDA identity is simulated."""
import unittest
from unittest.mock import patch

from layer_streaming import batch_scheduler
from tools.release_d2_capture import ActualCapture, run_scheduler
from tools.release_d2_evidence import check_ordinary_projection, validate_runs
from tests import test_release_d2 as fixtures


class CompactTrace(unittest.TestCase):
    def test_partial_full_and_cancelled_prompts(self):
        case = fixtures.case(n=3,p=35,f=3)
        case["requests"][1]["prompt_ids"] = [1,2,3]
        case["requests"][2]["cancel_tick"] = 1
        original = ActualCapture.attach

        def attach(capture, stack):
            original(capture, stack)
            work = batch_scheduler.run_batch_work_item

            def cpu_selection(ex, rt, ids, tokens, positions):
                cache = ex.kv_cache
                cache.use_sdpa_projection = True
                cache.output_request_indices = tuple(
                    i for i, (rid, pos) in enumerate(zip(ids,positions))
                    if pos[-1]+1 >= len(capture.s.requests[rid].prompt)
                )
                return work(ex, rt, ids, tokens, positions)

            stack.enter_context(patch.object(batch_scheduler, "run_batch_work_item", cpu_selection))

        with patch.object(ActualCapture,"attach",attach):
            captures=[]
            for ordinary in (False, True):
                builder=fixtures.ReleaseD2()
                self.addCleanup(builder.doCleanups)
                _,_,s=builder.model()
                cap=run_scheduler(s, case, "teacher", selected_only=ordinary)
                self.assertEqual(cap["kv_allocated_at_end"],0)
                captures.append(cap)
        full, normal=captures
        validate_runs(case,full,"teacher",practical=True)
        self.assertEqual(check_ordinary_projection(full,normal,practical=True,case=case),8)
        self.assertEqual([len(normal["raw"][k]) for k in ("0","1","2")],[4,4,0])
        self.assertEqual(len(full["raw"]["0"]),38)
        self.assertIn([], [c["output_indices"] for c in normal["calls"]])
