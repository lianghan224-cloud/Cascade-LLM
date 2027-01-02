"""Queued and live requests use only the parameters validated at submission."""
from unittest import TestCase
from unittest.mock import patch
from types import SimpleNamespace

import torch
from layer_streaming import ContinuousBatchScheduler, SamplingConfig, batch_scheduler
from . import test_batch_scheduler as fixtures


class Submitted(TestCase):
    def test_sampling_and_eos_snapshot_and_isolation(self):
        for active in (False, True):
            s = ContinuousBatchScheduler(fixtures.FakeKVRuntime(), SimpleNamespace(top_k=2,kv_cache=None),
                                         SimpleNamespace(device=torch.device("cpu")))
            cfg = SamplingConfig(top_k=1,temperature=0,max_new_tokens=2)
            eos=[4,5]
            req=s.submit(17,[1],cfg,eos,seed=42)
            s.submit(18,[1],cfg,(),seed=42)
            if active:
                s.admit()
            cfg.max_new_tokens=300
            eos.clear()
            for k in req.sampling.as_dict():
                with self.assertRaises(AttributeError):
                    setattr(req.sampling,k,1000)
            for k,v in (("sampling",cfg),("eos_token_ids",frozenset()),("prompt",(8,)),("request_id",18)):
                with self.assertRaises(AttributeError):
                    setattr(req,k,v)
            req.generator.manual_seed(999)
            self.assertEqual(req.generator.initial_seed(),42)
            with patch.object(batch_scheduler, "run_batch_work_item",side_effect=fixtures.BatchSchedulerTest.fake_work):
                self.assertEqual(s.step(),{17:5,18:5})
                self.assertEqual(s.step(),{18:5})
                self.assertEqual(req.status,"finished")
                self.assertEqual(s.retire(17),"finished")
                s.retire(18)
            self.assertEqual(len(s.requests),0)
            self.assertIsNone(req.generator)
            self.assertEqual(req.prompt,())
