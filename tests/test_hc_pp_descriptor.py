"""Strict N-rank work descriptors: CPU transport control failures, no accelerator."""
import unittest
from types import SimpleNamespace
import torch
from layer_streaming.pipeline_n_runtime import _bind_received_work

class PipelineDescriptor(unittest.TestCase):
    def test_phase_not_inferred_and_generations_rank_local(self):
        states = [SimpleNamespace(request_id=7,sequence_length=3),SimpleNamespace(request_id=4,sequence_length=5)]
        ids=(7,4); lengths=(1,1); seen=(torch.tensor([3]),torch.tensor([5])); epochs={7:13,4:9}
        control=SimpleNamespace(request_ids=ids,payload=torch.tensor([[13,3,1],[9,5,1]]))
        def bind(desc=control, inds=ids, pos=seen, phase=1):
            return _bind_received_work(desc,inds,lengths,pos,states,epochs,phase)
        self.assertEqual(bind().phase,"prefill")
        self.assertEqual(bind(phase=2).phase,"decode")
        for kwargs in (dict(phase=0),dict(desc=None),dict(inds=ids[::-1]),dict(pos=(torch.tensor([4]),seen[1])),
                       dict(desc=SimpleNamespace(request_ids=ids,payload=control.payload.float()))):
            with self.subTest(kwargs=kwargs),self.assertRaises(ValueError):
                bind(**kwargs)
        # Same user IDs and positions after cancel/re-admit: stale descriptor is invalid.
        epochs[7]=17
        with self.assertRaisesRegex(ValueError,"generation"): bind()
