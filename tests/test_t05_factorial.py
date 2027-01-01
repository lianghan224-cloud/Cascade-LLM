"""No CUDA. Exercise real BF16 operands, diagnostic routing and offline refusal."""
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
import sys
import tempfile
import unittest

from deployment.l40s import kit
from tools import t05_factorial as g4
from tools.practical_diagnostic import schedule, plan_cases
from tools.t05_capture import OperandMonitor
from tests.test_t05_independent import _examples, _scatter


class Controls(TestCase):
    def test_axes_and_mandatory_controls(self):
        self.assertEqual(len(set(g4.ARMS.values())), 4)
        self.assertEqual(schedule(plan_cases(matrix="g4")),
                         [("llama","d1"), ("qwen","d1"), ("llama","p128"), ("qwen","p128")])
        self.assertEqual(len(schedule(plan_cases(matrix="g2"))), 9)
        with self.assertRaises(ValueError):
            schedule(reversed(plan_cases(matrix="g4")))
        manifest = dict(profile="native_practical_sdpa", native=dict(sm="sm89"))
        variant = g4.derive(manifest)
        self.assertEqual(variant["native"]["attention_mode"], "bucketed_sdpa")
        self.assertEqual(manifest["native"], {"sm":"sm89"})
        for bad in [variant, dict(manifest,profile="native_varlen_research")]:
            with self.assertRaises(ValueError):
                g4.derive(bad)

    @unittest.skipUnless(sys.platform == "linux", "Linux rental")
    def test_verified_cache_has_no_shared_writable_inode(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, old = Path(tmp)/"t05", Path(tmp)/"t04"
            src, dest = old/"wheelhouse"/"a", root/"wheelhouse"/"a"
            src.parent.mkdir(parents=True)
            src.write_bytes(b"abc")
            pin = dict(filename="a", bytes=3, sha256=kit.sha(src))
            def read(p):
                return {"a":pin} if p.name == "dependencies.json" else {}
            with patch.object(kit, "read", read):
                kit.cache(root, old)
                self.assertFalse(src.samefile(dest))
                self.assertEqual(src.read_bytes(), dest.read_bytes())
                dest.write_bytes(b"bad")
                self.assertEqual(src.read_bytes(), b"abc")
                dest.unlink()
                src.write_bytes(b"bad")
                with self.assertRaises(ValueError):
                    kit.cache(root, old)
                self.assertFalse(dest.exists())

    def test_numerical_gate_and_fixed_denominators(self):
        import torch
        captures = {}
        for label,(linear,attention) in g4.ARMS.items():
            projected = 6 if linear=="requestwise" else 2
            step = dict(phase="prefill", owners=[1], positions=[[0]], submitted=[[3]], q_lengths=[1],
                        selected_rows=[[1,0]], sequence_lengths=[1], operands=[attention],
                        aten_linear_shapes=[linear], leaf_events=[attention])
            native = {} if attention=="requestwise" else {"attention_mode":attention}
            doc = dict(identity=dict(native=native,plan_sha256=label), storage="resident", steps=[step],
                       gemm=dict(transformer_calls=projected, head_calls=projected))
            captures[label] = doc, {(r,j):torch.arange(12,dtype=torch.float32)
                                    for r in range(1,4) for j in range(4)}
        result = g4.compare(captures)
        self.assertTrue(result["passed"])
        self.assertEqual(set(result["pairs"]), {"AB","AC","AD","BD","CD"})
        for pair in result["pairs"].values():
            self.assertEqual([pair["phases"][k]["rows"] for k in ("prefill","decode")],[3,9])
        captures["D"][1][1,1][1] = 99.
        failed = g4.compare(captures)
        self.assertFalse(failed["passed"])
        self.assertFalse(failed["pairs"]["BD"]["phases"]["decode"]["practical_pass"])
        self.assertTrue(failed["pairs"]["BD"]["phases"]["prefill"]["practical_pass"])
        broken = deepcopy(captures)
        broken["C"][0]["steps"][0]["positions"] = [[1]]
        with self.assertRaises(ValueError):
            g4.compare(broken)
        del captures["D"][1][1,1]
        with self.assertRaises(ValueError):
            g4.compare(captures)

    def test_workspace_receipt_from_old_path(self):
        import torch
        from layer_streaming.attention.paged.reference import GatherSDPAPrefillBackend
        for phase,q,s in [("prefill",[15,16],[15,16]), ("prefill",[3,4],[17,18]),
                          ("decode",[1,1],[16,17])]:
            examples = _examples(s,q,(4,2,16),torch.bfloat16,921)
            request,_ = _scatter(examples)
            old = GatherSDPAPrefillBackend().prepare_budgeted_dense(request,1<<28,phase=phase)()
            size = old.provider_metrics["workspace_bytes"]
            row = dict(input_lengths=q,sequence_lengths=s,requestwise_workspace=size)
            g4.check_workspace(row,(4,2,16))
            for wrong in (0,-1,size-1,size+1,True):
                with self.assertRaises(ValueError):
                    g4.check_workspace(dict(row,requestwise_workspace=wrong),(4,2,16))

    def exercise(self, fault=None):
        import torch
        from layer_streaming.attention.paged.reference import GatherSDPAPrefillBackend
        examples = _examples([15,16,17],[15,16,17],(4,2,16),torch.bfloat16,863)
        states = [SimpleNamespace(request_id=e.owner) for e in examples]
        backend = GatherSDPAPrefillBackend()
        def attend(states,layer,q,lengths,*,phase):
            if fault=="query":
                q[1,0,0] += 10.
            if fault=="key":
                request.key_pool_view.fill_(1.)
            out = backend.prepare_budgeted_dense(request,1<<27,phase=phase,
                        execution=SimpleNamespace(attention_mode="bucketed_sdpa"))()
            if fault=="output":
                out.output[1,0,0] += 10.
            return out
        kv = SimpleNamespace(append=lambda *a:None,attend=attend)
        with ExitStack() as stack:
            obs = OperandMonitor(stack,kv,lambda:step,torch.device("cpu"))
            for phase,more in (("prefill",None),("decode",[1,1,1])):
                starts = [0]*3 if not more else [len(e.k) for e in examples]
                if more:
                    extra = _examples(more,more,(4,2,16),torch.bfloat16,41)
                    examples = [type(e)(e.owner,f.q,torch.cat((e.k,f.k)),torch.cat((e.v,f.v)))
                                for e,f in zip(examples,extra)]
                request,_ = _scatter(examples)
                ql = tuple(len(e.q) for e in examples)
                step = dict(owners=[e.owner for e in examples], input_lengths=list(ql), phase=phase,
                            start_positions=starts, sequence_lengths=[len(e.k) for e in examples],
                            operands=[],operand_checks=[],inverse_checks=[])
                k,v = [torch.cat([getattr(e,key)[i:] for e,i in zip(examples,starts)]) for key in ("k","v")]
                kv.append(states,0,k,v,ql)
                kv.attend(states,0,request.query,ql,phase=phase)
                obs.finish()
                self.assertEqual([o["batch_size"] for o in step["operands"]],[3])
                self.assertTrue(all(x["verified"] for x in step["operands"]))

    def test_real_sdpa_monitor_and_in_place_faults(self):
        self.exercise()
        for fault in ("query","key","output"):
            with self.subTest(fault=fault), self.assertRaisesRegex(ValueError,"mapping differs"):
                self.exercise(fault)
