"""Real N-stage CPU/Gloo forwarding. No emulated process groups or device queries."""
from contextlib import redirect_stderr, redirect_stdout
import json
import multiprocessing
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
import traceback
import unittest
from unittest.mock import patch
from uuid import uuid4

import torch
from safetensors.torch import save_file
from layer_streaming.dense_fusion import NAMES
from layer_streaming.model_registry import resolve_model
from layer_streaming.pipeline_trace import PipelineTrace
from layer_streaming.pipeline_wire import PipelineWire
from tools.t08_physical import verify
from tools.t08_worker import run_rank


def tiny(root, family, layers):
    cfg = dict(model_type=family, num_hidden_layers=layers, hidden_size=48 if family=="qwen3" else 32,
               num_attention_heads=4, num_key_value_heads=2, head_dim=8, intermediate_size=80,
               max_position_embeddings=128, vocab_size=131,torch_dtype="bfloat16",rms_norm_eps=1e-5,
               tie_word_embeddings=family=="qwen3", rope_theta=10000.0, hidden_act="silu")
    path = root / family
    path.mkdir()
    (path/"config.json").write_text(json.dumps(cfg))
    plan=resolve_model(cfg).adapter().build_execution_plan(cfg)
    rng=torch.Generator(device="cpu").manual_seed(319)
    tensors={k:(torch.randn(s.storage_shape,generator=rng)*.06+int(s.role=="norm")).bfloat16()
             for k,s in plan.weights.items() if not s.alias_of}
    save_file(tensors,str(path/"model.safetensors"))
    return path


def spec_for(model,path,cuts,depth,*,local=False):
    return dict(checkpoint=str(model), output=str(path), layer_counts=cuts, session=uuid4().hex,
                local=local, max_inflight=depth, max_active=6, max_batch_size=2, top_k=5,
                requests=[dict(id=i,prompt=[i,4,6,3],max_new_tokens=3) for i in range(1,7)],
                actions=[dict(at=0,cancel_inflight=[5])],page_size=16,page_count=8,
                prefill_chunk_tokens=4,max_work_item_tokens=8,max_context_tokens=16,
                capture_activations=True,capture_logits=True,diagnostic=True,observe=True,
                options=dict(requestwise_linear=False,dense_compute_mode="packed_live_rows",
                             attention_mode="bucketed_sdpa",fusions=list(NAMES)),
                timeout_seconds=10,idle_timeout_seconds=12,init_method=(path/"store").as_uri())


def _child(spec,rank,fault):
    out=Path(spec["output"])
    index=len(spec["layer_counts"])//2
    original,point = PipelineWire.send,PipelineTrace.point

    def send(self,edge,body,pending):
        if rank==index and edge.kind=="pp_ack" and body.get("microbatch")==1 and fault=="lost_ack":
            self.trace("injected",fault=fault,microbatch=1)
            return
        return original(self,edge,body,pending)

    def compute(self,name,ticket,**kw):
        if rank==index and ticket.microbatch==1 and name=="gemm" and fault=="middle_exit":
            self("injected",fault=fault,microbatch=ticket.microbatch)
            os._exit(17)
        return point(self,name,ticket,**kw)

    with (out/f"child-{rank}.log").open("x") as log, redirect_stdout(log), redirect_stderr(log), \
            patch.object(PipelineWire,"send",send),patch.object(PipelineTrace,"point",compute):
        try:
            run_rank(spec,rank,device="cpu")
        except BaseException:
            traceback.print_exc()
            raise SystemExit(1)


def rows(directory,rank,event):
    data=(directory/f"rank-{rank}.jsonl").read_text().splitlines()
    return [item for item in map(json.loads,data) if item["event"]==event]


def raw(directory,file):
    return torch.load(directory/file,map_location="cpu",weights_only=True).contiguous().view(torch.uint8)


@unittest.skipUnless("fork" in multiprocessing.get_all_start_methods() and torch.version.cuda is None
                     and torch.version.hip is None,"requires CPU-only torch and fork")
class Forwarding(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        if "R1_RANK_EVIDENCE" in os.environ:
            cls.root=Path(os.environ["R1_RANK_EVIDENCE"]).resolve()/"gloo"
            cls.root.mkdir(parents=True)
        else:
            temp=TemporaryDirectory()
            cls.addClassCleanup(temp.cleanup)
            cls.root=Path(temp.name)
        cls.models={name:tiny(cls.root,name,11) for name in ("llama","qwen3")}

    def run_group(self,spec,fault=None):
        out=Path(spec["output"])
        out.mkdir()
        (out/"spec.json").write_text(json.dumps(spec))
        ctx=multiprocessing.get_context("fork")
        workers=[ctx.Process(target=_child,args=(spec,i,fault)) for i in range(len(spec["layer_counts"]))]
        started=monotonic()
        for worker in workers:
            worker.start()
        try:
            for worker in workers:
                worker.join(timeout=max(0,30-(monotonic()-started)))
            self.assertFalse(any(w.is_alive() for w in workers),"live Gloo peer after group deadline")
        finally:
            for worker in workers:
                if worker.is_alive():
                    worker.kill()
                    worker.join(3)
            (out/"group.json").write_text(json.dumps(dict(session=spec["session"],elapsed=monotonic()-started,
                  workers=[dict(rank=i,pid=w.pid,exit=w.exitcode) for i,w in enumerate(workers)])))
        return [w.exitcode for w in workers]

    def compare(self,family,cuts):
        depth=3
        path=self.root/f"pp-{len(cuts)}"
        local=self.root/f"local-{len(cuts)}"
        model=self.models[family]
        spec=spec_for(model,path,cuts,depth)
        spec["cpu_hold"]=True
        oracle=spec_for(model,local,cuts,depth,local=True)
        run_rank(oracle,0,device="cpu")
        (local/"spec.json").write_text(json.dumps(oracle))
        expected=verify(local,oracle)
        self.assertEqual(self.run_group(spec),[0]*len(cuts))
        report=verify(path,spec,require_joint=True)
        for folder,data in ((path,report),(local,expected)):
            (folder/"physical.json").write_text(json.dumps(data))
        self.assertEqual(report["work"],expected["work"])
        self.assertEqual(report["delivered"],15)
        self.assertTrue(report["joint"]["duplex_pending"])
        self.assertEqual([r["occupied"] for r in rows(path,0,"cancel_inflight")],[depth])
        self.assertEqual(json.loads((path/"result.json").read_text())["requests"],
                         json.loads((local/"result.json").read_text())["requests"])
        observed=[]
        for i in range(report["microbatches"]):
            name=f"logits-{i}.pt"
            self.assertTrue(torch.equal(raw(path,name),raw(local,name)))
            for rank in range(len(cuts)-1):
                left,right=f"activation-{rank}-{i}-send.pt",f"activation-{rank+1}-{i}-recv.pt"
                target=raw(local,left)
                self.assertTrue(all(torch.equal(target,value) for value in
                                    (raw(path,left),raw(path,right),raw(local,right))))
                observed.append(dict(microbatch=i,edge=[rank,rank+1],bytes=target.numel()))
        (path/"compared.json").write_text(json.dumps(dict(edges=observed,logits=report["microbatches"])))
        for rank in range(len(cuts)):
            self.assertEqual(len(rows(path,rank,"drained")),1)
            if rank and rank<len(cuts)-1:
                self.assertEqual(len(rows(path,rank,"middle_forward_posted")),report["microbatches"])

    def test_four_real_workers(self):
        self.compare("llama",[1,3,2,5])

    def test_eight_real_workers(self):
        self.compare("qwen3",[1,2,1,1,1,2,1,2])

    def test_fixed_tail_depth_independent(self):
        previous = None
        for depth in (1,2,3):
            directory=self.root/f"tail-{depth}"
            cuts=[1,3,2,5]
            spec=spec_for(self.models["llama"],directory,cuts,depth)
            spec.update(requests=spec["requests"][:5],actions=[],max_active=5,
                        cohort_sizes=[2,2,1],diagnostic=False)
            self.assertEqual(self.run_group(spec),[0]*len(cuts))
            report=verify(directory,spec)
            (directory/"physical.json").write_text(json.dumps(report))
            self.assertEqual(report["delivered"],15)
            self.assertEqual([r["ids"] for r in report["work"]],[[1,2],[3,4],[5]]*3)
            self.assertEqual([r["step"] for r in report["work"]],[i//depth for i in range(9)])
            if previous is not None:
                for i in range(len(report["work"])):
                    name=f"logits-{i}.pt"
                    self.assertTrue(torch.equal(raw(directory,name),raw(previous,name)))
            previous=directory
            with self.assertRaises(ValueError):
                verify(directory,dict(spec,cohort_sizes=[2,1,2]))

    def test_middle_failure_and_missing_ack(self):
        for fault,cuts in (("middle_exit",[1,2,1,1,1,2,1,2]),("lost_ack",[1,3,2,5])):
            out=self.root/fault
            spec=spec_for(self.models["llama"],out,cuts,2)
            spec.update(timeout_seconds=3,idle_timeout_seconds=5,actions=[])
            codes=self.run_group(spec,fault)
            self.assertNotEqual(codes[0],0)
            self.assertEqual(len(rows(out,len(cuts)//2,"injected")),1)
            self.assertFalse((out/"result.json").exists())
            self.assertFalse(rows(out,0,"commit"))
            self.assertTrue(rows(out,0,"isolation_required"))
            with self.assertRaises(ValueError):
                verify(out,spec)
