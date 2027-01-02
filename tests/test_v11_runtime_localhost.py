"""Explicit CPU/Gloo/loopback integration. NOT a GPU qualification or CPU-only CI profile."""
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
import os,json,sys,tempfile,unittest
from unittest.mock import patch
from threading import Thread
import subprocess
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from layer_streaming.cross_node import ActivationMessage,CrossNodeEdge,GlooActivationTransport
from layer_streaming.expert_parallel import dispatch_expert_parallel,execute_expert_parallel_gloo,expert_owners
from layer_streaming.moe import RoutingResult


def _gloo(rank,path,out):
    torch.set_num_threads(1)
    dist.init_process_group("gloo",init_method="file://"+path,rank=rank,world_size=2,timeout=timedelta(seconds=25))
    checks=unittest.TestCase()
    try:
        edge=CrossNodeEdge("pp",0,1,"a","b"); tr=GlooActivationTransport((edge,))
        if rank==0:
            for step,micro,seq in ((-1,0,0),(0,-1,0),(0,0,-1),(0,0,1),(1.5,0,0),(True,0,0),(2**63,0,0)):
                with checks.assertRaises(ValueError):
                    tr.send(edge,ActivationMessage(step,micro,seq,(8,),torch.ones((1,4))))
                checks.assertEqual(tr.next_send[edge],0)
            tr.send(edge,ActivationMessage(0,0,0,(8,),torch.arange(4).view(1,4).float()))
        else:
            m=tr.receive(edge,step=0,microbatch=0)
            checks.assertEqual(m.request_ids,(8,))
            torch.testing.assert_close(m.payload,torch.arange(4).view(1,4).float())
        dist.barrier()
        # The positive case calls the real Gloo provider. Oversized and zero-column
        # inputs are rejected at collective preflight, never as malformed wire data.
        for width,accept in ((1_000_000,True),(1_000_001,False),(0,False),(4,True)):
            work=None
            if rank==0:
                route=RoutingResult(torch.tensor([[1]]),torch.ones((1,1)))
                work=dispatch_expert_parallel(route,torch.ones((1,max(width,1))),expert_owners(2,2))
                if not width:
                    work=replace(work,hidden_by_rank=tuple(row[:,:0] for row in work.hidden_by_rank))
            def local(peer,x,ids):return x+peer
            if accept:
                combined=execute_expert_parallel_gloo(work,local)
                if rank==0: torch.testing.assert_close(combined,torch.full((1,width),2.))
            else:
                with checks.assertRaisesRegex(ValueError,'input'):
                    execute_expert_parallel_gloo(work,local)
            dist.barrier()
        Path(out,f'rank-{rank}.ok').write_text('counter bounds; 1000000,1000001,0,4; clean retry')
    finally:dist.destroy_process_group()


class LocalRuntimeEvidence(unittest.TestCase):
    def test_real_two_rank_ep_gloo_bound_and_retry(self):
        with tempfile.TemporaryDirectory() as tmp,patch.dict(os.environ,{'GLOO_SOCKET_IFNAME':'lo'}):
            mp.spawn(_gloo,args=(str(Path(tmp,'store')),tmp),nprocs=2,join=True)
            self.assertTrue(all(Path(tmp,f'rank-{r}.ok').is_file() for r in (0,1)))

    def test_reference_private_tiny_actual_eos_and_length(self):
        from layer_streaming.reference_server import ReferenceEngine,make_server
        from tests.test_reference_service_http import call
        from layer_streaming.entry_manifest import load_manifest,serve_manifest,execute_requests
        from tools.make_manifest_tiny_checkpoint import fixture,body
        with tempfile.TemporaryDirectory() as td, patch.dict(os.environ,{'no_proxy':'127.0.0.1,localhost','NO_PROXY':'127.0.0.1,localhost'}):
            root=Path(td); chk=root/'tiny'
            subprocess.run([sys.executable,'-m','tools.create_tiny_llama_checkpoint','--output',str(chk)],check=True)
            other=root/'other';other.mkdir();(other/'config.json').write_text(json.dumps({'model_type':'qwen2'}))
            with self.assertRaisesRegex(ValueError,'supports Llama'):ReferenceEngine(other,'cpu',8,2,'wrong')
            config=json.loads((chk/'config.json').read_text());mx=config['max_position_embeddings']
            with patch('layer_streaming.reference_server.AutoModelForCausalLM.from_pretrained',side_effect=AssertionError('weights read before limits')):
                for ctx,gen in ((2,0),(2,2),(mx+1,1)):
                    with self.assertRaisesRegex(ValueError,'invalid context'):ReferenceEngine(chk,'cpu',ctx,gen,'bad')
            tight=ReferenceEngine(chk,'cpu',2,1,'low');self.assertEqual(tight.context_limit,2)
            eng=ReferenceEngine(chk,'cpu',mx,mx-1,'fixture')
            server=make_server(eng);th=Thread(target=server.serve_forever,daemon=True);th.start()
            try:
                req={'model':'fixture','prompt':'hello','max_tokens':2}
                status,out=call(server,'/v1/completions',req)
                self.assertEqual((status,out['choices'][0]['finish_reason'],out['usage']['completion_tokens']),(200,'length',2))
                with patch.object(eng.model.generation_config,'eos_token_id',[142]):
                    status,out=call(server,'/v1/completions',req)
                    self.assertEqual((status,out['choices'][0]['finish_reason'],out['usage']['completion_tokens']),(200,'stop',1))
            finally:
                server.shutdown();th.join(5);server.server_close()
            pub=root/'public';pub.mkdir()
            with patch.object(ReferenceEngine,'__init__',side_effect=AssertionError('private server in public service')):
                hf,m=fixture(pub)
                def ready(s,identity):
                    reply=execute_requests(s,identity,[body([1,6],2)])
                    self.assertEqual(len(reply['results'][0]['token_ids']),2)
                serve_manifest(load_manifest(m),on_ready=ready)
