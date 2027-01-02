"""CPU-only semantic and transport contract checks for the v1.1 inventory."""
import contextlib
from email.message import Message
from http.server import ThreadingHTTPServer
import io
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock,patch
import torch
from layer_streaming.chat import render_chat_prompt
from layer_streaming.batch_schedule import WorkItemMeta
from layer_streaming.cross_node import ActivationMessage, CrossNodeEdge, MockCrossNodeTransport
from layer_streaming.kv.ragged_api import RaggedBatchKVCache
from layer_streaming.pipeline_batch import run_two_rank_gloo_batch,run_two_rank_gloo_ragged_work_item
from layer_streaming.pipeline_batch_runtime import GlooPPBatchRuntime
from layer_streaming.pipeline_n_runtime import PipelineBatchRuntime,pipeline_edges

class RuntimeBoundaries(unittest.TestCase):
    def test_chat_integer_budgets_exact_fit_and_too_small(self):
        tok=Mock();tok.apply_chat_template.return_value=torch.tensor([[8]])
        turns=[{'role':'user','content':'x'}]
        self.assertEqual(render_chat_prompt(tok,turns,2,1).input_ids.tolist(),[[8]])
        for ctx,n,why in ((0,1,'max_context'),(2,0,'max_new_tokens'),(1,1,'larger')):
            with self.assertRaisesRegex(ValueError,why):render_chat_prompt(tok,turns,ctx,n)
        self.assertEqual(tok.apply_chat_template.call_count,1)

    def test_mock_cross_node_normal_and_invalid_envelope_counters(self):
        ed=CrossNodeEdge('pp',0,1,'left','right');t=MockCrossNodeTransport((ed,))
        def m(st,mb,seq):return ActivationMessage(st,mb,seq,(9,),torch.ones((1,4)))
        for vals in ((-1,0,0),(0,-1,0),(0,0,-1),(0,0,1),(1.5,0,0),(True,0,0),(2**63,0,0)):
            with self.assertRaises(ValueError):t.send(ed,0,m(*vals))
            self.assertEqual(t.next_send[ed],0)
        t.send(ed,0,m(0,0,0));self.assertEqual(t.receive(ed,1,step=0,microbatch=0,sequence=0).request_ids,(9,))

    def test_pp_token_and_id_capacity_boundary(self):
        rank=NS(rank=0,layer_start=0,layer_stop=1);plan=NS(geometry=NS(hidden_size=4))
        for size,ids,ok in ((16,1,True),(15,1,False),(16,0,False)):
            tr=NS(device=torch.device('cpu'),max_payload_bytes=size,max_request_ids=ids)
            args=(tr,None,None,None,rank,plan,None,None,NS(device=tr.device))
            if ok:
                r=GlooPPBatchRuntime(*args)
                self.assertEqual((r.max_work_item_requests,r.max_work_item_tokens),(1,1))
            else:
                with self.assertRaisesRegex(ValueError,'cannot fit'):GlooPPBatchRuntime(*args)

    def test_legacy_micros_and_ids(self):
        ed=CrossNodeEdge('pp',0,1,'l','r');b=CrossNodeEdge('pp',1,0,'r','l');tr=Mock()
        tr.dist.get_rank.return_value=0;tr.next_send={ed:0};ts=torch.ones((1,2,3))
        tr.receive.side_effect=[NS(request_ids=(7,),payload=ts*2),NS(request_ids=(),payload=ts[:0])]
        def go(m,ids):return run_two_rank_gloo_batch(tr,ed,b,lambda x,**kw:x+1,ts,microbatch_size=m,request_ids=ids)
        for m,ids in ((0,(7,)),(1,(7,8))):
            with self.assertRaises(ValueError):go(m,ids)
        tr.send.assert_not_called()
        torch.testing.assert_close(go(1,(7,)),2*ts)

    def test_pp_budget_result_rows_and_legacy_isolation(self):
        rank=NS(rank=0,layer_start=0,layer_stop=1);plan=NS(geometry=NS(hidden_size=8))
        ids=(4,5);ed=CrossNodeEdge('pp',0,1,'l','r');back=CrossNodeEdge('pp',1,0,'r','l')
        def make(shape):
            tr=Mock(device=torch.device('cpu'),max_payload_bytes=64,max_request_ids=2,broken=False)
            tr.next_send={ed:0}
            tr.receive.side_effect=[NS(request_ids=ids,payload=torch.ones(shape)),
                                    NS(request_ids=ids,payload=torch.ones(shape,dtype=torch.long))]
            states=[NS(request_id=i,sequence_length=0,pending_append=None) for i in ids]
            cache=RaggedBatchKVCache(None,states)
            cache.work_item_meta=WorkItemMeta.capture('prefill',states,(1,1))
            return tr,NS(kv_cache=cache)
        with contextlib.ExitStack() as st:
            for mod in ('pipeline_batch','pipeline_n_runtime'):
                for fn in ('run_rank_cpu_stage','send_pipeline_handoff','pack_pipeline_handoff'):
                    st.enter_context(patch('layer_streaming.'+mod+'.'+fn))
            for rows in (1,2):
                tr,ex=make((rows,1))
                def old():return run_two_rank_gloo_ragged_work_item(tr,ed,back,rank,plan,ex,None,
                    step=0,input_ids=torch.tensor([[1,2]]),position_ids=torch.tensor([[0,0]]),
                    output_positions=torch.tensor([0,1]),request_ids=ids)
                if rows==1:
                    with self.assertRaisesRegex(ValueError,'result frames'):old()
                else:self.assertEqual(tuple(old()),ids)
            with patch('layer_streaming.pipeline_batch.run_two_rank_gloo_ragged_work_item',side_effect=AssertionError('legacy invoked')):
                for shape,cap,good in (((2,1),64,True),((2,1),63,False),((1,1),64,False),((2,),64,False),((),64,False)):
                    tr,ex=make(shape);tr.max_payload_bytes=cap
                    r=PipelineBatchRuntime(tr,*pipeline_edges(2),rank,plan,ex,None,NS(device=tr.device))
                    r.topology=(rank,);r._command=Mock(return_value=1)
                    r._owner_epochs={i:NS(epoch=1) for i in ids}
                    def run():return r.run_batch_work_item(ex,ids,((2,),(3,)),((0,),(0,)))
                    if good:self.assertEqual(tuple(run()),ids)
                    else:
                        with self.assertRaisesRegex(ValueError,'budget|result frames'):run()
                        if cap==63:r._command.assert_not_called()
                        else:self.assertTrue(r.quarantined)

    def test_ep_shape_and_hybrid_owner_declaration(self):
        from layer_streaming.expert_parallel import dispatch_expert_parallel,expert_owners
        from layer_streaming.moe import RoutingResult
        from layer_streaming.hybrid_state import plan_hybrid_state_owners
        from layer_streaming.model_registry import registered_family
        route=RoutingResult(torch.tensor([[0],[1]]),torch.ones((2,1)))
        with self.assertRaisesRegex(ValueError,'tokens, hidden'):
            dispatch_expert_parallel(route,torch.ones((1,3)),expert_owners(2,2))
        with self.assertRaisesRegex(ValueError,'tokens, hidden'):
            dispatch_expert_parallel(route,torch.empty((2,0)),expert_owners(2,2))
        good=dispatch_expert_parallel(route,torch.ones((2,3)),expert_owners(2,2))
        self.assertEqual(good.split_sizes,(1,1))
        c={'num_hidden_layers':2,'layer_types':['linear_attention','full_attention']}
        ranks=(NS(rank=0,layer_start=0,layer_stop=2),)
        for fam in ('qwen3_5','qwen3_5_moe'):
            self.assertFalse(registered_family(fam).public_entries)
            own=plan_hybrid_state_owners(dict(c,model_type=fam),ranks)
            self.assertEqual(tuple(q.state_kind for q in own),('recurrent','kv'))
        # Only trusted family registration may declare these state semantics.
        from dataclasses import replace
        from layer_streaming import model_registry as registry
        old=registered_family('qwen3_5')
        renamed=replace(old,model_type='ext_state_test',architectures=())
        misleading=replace(old,model_type='qwen3_5_fake_test',architectures=(),hybrid_owner_layout=None)
        with patch.dict(registry._EXTENSIONS,{f.model_type:f for f in (renamed,misleading)}):
            own=plan_hybrid_state_owners(dict(c,model_type=renamed.model_type),ranks)
            self.assertEqual(tuple(q.state_kind for q in own),('recurrent','kv'))
            with self.assertRaisesRegex(ValueError,'no registered'):
                plan_hybrid_state_owners(dict(c,model_type=misleading.model_type),ranks)
        with self.assertRaisesRegex(ValueError,'architecture conflicts'):
            plan_hybrid_state_owners(dict(c,model_type='qwen3_5',architectures=['LlamaForCausalLM']),ranks)
        for fam in ('qwen3_5_lookalike','llama','qwen4_moe_text'):
            with self.assertRaisesRegex(ValueError,'no registered'):
                plan_hybrid_state_owners(dict(c,model_type=fam,hybrid_owner_layout='kv'),ranks)
        with self.assertRaisesRegex(ValueError,'unknown'):
            plan_hybrid_state_owners(dict(c,model_type='qwen3_5',layer_types=['bad','full_attention']),ranks)

    def test_ep_receiver_checks_metadata_before_payload_allocation(self):
        import torch.distributed as dist
        from layer_streaming.expert_parallel import execute_expert_parallel_gloo
        for count,width in ((1,1_000_001),(1,0)):
            # Local receiving-rank unit; no malformed frame sent to a peer.
            def receive(header,src):
                header.copy_(torch.tensor([count,width,0]))
            run=Mock(); tx=Mock();recv=Mock(side_effect=receive)
            with patch.multiple(dist,is_initialized=lambda:True,get_backend=lambda:"gloo",
                                get_rank=lambda:1,get_world_size=lambda:2,
                                all_reduce=lambda t,op:None,recv=recv,send=tx):
                with self.assertRaisesRegex(ValueError,'invalid EP dispatch header'):
                    execute_expert_parallel_gloo(None,run)
                self.assertEqual(recv.call_count,1)
                tx.assert_not_called();run.assert_not_called()

    def test_handler_body_contract_before_read_or_dispatch(self):
        from layer_streaming.reference_server import make_server,MAX_BODY_BYTES
        from layer_streaming.service import make_http_server
        engine=Mock();engine.complete.return_value={'ok':True}
        svc=NS(pull_delivery=False)
        # Use real handlers in memory. No ambiguous framing goes onto a socket.
        def capture(s,addr,handler):s.RequestHandlerClass=handler
        with patch.object(ThreadingHTTPServer,'__init__',capture):
            h1=make_server(engine).RequestHandlerClass
            h2=make_http_server(svc).RequestHandlerClass
        def invoke(cl,ref,lengths,raw):
            h=object.__new__(cl);h.path='/v1/completions' if ref else '/v1/generate'
            h.headers=Message()
            for v in lengths:h.headers['Content-Length']=str(v)
            h.rfile=Mock(wraps=io.BytesIO(raw));h.wfile=io.BytesIO();h.send_response=Mock()
            h.send_header=Mock();h.end_headers=Mock();h.do_POST()
            return h,h.send_response.call_args.args[0]
        for c,ref in ((h1,True),(h2,False)):
            for vals in ([],[2,2]):
                h,code=invoke(c,ref,vals,b'{}');self.assertEqual(code,400);h.rfile.read.assert_not_called()
        for n in (0,MAX_BODY_BYTES+1):
            h,code=invoke(h1,True,[n],b'{}');self.assertEqual(code,413);h.rfile.read.assert_not_called()
        for n in (1,MAX_BODY_BYTES):
            raw=b'0' if n==1 else b'{}'+b' '*(n-2)
            h,code=invoke(h1,True,[n],raw);self.assertEqual(code,200);h.rfile.read.assert_called_once_with(n)
