"""Actual CPU Gather vs logical FP64; same-row dual-intent Decode injects only the physical CUDA leaf."""
from contextlib import ExitStack
from dataclasses import replace
from unittest import TestCase, mock
import numpy as np
import torch
from layer_streaming.attention.paged import native_varlen_research as var
from layer_streaming.attention.paged.dispatcher import PagedAttentionDispatcher
from tests.test_a4_physical_independent import real_request
from tests.test_dynamic_varlen_independent import packed_output


def answers(req,logical):
    h,k=req.num_query_heads,req.num_kv_heads
    ix=0;ans=[]
    for (K,V),s,q in zip(logical,req.batch_view.host_sequence_lengths,req.batch_view.host_query_lengths):
        K=K.double().numpy();V=V.double().numpy()
        for j in range(q):
            n=s-q+j+1;x=req.query[ix].double().numpy();o=[]
            for z in range(h):
                a=(K[:n,z//(h//k)]@x[z])*req.softmax_scale
                w=np.exp(a-np.max(a));o.append(w@V[:n,z//(h//k)]/w.sum())
            ans.append(np.stack(o));ix+=1
    return torch.from_numpy(np.stack(ans))


def dense_pool(req):
    return replace(req,key_pool_view=req.key_pool_view.contiguous(),value_pool_view=req.value_pool_view.contiguous())


class IndependentDualIntent(TestCase):
    def test_same_physical_input_different_work_intents_and_crossing_query(self):
        geometry=(4,2,16)
        p=var.NativeVarlenResearchPlan(var.AttentionTarget('sm89'),device_index=0,geometry=geometry,
            page_size=16,max_visible_length=96,max_batch_requests=5,max_prefill_tokens=8,
            max_prefill_batch_tokens=15,workspace_bytes=8<<20)
        reg=p.registry();backend=reg.get(var.NAME).attention_backend
        d=PagedAttentionDispatcher(reg,var.NAME,prefill_provider_name=var.PREFILL)
        dec_calls=[]
        def fake(q,k,v,cuq,cuk,mq,mk,drop,causal,debug,*,scale):
            self.assertEqual((mq,drop,causal,debug),(1,0.,False,False))
            dec_calls.append((tuple(cuq.tolist()),tuple(cuk.tolist())))
            return (torch.from_numpy(packed_output(q,k,v,cuk)).bfloat16().contiguous(),)
        with ExitStack() as ctx:
            ctx.enter_context(mock.patch.object(type(p),'check_ordinal',return_value=torch.device('cpu')))
            ctx.enter_context(mock.patch.object(type(backend),'admit_stream'))
            ctx.enter_context(mock.patch('layer_streaming.attention.paged.dispatcher.detected_architecture',return_value='sm89'))
            ctx.enter_context(mock.patch.object(var.abi,'native_varlen_flash_op',return_value=fake))
            ctx.enter_context(mock.patch('layer_streaming.attention.paged.native_flash_sdpa.native_flash_op',side_effect=AssertionError('dense Native fallback')))
            sdpa=ctx.enter_context(mock.patch('torch.nn.functional.scaled_dot_product_attention',wraps=torch.nn.functional.scaled_dot_product_attention))
            same,arr=real_request(geometry,16,queries=(1,1,1,1,1),seqs=(17,9,33,5,46))
            with self.assertRaisesRegex((ValueError,RuntimeError),'wrong geometry, layout'):d.execute(same,phase='prefill')
            same=dense_pool(same)
            gold=answers(same,arr)
            a=d.execute(same,phase='prefill');self.assertEqual(d.last_decision['workload'],'short_suffix')
            self.assertEqual((d.last_decision['selected'],sdpa.call_count,len(dec_calls)),(var.PREFILL,5,0))
            torch.testing.assert_close(a.output.double(),gold,atol=.05,rtol=.05)
            b=d.execute(same,phase='decode')
            self.assertEqual(d.last_decision['native_op'],var.abi.VARLEN_OP)
            self.assertEqual((b.provider_metrics['actual_attention_provider'],b.provider_metrics['attention_batch_size'],sdpa.call_count,len(dec_calls)),(var.NAME,5,5,1))
            self.assertEqual(dec_calls,[((0,1,2,3,4,5),(0,17,26,59,64,110))])
            self.assertTrue(torch.equal(b.output,gold.bfloat16()))
            many,arr=real_request(geometry,16,queries=(4,3,5),seqs=(18,33,21))
            self.assertEqual((many.batch_view.query_positions.tolist()[:4],many.batch_view.query_positions.tolist()[4:7]),([14,15,16,17],[30,31,32]))
            many=dense_pool(many)
            o=d.execute(many,phase='prefill')
            torch.testing.assert_close(o.output.double(),answers(many,arr),atol=.05,rtol=.05)
            self.assertEqual((d.last_decision['selected'],sdpa.call_count,len(dec_calls)),(var.PREFILL,8,1))
            with self.assertRaises((ValueError,RuntimeError)):d.execute(many,phase='decode')
            too_many,_=real_request(geometry,16,queries=(8,8),seqs=(18,33))
            with self.assertRaises((ValueError,RuntimeError)):d.execute(dense_pool(too_many),phase='prefill')
            self.assertEqual((sdpa.call_count,len(dec_calls),d.routing_summary()['reference_fallback_calls']),(8,1,0))
