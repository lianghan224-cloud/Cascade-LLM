"""Explicit ragged Native/Gather service, real CPU SDPA and independent paged FP64 oracle. No GPU."""
from contextlib import ExitStack
from dataclasses import replace
from itertools import accumulate
from unittest.mock import patch
import math
import unittest
import torch

from tests.test_native_varlen_research import plan, request
from layer_streaming.attention.paged import native_varlen_research as v
from layer_streaming.attention.paged.dispatcher import PagedAttentionDispatcher
from layer_streaming.attention.paged.reference import GatherSDPAPrefillBackend
from layer_streaming.kv.errors import KVUnsupportedError


def shape(sizes,qs):
    r=request(sizes);b=r.batch_view
    i=lambda z: torch.tensor(z,dtype=torch.int32)
    pos=tuple(j for s,q in zip(sizes,qs) for j in range(s-q,s))
    batch=replace(b,query_indptr=i(list(accumulate((0,*qs)))),query_lengths=i(qs),
                  query_positions=i(pos),host_query_lengths=tuple(qs))
    g=torch.Generator().manual_seed(97)
    q=torch.randn(sum(qs),r.num_query_heads,r.head_dim,generator=g).bfloat16()
    return replace(r,batch_view=batch,query=q)


def oracle(r):
    b=r.batch_view;ans=[]; off=0
    for i,(s,q) in enumerate(zip(b.host_sequence_lengths,b.host_query_lengths)):
        lo,hi=map(int,b.block_table_indptr[i:i+2]);physical=b.flat_block_table[lo:hi].tolist()
        def row(t):
            return torch.cat([t[page] for page in physical],dim=1)[:,:s].double()
        k,vv=row(r.key_pool_view),row(r.value_pool_view)
        for j in range(q):
            end=s-q+j+1; hs=[]
            for h in range(r.num_query_heads):
                kh=h//(r.num_query_heads//r.num_kv_heads)
                weights=(k[kh,:end]@r.query[off+j,h].double()*r.softmax_scale).softmax(0)
                hs.append(weights@vv[kh,:end])
            ans.append(torch.stack(hs))
        off+=q
    return torch.stack(ans)


class NativeRaggedPrefill(unittest.TestCase):
    def setUp(self):
        self.plan=plan(max_prefill_tokens=8,max_prefill_batch_tokens=18)
        self.reg=self.plan.registry()
        self.backend=self.reg.get(v.NAME).attention_backend
        self.leaf=self.reg.get(v.PREFILL).attention_backend
        self.d=PagedAttentionDispatcher(self.reg,v.NAME,allow_reference=False,prefill_provider_name=v.PREFILL)
        stack=ExitStack();self.addCleanup(stack.close)
        # Substitute only environment assertions: tensors/page mapping/SDPA/dispatcher stay real CPU.
        stack.enter_context(patch.object(v.NativeVarlenResearchPlan,'check_ordinal'))
        stack.enter_context(patch.object(v.NativeVarlenResearchBackend,'admit_stream'))
        stack.enter_context(patch('layer_streaming.attention.paged.dispatcher.detected_architecture',return_value='sm89'))
        self.op=stack.enter_context(patch.object(v.abi,'native_varlen_flash_op',
                                       side_effect=AssertionError('wrongly ran Native Decode during Prefill')))

    def test_explicit_routes_true_sdpa_and_numerics(self):
        for sizes,qs,kind in [((2,6,4),(2,6,4),'full_prefill'),((17,30,45),(6,3,8),'chunked_prefill'),
                              ((17,30,45),(1,1,1),'short_suffix'),((18,31,32),(1,2,3),'short_suffix')]:
            with self.subTest(kind=kind):
                r=shape(sizes,qs); wanted=oracle(r)
                with patch('torch.nn.functional.scaled_dot_product_attention',
                           wraps=torch.nn.functional.scaled_dot_product_attention) as ops:
                    out=self.d.execute(r,phase='prefill')
                self.assertEqual(ops.call_count,len(qs)); self.assertEqual(self.op.call_count,0)
                self.assertEqual(self.d.last_decision['workload'],kind)
                self.assertEqual(self.d.last_decision['selected'],self.leaf.name)
                self.assertEqual(self.d.last_decision['selection_mode'],'configured_prefill')
                self.assertTrue(out.provider_metrics['full_kv_workspace'])
                self.assertLessEqual(out.provider_metrics['workspace_bytes'],self.backend.prefill_workspace_bytes)
                torch.testing.assert_close(out.output.double(),wanted,atol=.05,rtol=.05)

    def test_partial_or_invalid_abi_fails_before_operator_and_stays_research(self):
        r=shape((17,18,33),(3,2,1));old=plan(max_prefill_tokens=8).registry()
        old_d=PagedAttentionDispatcher(old,v.NAME,allow_reference=False,prefill_provider_name=v.PREFILL)
        self.assertNotIn('short_suffix',GatherSDPAPrefillBackend().workload_kinds)
        with patch('torch.nn.functional.scaled_dot_product_attention',side_effect=AssertionError('unexpected SDPA')) as op:
            for act in (lambda:old_d.execute(r,phase='prefill'),lambda:self.d.execute(r,phase='decode'),lambda:self.d.execute(r,phase='unknown-phase'),
                        lambda:self.d.execute(shape((21,20,19),(8,8,8)),phase='prefill'),
                        lambda:self.d.execute(shape((18,14),(9,3)),phase='prefill'),
                        lambda:self.leaf.prepare_budgeted_ragged_prefill(r,1)):
                with self.assertRaises((ValueError,RuntimeError)):act()
            b=r.batch_view;bad=b.flat_block_table.clone();bad[int(b.block_table_indptr[1])]=bad[0]
            shared=replace(r,batch_view=replace(b,flat_block_table=bad),
                           selected_pages=replace(r.selected_pages,flat_page_ids=bad))
            with self.assertRaisesRegex(KVUnsupportedError,"share a physical page"):self.d.execute(shared,phase='prefill')
            self.assertEqual(op.call_count,0)
        self.assertEqual(self.op.call_count,0)
        with self.assertRaises(ValueError):plan(max_prefill_tokens=8,max_prefill_batch_tokens=4)
        self.leaf.workload_kinds=('full_prefill',)
        with self.assertRaisesRegex(ValueError,"drifted"):self.plan.verify_registry(self.reg,v.NAME,v.PREFILL)
