import math
import sys
import threading
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest import mock

import torch

from layer_streaming.attention.paged.abi import PagedAttentionInput
from layer_streaming.attention.paged.dispatcher import default_paged_registry
from layer_streaming.attention.paged.native_flash_sdpa import (
    NATIVE_FLASH_SDPA_DECODE_2K,
    NativeFlashSDPA2KDecodeBackend,
    NativeFlashSDPADecodeBackend,
)
from layer_streaming.kv.batch_state import PagedBatchView
from layer_streaming.kv.errors import KVUnsupportedError
from layer_streaming.kv.execution import KVExecutionCoordinator
from layer_streaming.kv.page_view import SelectedPageView
from layer_streaming.kv.runtime import PagedKVRuntime
from layer_streaming.kv.slot_mapping import SlotMapping
from tools.run_llama31 import parse_args


def fixture(seq, pages=None):
    count=(seq+15)//16
    # Deliberately reorder physical pages; the final logical page has a short tail.
    ids=list(reversed(range(count)))
    valid=[min(16,seq-16*i) for i in range(count)]
    I=lambda x: torch.tensor(x,dtype=torch.int32)
    batch=PagedBatchView(
        (1,), I([0,1]), I([0,count]), I(ids), I(range(count)), I(valid),
        I([seq]), I([1]), I([valid[-1]]), SlotMapping(I([]),I([])), I([seq-1]),
        16,0,host_query_lengths=(1,),host_sequence_lengths=(seq,),
    )
    selected=SelectedPageView(batch.flat_block_table,batch.block_table_indptr,
                              batch.flat_logical_block_ids,batch.flat_page_valid_tokens,"dense",True,{})
    rng=torch.Generator().manual_seed(771+seq)
    q=torch.randn((1,32,128),generator=rng).bfloat16()
    k=torch.randn((count,8,16,128),generator=rng).bfloat16()
    v=torch.randn((count,8,16,128),generator=rng).bfloat16()
    request=PagedAttentionInput(q,k,v,batch,16,32,8,128,1/math.sqrt(128),True,"bf16","bf16",selected)
    # Adversarial large invalid tail values must not enter correct compact input.
    if valid[-1]<16:
        k[ids[-1],:,valid[-1]:,:].fill_(666)
        v[ids[-1],:,valid[-1]:,:].fill_(-666)
    return request,ids,valid


class NativeFlash2KTest(unittest.TestCase):
    types=(NativeFlashSDPA2KDecodeBackend,)

    def test_explicit_command_and_registry_keep_old_default(self):
        r=default_paged_registry()
        baseline=r.get("generic_cuda")
        for args,name in (([],"generic_cuda"),
                          (["--kv-attention-backend",NATIVE_FLASH_SDPA_DECODE_2K],NATIVE_FLASH_SDPA_DECODE_2K)):
            with mock.patch.object(sys,"argv",["run_llama31","--checkpoint","local",*args]):
                self.assertEqual(parse_args().kv_attention_backend,name)
            self.assertIs(type(r.get(name).kv_kernel_backend),type(baseline.kv_kernel_backend))
        old=r.get("native_flash_sdpa_decode").attention_backend
        self.assertEqual(old.max_visible_length,64)
        with self.assertRaisesRegex(KVUnsupportedError,"max_length"):
            old.validate_request_length(65)
        self.assertEqual([t().workspace_bytes for t in self.types],[64<<20])

    def test_2051_reservation_2050_visible_split_and_before_any_append(self):
        for t in self.types:
            b=t()
            runtime=object.__new__(PagedKVRuntime)
            runtime._lock=threading.RLock()
            runtime._closed=False
            runtime._provider_admission=b
            runtime.request_table=mock.Mock()
            runtime._active_tier_admit=mock.Mock()
            with self.assertRaisesRegex(KVUnsupportedError,"max_length"):
                runtime.create_request(2052)
            runtime.request_table.create.assert_not_called()
            runtime._active_tier_admit.assert_not_called()
            runtime.create_request(2051)
            self.assertEqual(runtime.request_table.create.call_args.kwargs["max_length"],2051)
            b.admit_append((SimpleNamespace(sequence_length=2049,pending_append=None),),(1,))
            state=SimpleNamespace(sequence_length=2050,pending_append=None)
            e=KVExecutionCoordinator(SimpleNamespace(_provider_admission=b,ownership=mock.Mock()))
            with self.assertRaisesRegex(KVUnsupportedError,"bounded 2050-token"):
                e.append((state,),0,None,None,(1,))
            e.runtime.ownership.begin_append.assert_not_called()
            b.admit_append((SimpleNamespace(sequence_length=2050,
                           pending_append=SimpleNamespace(start=2049,token_count=1)),),(1,))

    def test_real_operator_operands_mocked_at_2050_and_inverse_bfloat_math(self):
        req,ids,valid=fixture(2050)
        latter={
            "key": torch.cat([req.key_pool_view[p,:,:n,:] for p,n in zip(ids,valid)],dim=1).unsqueeze(0),
            "value": torch.cat([req.value_pool_view[p,:,:n,:] for p,n in zip(ids,valid)],dim=1).unsqueeze(0),
        }
        outputs=[]
        for t in self.types:
            b=t()
            def same_input(q,k,v,**opts):
                self.assertEqual(opts,{"dropout_p":0.0,"is_causal":False,
                                       "return_debug_mask":False,"scale":1/math.sqrt(128)})
                self.assertEqual(k.dtype,torch.bfloat16)
                self.assertEqual(b.operand_layout, "repeat_kv")
                self.assertEqual(q.shape,(1,32,1,128))
                self.assertTrue(torch.equal(k,latter["key"].repeat_interleave(4,1)))
                self.assertTrue(torch.equal(v,latter["value"].repeat_interleave(4,1)))
                p=torch.softmax(q.float() @ k.float().transpose(-2,-1) * opts["scale"],dim=-1)
                return ((p @ v.float()).bfloat16(),)
            with self.subTest(provider=t.name), mock.patch.object(b,"admit_stream"),                  mock.patch.object(torch.cuda,"get_device_capability",return_value=(8,6)),                  mock.patch("layer_streaming.attention.paged.native_flash_sdpa.native_flash_op",
                            return_value=same_input):
                out=b.decode(req)
            self.assertEqual(out.provider_metrics["native_operand_layout"], b.operand_layout)
            outputs.append(out.output)
        q = req.query.reshape(1, 32, 1, 128).float()
        k = latter["key"].repeat_interleave(4, 1).float()
        v = latter["value"].repeat_interleave(4, 1).float()
        expected = (torch.softmax((q @ k.transpose(-2, -1)) * (1 / math.sqrt(128)), dim=-1) @ v)
        self.assertTrue(torch.equal(outputs[0], expected.bfloat16().reshape_as(req.query)))

    def test_old_and_repeated_operand_layout_match_short_length(self):
        old=NativeFlashSDPADecodeBackend()
        long=NativeFlashSDPA2KDecodeBackend()
        req,ids,valid=fixture(17)
        q=req.query.reshape(1,32,1,128)
        operands=(q,req.key_pool_view,req.value_pool_view,ids,valid,17)
        for a,b in zip(old._prepare_operands(*operands),long._prepare_operands(*operands),strict=True):
            self.assertEqual(a.stride(),b.stride())
            self.assertTrue(torch.equal(a.view(torch.int16),b.view(torch.int16)))

    def test_over_visible_cap_and_malformed_partial_page_reject_before_native_op(self):
        bad,_,_=fixture(2051)
        req,_,_=fixture(2050)
        wrong_tail=replace(req,batch_view=replace(req.batch_view,
                                       tail_valid_tokens=torch.tensor([3],dtype=torch.int32)))
        for t in self.types:
            b=t()
            for request, why in ((bad,"bounded 2050-token"),(wrong_tail,"visible page metadata")):
                with self.subTest(provider=t.name,why=why), mock.patch.object(b,"admit_stream"),                      mock.patch("layer_streaming.attention.paged.native_flash_sdpa.native_flash_op") as op:
                    with self.assertRaisesRegex(KVUnsupportedError,why):
                        b.decode(request)
                    op.assert_not_called()
