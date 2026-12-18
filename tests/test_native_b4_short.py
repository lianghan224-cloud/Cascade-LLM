"""Real CPU tests of Native short B4; CUDA op/physical device are mocked."""
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from dataclasses import replace
from io import StringIO
from itertools import accumulate
import json
import math
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from transformers import LlamaConfig

from layer_streaming.attention.paged.abi import PagedAttentionInput
from layer_streaming.attention.paged.dispatcher import PagedAttentionDispatcher, default_paged_registry
from layer_streaming.attention.paged.native_flash_sdpa import OP_NAME
from layer_streaming.attention.paged.native_flash_sdpa_b2 import NAME as B2_NAME, VARLEN_OP
from layer_streaming.attention.paged.native_flash_sdpa_b4_short import (
    NAME, WORKSPACE_BYTES, NativeFlashSDPAB4ShortBackend,
)
from layer_streaming.attention.paged.native_flash_sdpa_b2_pack import prepare_lookup_torch
from layer_streaming.batch_scheduler import ContinuousBatchScheduler
from layer_streaming.chat import SamplingConfig
from layer_streaming.kv import PagedKVRuntime
from layer_streaming.kv.batch_state import PagedBatchView
from layer_streaming.kv.errors import KVLifecycleError, KVUnsupportedError
from layer_streaming.kv.kernel_backend import TorchPagedKVKernelBackend
from layer_streaming.kv.page_view import SelectedPageView
from layer_streaming.kv.slot_mapping import SlotMapping
from layer_streaming.kv_policy import KVPolicy
from layer_streaming.llama31 import Llama31DecodeExecutor
from layer_streaming.providers.base import PagedProviderBundle
from tests.test_native_b2_provider import ints, pair
from tests.test_native_flash_sdpa_decode import fixture
from tools.serve_gloo_pp_cpu import main


def make_batch(lengths=(16,17,35,64), pages=((9,),(0,8),(4,2,6),(3,7,1,5))):
    rows=len(lengths)
    ptr=(0,*accumulate(map(len,pages)))
    physical=tuple(p for row in pages for p in row)
    logical=tuple(j for row in pages for j,_ in enumerate(row))
    valid=tuple(min(16,n-16*j) for n,row in zip(lengths,pages) for j,_ in enumerate(row))
    batch=PagedBatchView(
        tuple(range(10,10+rows)),ints(range(rows+1)),ints(ptr),ints(physical),ints(logical),
        ints(valid),ints(lengths),ints((1,)*rows),ints(tuple((s-1)%16+1 for s in lengths)),
        SlotMapping(ints(()),ints(())),ints(tuple(s-1 for s in lengths)),16,0,
        host_query_lengths=(1,)*rows,host_sequence_lengths=lengths,
    )
    selected=SelectedPageView(batch.flat_block_table,batch.block_table_indptr,
                              batch.flat_logical_block_ids,batch.flat_page_valid_tokens,"dense",True,{})
    k=(torch.arange(16*8*16*128,dtype=torch.int32).remainder(401).view(16,8,16,128)-200).bfloat16()
    v=-k
    for pool in (k,v):
        for p,n in zip(physical,valid):
            pool[p,:,n:]=float("nan")
    return PagedAttentionInput(
        torch.zeros(rows,32,128,dtype=torch.bfloat16),k,v,batch,16,32,8,128,
        1/math.sqrt(128),True,"bf16","bf16",selected)


def assert_packet_equal(test, actual, expected):
    aa,ak=actual
    ea,ek=expected
    test.assertEqual(ak,ek)
    test.assertEqual(len(aa),len(ea))
    for produced, frozen in zip(aa,ea):
        if isinstance(produced,torch.Tensor):
            test.assertTrue(torch.equal(produced,frozen))
            test.assertEqual(produced.stride(),frozen.stride())
        else:
            test.assertEqual(produced,frozen)


class NativeB4ShortCPU(unittest.TestCase):
    def setUp(self):
        self.backend=NativeFlashSDPAB4ShortBackend()
        self.reg=default_paged_registry()
        self.d=PagedAttentionDispatcher(self.reg,NAME,prefill_provider_name="gather_sdpa_prefill")
        self.stack=ExitStack()
        self.addCleanup(self.stack.close)
        for target,value in (
            ("layer_streaming.attention.paged.dispatcher.detected_architecture","sm86"),
            ("torch.cuda.get_device_capability",(8,6)),
            ("layer_streaming.attention.paged.native_flash_sdpa.NativeFlashSDPADecodeBackend.admit_stream",None),
        ):
            self.stack.enter_context(patch(target,return_value=value))
        self.varlen=self.stack.enter_context(patch(
            "layer_streaming.attention.paged.native_flash_sdpa_b2.native_varlen_flash_op")).return_value
        self.dense=self.stack.enter_context(patch(
            "layer_streaming.attention.paged.native_flash_sdpa.native_flash_op")).return_value
        self.varlen.side_effect=lambda q,*a,**k:(q.clone(),None,None,None,None)
        self.dense.side_effect=lambda q,*a,**k:(q.clone(),)

    def test_exact_four_row_operands_repeated_and_causal(self):
        req=make_batch()
        result=self.d.execute(req,phase="decode")
        self.varlen.assert_called_once()
        self.dense.assert_not_called()
        args,kwargs=self.varlen.call_args
        q,k,v,cuq,cuk,maxq,maxk,dropout,causal,debug=args
        self.assertEqual((cuq.tolist(),cuk.tolist(),maxq,maxk),([0,1,2,3,4],[0,16,33,68,132],1,64))
        self.assertEqual((cuq.dtype,cuk.dtype),(torch.int32,torch.int32))
        self.assertEqual((dropout,causal,debug),(0.,False,False))
        self.assertEqual(kwargs,{"scale":1/math.sqrt(128)})
        for pool,out in ((req.key_pool_view,k),(req.value_pool_view,v)):
            for start,end,items in [
                (0,16,((9,16),)),(16,33,((0,16),(8,1))),
                (33,68,((4,16),(2,16),(6,3))),
                (68,132,((3,16),(7,16),(1,16),(5,16))),
            ]:
                expect=torch.cat([pool[p,:,:n,:].transpose(0,1) for p,n in items]).repeat_interleave(4,dim=1)
                self.assertTrue(torch.equal(out[start:end],expect))
        self.assertIs(q,req.query)
        self.assertEqual(result.provider_metrics["attention_batch_size"],4)
        self.assertEqual(result.provider_metrics["attention_operator_calls"],1)
        self.assertEqual(result.provider_metrics["workspace_bytes"],WORKSPACE_BYTES)
        self.assertEqual(self.d.last_decision["native_op"],VARLEN_OP)
        self.assertEqual(self.d.last_decision["native_tick"],"native_packed_varlen_b4")
        self.assertEqual(KVPolicy().attention_backend,"generic_cuda")

    def test_max_bytes_and_cross_row_contamination_exclusions(self):
        full=make_batch((64,)*4,tuple(tuple(range(4*i,4*i+4)) for i in range(4)))
        plan=prepare_lookup_torch(full,expected_device="cpu",host_abi_type=PagedAttentionInput,rows=4)
        self.assertEqual(plan.metrics()["known_packing_bytes"],4_259_880)
        self.assertEqual(plan.metrics()["repeated_kv_payload_bytes"],4_194_304)
        self.assertEqual(plan.metrics()["compact_kv_temporary_bytes"],0)
        self.assertLess(plan.metrics()["known_packing_bytes"],WORKSPACE_BYTES)
        alias=ints((9,0,8,4,2,6,3,7,1,0))
        req=make_batch()
        cases=(replace(req,batch_view=replace(req.batch_view,flat_block_table=alias),
                       selected_pages=replace(req.selected_pages,flat_page_ids=alias)),
               replace(req,batch_view=replace(req.batch_view,query_positions=ints((15,16,33,63)))),
               replace(req,batch_view=replace(req.batch_view,tail_valid_tokens=ints((16,1,2,16)))),
               replace(req,value_pool_view=req.value_pool_view.half()),
               replace(req,return_logsumexp=True),
               make_batch((16,17,35),((9,),(0,8),(4,2,6))),
               make_batch((16,17,35,65),((9,),(0,8),(4,2,6),(3,7,1,5,10))),
              )
        for bad in cases:
            with self.subTest(sizes=bad.batch_view.host_sequence_lengths), \
                 self.assertRaises((ValueError,KVUnsupportedError)):
                self.d.execute(bad,phase="decode")
            self.assertFalse(self.d._engine_invoked)
        self.varlen.assert_not_called()
        self.dense.assert_not_called()

    def test_raw_width_three_is_not_a_route_before_operator_resolution(self):
        bad=make_batch((16,17,35),((9,),(0,8),(4,2,6)))
        with patch("layer_streaming.attention.paged.native_flash_sdpa_b2.native_varlen_flash_op") as resolver:
            with self.assertRaisesRegex(KVUnsupportedError,"exactly four"):
                self.d.execute(bad,phase="decode")
            resolver.assert_not_called()
        self.varlen.assert_not_called()
        self.dense.assert_not_called()
        self.assertFalse(self.d._engine_invoked)

    def test_width_one_and_two_match_original_op_payload_exactly(self):
        old=PagedAttentionDispatcher(self.reg,B2_NAME,prefill_provider_name="gather_sdpa_prefill")
        for req,op,tick,name,symbol in (
            (fixture(n=17,q=1),self.dense,"planned_native_singleton","native_flash_sdpa_decode",OP_NAME),
            (pair(),self.varlen,"native_packed_varlen_b2",B2_NAME,VARLEN_OP),
        ):
            prev=old.execute(req)
            frozen=op.call_args
            actual=self.d.execute(req)
            assert_packet_equal(self,op.call_args,frozen)
            self.assertTrue(torch.equal(prev.output,actual.output))
            self.assertEqual(actual.provider_metrics["actual_attention_provider"],name)
            self.assertEqual(actual.provider_metrics["native_op"],symbol)
            self.assertEqual(actual.provider_metrics["workspace_bytes"],prev.provider_metrics["workspace_bytes"])
            self.assertEqual(actual.provider_metrics["native_operand_layout"],
                             prev.provider_metrics["native_operand_layout"])
            self.assertEqual(self.d.last_decision["native_tick"],tick)

    def runtime(self):
        reg=default_paged_registry(load_cuda=False)
        reg.register(PagedProviderBundle(name=NAME,attention_backend=self.backend,
                                        kv_kernel_backend=TorchPagedKVKernelBackend()))
        with patch("layer_streaming.kv.runtime.validate_runtime_provider",return_value=self.backend):
            return PagedKVRuntime(layer_count=1,num_query_heads=32,num_kv_heads=8,head_dim=128,
                page_count=16,page_size=16,device="cpu",dtype=torch.bfloat16,
                policy=KVPolicy(attention_backend=NAME),prefill_backend="gather_sdpa_prefill",
                provider_registry=reg)

    def test_real_scheduler_coordinator_late_join_cancel_and_no_fallback(self):
        with self.runtime() as rt:
            engine=object.__new__(Llama31DecodeExecutor)
            engine.config=SimpleNamespace(max_position_embeddings=131072,vocab_size=128256)
            engine.kv_cache=object()
            original=engine.kv_cache
            engine.requestwise_linear=True
            engine.top_k=10
            calls=[]
            def run(executor,model,ids,tokens,pos):
                lens=tuple(map(len,tokens)); states=executor.kv_cache.states
                def create(heads):
                    return torch.zeros(sum(lens),heads,128,dtype=torch.bfloat16,device="cpu")
                is_prefill=all(s.sequence_length==0 for s in states)
                rt.append(states,0,create(8),create(8),lens)
                result=rt.attend(states,0,create(32),lens,query_positions=pos,
                                 phase="prefill" if is_prefill else "decode")
                calls.append((tuple(ids),str(result.provider_metrics["provider"]),
                              result.provider_metrics.get("native_tick"),
                              result.provider_metrics.get("selected_pin_count")))
                return {i:(torch.arange(10.,0.,-1.),torch.arange(10)) for i in ids}
            s=ContinuousBatchScheduler(rt,engine,SimpleNamespace(device=rt.device),
                max_active=4,max_batch_size=4,prefill_chunk_tokens=64,max_queued=8)
            with patch("layer_streaming.batch_scheduler.run_batch_work_item",side_effect=run):
                for i,n in ((1,15),(2,16),(3,17),(4,33)):
                    s.submit(i,range(n),SamplingConfig(top_k=1,max_new_tokens=12,temperature=0))
                for _ in range(6): s.step()
                self.assertEqual([len(r[0]) for r in calls],[1,1,2,1,1,4])
                self.assertEqual(calls[-1][:3],((1,2,3,4),NAME,"native_packed_varlen_b4"))
                self.assertGreater(calls[-1][3], 4)  # pins are physical pages, not requests
                s.cancel(2)
                s.step();s.step();s.step()
                triples=calls[-3:]
                self.assertEqual([r[0] for r in triples],[(1,3),(4,1),(3,4)])
                self.assertTrue(all(r[2]=="native_packed_varlen_b2" for r in triples))
                self.assertEqual({i:sum(i in r[0] for r in triples) for i in (1,3,4)},
                                 {1:2,3:2,4:2})
                s.submit(5,tuple(range(19)),SamplingConfig(top_k=1,max_new_tokens=12,temperature=0))
                s.step()
                self.assertEqual(calls[-1][:2],((5,),"gather_sdpa_prefill"))
                s.step()
                self.assertEqual(set(calls[-1][0]),{1,3,4,5})
                self.assertEqual(calls[-1][2],"native_packed_varlen_b4")
                count=self.varlen.call_count
                self.varlen.side_effect=RuntimeError("width4 failure, never replay")
                with self.assertRaisesRegex(RuntimeError,"never replay"): s.step()
                self.assertEqual(self.varlen.call_count,count+1)
                self.dense.assert_not_called()
                self.assertFalse(s.active)
                self.assertEqual(rt.page_pool.allocated_pages,0)
                self.assertIs(engine.kv_cache,original)
                self.assertEqual(rt.dispatcher.routing_summary()["reference_fallback_calls"],0)
            s.close()

    def test_four_row_stale_generation_rejected_under_real_coordinator(self):
        with self.runtime() as rt:
            states=tuple(rt.create_request(64) for _ in range(4))
            def zeros(n,h):
                return torch.zeros(n,h,128,dtype=torch.bfloat16,device="cpu")
            for s,n in zip(states,(15,16,17,33)):
                rt.append((s,),0,zeros(n,8),zeros(n,8),(n,))
            rt.append(states,0,zeros(4,8),zeros(4,8),(1,)*4)
            handles=states[2].block_table.handles
            real=handles[0]
            from copy import copy
            stale=copy(real)
            stale.generation+=1
            handles[0]=stale
            try:
                with self.assertRaisesRegex(KVLifecycleError,"stale PageHandle"):
                    rt.attend(states,0,zeros(4,32),(1,)*4,phase="decode")
                self.varlen.assert_not_called()
            finally:
                handles[0]=real
            for s in states: rt.release(s)
            self.assertEqual(rt.page_pool.allocated_pages,0)


class NativeB4ShortCLI(unittest.TestCase):
    def test_real_plan_command_without_weights_and_opt_in_negatives(self):
        with tempfile.TemporaryDirectory() as d:
            cfg=LlamaConfig(vocab_size=128256,hidden_size=4096,intermediate_size=14336,
                num_hidden_layers=32,num_attention_heads=32,num_key_value_heads=8,
                max_position_embeddings=131072,rope_theta=500000,torch_dtype="bfloat16",
                rope_scaling=dict(rope_type="llama3",factor=8.0,low_freq_factor=1.0,
                                  high_freq_factor=4.0,original_max_position_embeddings=8192))
            cfg.save_pretrained(d)  # config only; no tensor or CUDA context
            args=["--checkpoint",d,"--device","cuda","--mode","single","--plan-only",
                  "--max-active","4","--max-batch-size","4","--prefill-chunk-tokens","64","--native-b4-short"]
            out=StringIO()
            with patch("tools.serve_gloo_pp_cpu.CheckpointManifest.from_path") as contents, \
                 patch("tools.serve_gloo_pp_cpu.require_visible_cuda",
                       side_effect=AssertionError("CPU plan touched CUDA")),redirect_stdout(out):
                main(args)
                contents.assert_called_once()
            data=json.loads(out.getvalue())
            self.assertEqual(data["native_b4_short"]["decode"],NAME)
            self.assertEqual(data["native_b4_short"]["decode_widths"],[1,2,4])
            self.assertEqual(data["native_b4_short"]["workspace_reserve_bytes"],WORKSPACE_BYTES)
            self.assertEqual(data["native_b4_short"]["three_ready"],"planned_width2_rotation")
            self.assertEqual(data["lm_head"],"resident")
            for flags in (["--max-active","3"],["--page-count","15"],["--host","0.0.0.0"],
                          ["--native-b2"],["--prefill-chunk-tokens","32"]):
                with self.subTest(flags=flags),redirect_stderr(StringIO()),self.assertRaises(SystemExit):
                    main(args+flags)
