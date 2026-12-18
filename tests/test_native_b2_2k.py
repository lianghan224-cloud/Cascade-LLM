"""Real CPU BF16 paging, protected metadata and CLI; never a CUDA result."""
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from copy import copy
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
from layer_streaming.attention.paged.native_flash_sdpa import NATIVE_FLASH_SDPA_DECODE_2K as SINGLE, OP_NAME
from layer_streaming.attention.paged.native_flash_sdpa_b2 import VARLEN_OP
from layer_streaming.attention.paged.native_flash_sdpa_b2_2k import (
    NAME, DECODE_WORKSPACE_BYTES, PREFILL_WORKSPACE_BYTES, NativeFlashSDPAB2_2KDecodeBackend,
)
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
from tests.test_native_b2_provider import ints
from tools.serve_gloo_pp_cpu import main

GATHER="gather_sdpa_prefill"


def tensor(n,h):
    return torch.zeros(n,h,128,dtype=torch.bfloat16,device="cpu")


def request_with(sizes,queries=None):
    queries=(1,)*len(sizes) if queries is None else queries
    counts=tuple((s+15)//16 for s in sizes)
    pages=tuple(reversed(range(sum(counts))))
    logical=tuple(j for n in counts for j in range(n))
    valid=tuple(min(16,s-16*j) for s,n in zip(sizes,counts) for j in range(n))
    range_pos=tuple(pos for s,q in zip(sizes,queries) for pos in range(s-q,s))
    batch=PagedBatchView(
        tuple(range(1,len(sizes)+1)),ints((0,*accumulate(queries))),ints((0,*accumulate(counts))),
        ints(pages),ints(logical),ints(valid),ints(sizes),ints(queries),ints(tuple((s-1)%16+1 for s in sizes)),
        SlotMapping(ints(()),ints(())),ints(range_pos),16,0,
        host_query_lengths=queries,host_sequence_lengths=sizes)
    selected=SelectedPageView(batch.flat_block_table,batch.block_table_indptr,
                              batch.flat_logical_block_ids,batch.flat_page_valid_tokens,"dense",True,{})
    key=(torch.arange(258*8*16*128,dtype=torch.int32).remainder(401).view(258,8,16,128)-200).bfloat16()
    value=-key
    for p,n in zip(pages,valid):
        key[p,:,n:]=float("nan")
        value[p,:,n:]=float("nan")
    return PagedAttentionInput(tensor(sum(queries),32),key,value,batch,16,32,8,128,
                               1/math.sqrt(128),True,"bf16","bf16",selected)


class NativeB22k(unittest.TestCase):
    def setUp(self):
        self.stack=ExitStack()
        self.addCleanup(self.stack.close)
        self.d=PagedAttentionDispatcher(default_paged_registry(),NAME,prefill_provider_name=GATHER)
        self.backend=self.d.attention_backend
        for target,val in (
            ("layer_streaming.attention.paged.dispatcher.detected_architecture","sm86"),
            ("torch.cuda.get_device_capability",(8,6)),
            ("layer_streaming.attention.paged.native_flash_sdpa.NativeFlashSDPADecodeBackend.admit_stream",None),
        ):
            self.stack.enter_context(patch(target,return_value=val))
        self.varlen_resolver=self.stack.enter_context(patch(
            "layer_streaming.attention.paged.native_flash_sdpa_b2.native_varlen_flash_op"))
        self.dense_resolver=self.stack.enter_context(patch(
            "layer_streaming.attention.paged.native_flash_sdpa.native_flash_op"))
        self.varlen=self.varlen_resolver.return_value
        self.varlen.side_effect=lambda q,*a,**kw:(q.clone(),None,None,None,None)
        self.dense=self.dense_resolver.return_value
        self.dense.side_effect=lambda q,*a,**kw:(q.clone(),)
        self.gather=self.stack.enter_context(patch(
            "layer_streaming.attention.paged.reference.F.scaled_dot_product_attention",side_effect=lambda q,*a,**kw:torch.zeros_like(q)))

    def make_runtime(self,count=258,reserved=0):
        reg=default_paged_registry(load_cuda=False)
        reg.register(PagedProviderBundle(name=NAME,attention_backend=self.backend,
                                        kv_kernel_backend=TorchPagedKVKernelBackend()))
        with patch("layer_streaming.kv.runtime.validate_runtime_provider",return_value=self.backend):
            return PagedKVRuntime(layer_count=1,num_query_heads=32,num_kv_heads=8,head_dim=128,
                page_count=count,page_size=16,device="cpu",dtype=torch.bfloat16,
                policy=KVPolicy(attention_backend=NAME),prefill_backend=GATHER,
                provider_registry=reg,reserved_free_pages=reserved)

    def test_packed_max_bytes_cross_page_and_exact_repeated_bits(self):
        self.assertIs(type(self.backend),NativeFlashSDPAB2_2KDecodeBackend)
        self.assertEqual(KVPolicy().attention_backend,"generic_cuda")
        for n,m in ((2048,2049),(2049,2050),(2050,2050)):
            self.varlen.reset_mock()
            req=request_with((n,m))
            r=self.d.execute(req)
            self.varlen.assert_called_once()
            self.dense.assert_not_called()
            q,k,v,cq,ck,mq,mk,drop,causal,debug=self.varlen.call_args.args
            self.assertIs(q,req.query)
            self.assertEqual((cq.tolist(),ck.tolist(),mq,mk),([0,1,2],[0,n,n+m],1,max(n,m)))
            self.assertEqual((cq.dtype,ck.dtype),(torch.int32,torch.int32))
            self.assertEqual((drop,causal,debug),(0.,False,False))
            self.assertEqual(self.varlen.call_args.kwargs,{"scale":1/math.sqrt(128)})
            ptr=req.batch_view.block_table_indptr.tolist()
            phy=req.batch_view.flat_block_table.tolist()
            val=req.batch_view.flat_page_valid_tokens.tolist()
            for pool,out in ((req.key_pool_view,k),(req.value_pool_view,v)):
                for row,(a,b) in enumerate(zip(ptr,ptr[1:])):
                    part=torch.cat([pool[phy[i],:,:val[i],:].transpose(0,1) for i in range(a,b)])
                    seg=out[slice(0,n) if row==0 else slice(n,n+m)]
                    self.assertTrue(torch.equal(seg,part.repeat_interleave(4,dim=1)))
            self.assertEqual(r.provider_metrics["attention_operator_calls"],1)
            self.assertEqual(r.provider_metrics["attention_batch_size"],2)
            self.assertEqual(r.provider_metrics["workspace_bytes"],DECODE_WORKSPACE_BYTES)
            self.assertEqual(r.provider_metrics["known_packing_bytes"],(n+m)*(16384+256)+24)
            self.assertEqual(self.d.last_decision["native_tick"],"native_packed_varlen_b2_2k")
            self.assertEqual(self.d.last_decision["native_op"],VARLEN_OP)
        self.assertEqual(r.provider_metrics["known_packing_bytes"],68_224_024)
        self.gather.assert_not_called()

    def test_singleton_uses_exact_original_b1_2k_and_gather(self):
        original=PagedAttentionDispatcher(self.d.registry,SINGLE,prefill_provider_name=GATHER)
        req=request_with((2050,))
        base=original.execute(req,phase="decode").output
        args=self.dense.call_args
        actual=self.d.execute(req,phase="decode")
        for first,second in zip(args.args,self.dense.call_args.args):
            self.assertEqual(first.stride(),second.stride())
            self.assertTrue(torch.equal(first,second))
        self.assertEqual(args.kwargs,self.dense.call_args.kwargs)
        self.assertTrue(torch.equal(base,actual.output))
        self.assertEqual(actual.provider_metrics["actual_attention_provider"],SINGLE)
        self.assertEqual(actual.provider_metrics["native_op"],OP_NAME)
        self.assertEqual(actual.provider_metrics["native_tick"],"planned_native_singleton")
        self.d.execute(request_with((2048,),(2048,)),phase="prefill")
        self.assertEqual(self.d.last_decision["selection_mode"],"configured_prefill")
        self.gather.assert_called_once()
        self.varlen.assert_not_called()

    def test_profile_abi_rejections_before_dispatch_and_resolver(self):
        q=request_with((2049,2050))
        pages=q.batch_view.flat_block_table.clone()
        pages[-1]=pages[0]
        b=q.batch_view
        bad=(
            request_with((2050,2051)),request_with((2049,),(2049,)),
            request_with((2048,),(2,)),request_with((2048,17),(2048,1)),
            replace(q,batch_view=replace(b,flat_block_table=pages),
                    selected_pages=replace(q.selected_pages,flat_page_ids=pages)),
            replace(q,batch_view=replace(b,query_positions=ints((2047,2049)))),
            replace(q,batch_view=replace(b,tail_valid_tokens=ints((1,3)))),
            replace(q,value_pool_view=q.value_pool_view.half()),
            replace(q,value_pool_view=q.value_pool_view.transpose(1,2).contiguous().transpose(1,2)),
            replace(q,return_logsumexp=True),replace(q,causal=False),
        )
        for req in bad:
            with self.subTest(visible=req.batch_view.host_sequence_lengths):
                with self.assertRaises((KVUnsupportedError,ValueError)):
                    self.d.execute(req)
                self.assertFalse(self.d._engine_invoked)
        with self.assertRaises(KVUnsupportedError):
            self.d.execute(q,phase="prefill")
        self.assertFalse(self.d._engine_invoked)
        self.varlen_resolver.assert_not_called()
        self.dense_resolver.assert_not_called()
        self.gather.assert_not_called()

    def test_usable_pages_rejected_before_store_and_append_limits(self):
        with patch("layer_streaming.kv.runtime.GPUKVStore") as alloc:
            with self.assertRaisesRegex(KVUnsupportedError,"258 usable pages"):
                self.make_runtime(258,1)
            alloc.assert_not_called()
        with self.make_runtime(260,2) as rt:
            self.assertEqual(rt.page_pool.reserved_free_pages,2)
            with self.assertRaisesRegex(KVUnsupportedError,"2051"):
                rt.create_request(2052)
            a,b=rt.create_request(2051),rt.create_request(2051)
            for states,counts in (((a,),(2049,)),((a,b),(1,1)),((a,a),(1,1))):
                with self.assertRaises(KVUnsupportedError):
                    rt.append(states,0,tensor(sum(counts),8),tensor(sum(counts),8),counts)
                self.assertEqual(rt.page_pool.allocated_pages,0)
            rt.append((a,),0,tensor(2048,8),tensor(2048,8),(2048,))
            with self.assertRaisesRegex(KVUnsupportedError,"chunked"):
                rt.append((a,),0,tensor(2,8),tensor(2,8),(2,))
            rt.append((a,),0,tensor(1,8),tensor(1,8),(1,))
            rt.append((a,),0,tensor(1,8),tensor(1,8),(1,))
            with self.assertRaisesRegex(KVUnsupportedError,"2050"):
                rt.append((a,),0,tensor(1,8),tensor(1,8),(1,))
            rt.release(a); rt.release(b)
            self.assertEqual(rt.page_pool.allocated_pages,0)

    def test_real_stale_generation_before_packing(self):
        with self.make_runtime() as rt:
            states=tuple(rt.create_request(2051) for _ in range(2))
            for s,n in zip(states,(2048,2049)):
                # Long second prefix must be built through a full 2048 and an append.
                p=min(n,2048)
                rt.append((s,),0,tensor(p,8),tensor(p,8),(p,))
                if n>p:
                    rt.append((s,),0,tensor(1,8),tensor(1,8),(1,))
            rt.append(states,0,tensor(2,8),tensor(2,8),(1,1))
            h=states[1].block_table.handles
            old=h[-1]
            stale=copy(old)
            stale.generation+=1
            h[-1]=stale
            try:
                with self.assertRaisesRegex(KVLifecycleError,"stale PageHandle"):
                    rt.attend(states,0,tensor(2,32),(1,1),phase="decode")
                self.varlen_resolver.assert_not_called()
            finally:
                h[-1]=old
            for s in states: rt.release(s)
            self.assertEqual(rt.page_pool.allocated_pages,0)

    def scheduler(self,rt,work_item_cap=2048):
        ex=object.__new__(Llama31DecodeExecutor)
        ex.config=SimpleNamespace(max_position_embeddings=131072,vocab_size=128256)
        ex.kv_cache=object()
        ex.top_k=10
        ex.requestwise_linear=True
        runtime=SimpleNamespace(device=rt.device,max_work_item_requests=2,max_work_item_tokens=work_item_cap)
        return ex,ContinuousBatchScheduler(rt,ex,runtime,max_active=2,max_batch_size=2,
                                            prefill_chunk_tokens=2048)

    def stub(self,rt,history):
        def run(executor,runtime,ids,tokens,positions):
            states=executor.kv_cache.states
            q=tuple(map(len,tokens))
            phase="prefill" if all(s.sequence_length==0 for s in states) else "decode"
            rt.append(states,0,tensor(sum(q),8),tensor(sum(q),8),q)
            out=rt.attend(states,0,tensor(sum(q),32),q,query_positions=positions,phase=phase)
            history.append((tuple(ids),tuple(s.sequence_length for s in states),q,out.provider_metrics))
            return {rid:(torch.arange(10.,0.,-1.),torch.arange(10)) for rid in ids}
        return run

    def test_real_paged_schedule_full_prefills_two_true_pairs_and_caps(self):
        with self.make_runtime() as rt:
            ex,s=self.scheduler(rt)
            original=ex.kv_cache
            self.addCleanup(s.close)
            with self.assertRaisesRegex(ValueError,"full Prefill cap"):
                s.submit(1,range(2049),SamplingConfig(top_k=1,max_new_tokens=1))
            with self.assertRaisesRegex(ValueError,"context length"):
                s.submit(1,range(2048),SamplingConfig(top_k=1,max_new_tokens=4))
            with self.assertRaisesRegex(ValueError,"full Prefill <=2048"):
                self.scheduler(rt,2047)
            self.assertEqual((len(s.queued),rt.page_pool.allocated_pages),(0,0))
            history=[]
            with patch("layer_streaming.batch_scheduler.run_batch_work_item",side_effect=self.stub(rt,history)):
                s.submit(1,range(2047),SamplingConfig(top_k=1,max_new_tokens=3))
                s.submit(2,range(2048),SamplingConfig(top_k=1,max_new_tokens=3))
                for _ in range(4): s.step()
            self.assertEqual([(ids,sizes,q) for ids,sizes,q,_ in history],
                             [((1,),(2047,),(2047,)),((2,),(2048,),(2048,)),
                              ((1,2),(2048,2049),(1,1)),((1,2),(2049,2050),(1,1))])
            self.assertEqual([r[3]["provider"] for r in history],[GATHER,GATHER,NAME,NAME])
            self.assertEqual(self.varlen.call_count,2)
            self.dense.assert_not_called()
            self.assertEqual(rt.dispatcher.routing_summary()["reference_fallback_calls"],0)
            self.assertFalse(s.active)
            self.assertEqual(rt.page_pool.allocated_pages,0)
            self.assertIs(ex.kv_cache,original)

    def test_cancel_planned_singleton_late_join_and_failure_cleans_no_retry(self):
        with self.make_runtime() as rt:
            ex,s=self.scheduler(rt)
            original=ex.kv_cache
            self.addCleanup(s.close)
            history=[]
            with patch("layer_streaming.batch_scheduler.run_batch_work_item",side_effect=self.stub(rt,history)):
                s.submit(1,range(2045),SamplingConfig(top_k=1,max_new_tokens=6))
                s.submit(2,range(2047),SamplingConfig(top_k=1,max_new_tokens=4))
                for _ in range(3): s.step()
                self.assertEqual(self.varlen.call_count,1)
                s.cancel(2)
                s.step()
                self.assertEqual(history[-1][0],(1,))
                self.assertEqual(history[-1][3]["actual_attention_provider"],SINGLE)
                self.assertEqual(self.dense.call_count,1)
                s.submit(3,range(17),SamplingConfig(top_k=1,max_new_tokens=3))
                s.step()
                self.assertEqual(history[-1][0],(3,))
                self.assertEqual(history[-1][3]["provider"],GATHER)
                self.varlen.side_effect=RuntimeError("injected long kernel failure")
                with self.assertRaisesRegex(RuntimeError,"injected long kernel failure"):
                    s.step()
                self.assertEqual(self.varlen.call_count,2)
                self.assertEqual(self.dense.call_count,1)  # planned only, never retry
                self.assertEqual(self.gather.call_count,3)
                self.assertFalse(s.active)
                self.assertEqual(rt.page_pool.allocated_pages,0)
                self.assertIs(ex.kv_cache,original)


class NativeB22kCLI(unittest.TestCase):
    def test_cli_true_config_work_ceiling_split_workspace_and_negative(self):
        with tempfile.TemporaryDirectory() as d:
            cfg=LlamaConfig(vocab_size=128256,hidden_size=4096,intermediate_size=14336,
                num_hidden_layers=32,num_attention_heads=32,num_key_value_heads=8,
                max_position_embeddings=131072,rope_theta=500000,torch_dtype="bfloat16",
                rope_scaling=dict(rope_type="llama3",factor=8.0,low_freq_factor=1.0,
                                  high_freq_factor=4.0,original_max_position_embeddings=8192))
            cfg.save_pretrained(d)
            args=["--checkpoint",d,"--device","cuda","--mode","single","--plan-only",
                  "--max-active","2","--max-batch-size","2","--prefill-chunk-tokens","2048",
                  "--page-count","258","--host-budget-mib","19456","--native-b2-2k"]
            out=StringIO()
            with patch("tools.serve_gloo_pp_cpu.CheckpointManifest.from_path") as manifests, \
                 patch("tools.serve_gloo_pp_cpu.require_visible_cuda",side_effect=AssertionError("CPU plan reached CUDA")), \
                 redirect_stdout(out):
                main(args)
                manifests.assert_called_once()
                for extra in (["--page-count","257"],["--max-active","4"],["--prefetch-depth","1"],
                              ["--prefill-chunk-tokens","1024"],["--host","0.0.0.0"],
                              ["--requestwise-numerics"],["--native-b2"],
                              ["--kv-attention-backend",SINGLE]):
                    with self.subTest(option=extra),redirect_stderr(StringIO()),self.assertRaises(SystemExit):
                        main([*args,*extra])
            plan=json.loads(out.getvalue())
            p=plan["native_b2_2k"]
            self.assertEqual((p["decode"],p["singleton_decode"],p["prefill"]),(NAME,SINGLE,GATHER))
            self.assertEqual((p["max_context"],p["max_visible"],p["max_full_prefill"],p["model_work_item_tokens"]),
                             (2051,2050,2048,2048))
            self.assertEqual((p["workspace_reserve_bytes"],p["prefill_workspace_reserve_bytes"]),
                             (DECODE_WORKSPACE_BYTES,PREFILL_WORKSPACE_BYTES))
            self.assertEqual(plan["ranks"][0]["kv_capacity_bytes"],516<<20)
            self.assertEqual((plan["lm_head"],p["embedding"]),("resident","streamed"))
            self.assertEqual((plan["slots"],plan["prefetch_depth"]),(2,2))
            self.assertFalse(p["fallback"])
            self.assertFalse(p["workspace_estimate_is_measured"])


if __name__=="__main__":
    unittest.main(verbosity=2)
