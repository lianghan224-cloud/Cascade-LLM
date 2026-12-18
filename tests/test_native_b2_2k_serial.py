"""Serial B2-2K real paging and dense BF16 operands, CUDA is mocked."""
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from copy import copy
from dataclasses import replace
from io import StringIO
import json
import math
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from transformers import LlamaConfig

from layer_streaming.attention.paged.dispatcher import PagedAttentionDispatcher, default_paged_registry
from layer_streaming.attention.paged.native_flash_sdpa import NATIVE_FLASH_SDPA_DECODE_2K as B1, OP_NAME
from layer_streaming.attention.paged.native_flash_sdpa_b2_2k_serial import (
    NAME, PAIR_TICK, NativeFlashSDPAB2_2KSerialAttentionBackend,
)
from layer_streaming.batch_scheduler import ContinuousBatchScheduler
from layer_streaming.chat import SamplingConfig
from layer_streaming.kv import PagedKVRuntime
from layer_streaming.kv.errors import KVLifecycleError, KVUnsupportedError
from layer_streaming.kv.kernel_backend import TorchPagedKVKernelBackend
from layer_streaming.kv_policy import KVPolicy
from layer_streaming.llama31 import Llama31DecodeExecutor
from layer_streaming.providers.base import PagedProviderBundle
from tests.test_native_b2_2k import GATHER, request_with, tensor
from tests.test_native_b2_provider import ints
from tools.serve_gloo_pp_cpu import main


class NativeSerialAttention(unittest.TestCase):
    def setUp(self):
        self.stack=ExitStack()
        self.addCleanup(self.stack.close)
        self.reg=default_paged_registry()
        self.dispatch=PagedAttentionDispatcher(self.reg,NAME,prefill_provider_name=GATHER)
        self.backend=self.dispatch.attention_backend
        self.assertIs(type(self.backend),NativeFlashSDPAB2_2KSerialAttentionBackend)
        for target,value in (
            ("layer_streaming.attention.paged.dispatcher.detected_architecture","sm86"),
            ("torch.cuda.get_device_capability",(8,6)),
            ("layer_streaming.attention.paged.native_flash_sdpa.NativeFlashSDPADecodeBackend.admit_stream",None),
        ):
            self.stack.enter_context(patch(target,return_value=value))
        self.varlen=self.stack.enter_context(patch(
            "layer_streaming.attention.paged.native_flash_sdpa_b2.native_varlen_flash_op",
            side_effect=AssertionError("serial must never resolve varlen")))
        self.resolver=self.stack.enter_context(patch(
            "layer_streaming.attention.paged.native_flash_sdpa.native_flash_op"))
        self.dense=self.resolver.return_value
        self.dense.side_effect=lambda q,k,v,**kw:(q.clone()+k[:, :, -1:, :],)
        self.gather=self.stack.enter_context(patch(
            "layer_streaming.attention.paged.reference.F.scaled_dot_product_attention",
            side_effect=lambda q,*a,**kw:torch.zeros_like(q)))

    def test_pair_calls_original_dense_native_with_exact_bits_and_strides(self):
        untouched=PagedAttentionDispatcher(self.reg,B1,prefill_provider_name=GATHER)
        for sizes in ((2048,2049),(2049,2050)):
            req=request_with(sizes)
            for i in (0,1):
                req.query[i].fill_(i+1)
            payloads,expected_rows=[],[]
            for i,n in enumerate(sizes):
                # Test-only slicing to construct an independent original B1
                # decoder input with precisely the same original pages.
                before=req.batch_view
                left,right=before.block_table_indptr.tolist()[i:i+2]
                pages=before.flat_block_table[left:right]
                logical=before.flat_logical_block_ids[left:right]
                valid=before.flat_page_valid_tokens[left:right]
                ptr=ints((0,right-left))
                batch=replace(before,request_ids=(before.request_ids[i],),
                              block_table_indptr=ptr,flat_block_table=pages,
                              flat_logical_block_ids=logical,flat_page_valid_tokens=valid,
                              query_lengths=ints((1,)),query_indptr=ints((0,1)),
                              sequence_lengths=ints((n,)),tail_valid_tokens=before.tail_valid_tokens[i:i+1],
                              query_positions=ints((n-1,)),host_query_lengths=(1,),host_sequence_lengths=(n,))
                selected=replace(req.selected_pages,flat_page_ids=pages,block_table_indptr=ptr,
                                 logical_block_ids=logical,page_valid_tokens=valid)
                reference=replace(req,query=req.query[i:i+1],batch_view=batch,selected_pages=selected)
                expected_rows.append(untouched.execute(reference).output)
                payloads.append(self.dense.call_args)
            self.dense.reset_mock()
            actual=self.dispatch.execute(req)
            self.assertEqual(self.dense.call_count,2)
            for seen,ref,n in zip(self.dense.call_args_list,payloads,sizes):
                self.assertEqual(seen.kwargs,ref.kwargs)
                self.assertEqual(seen.kwargs,{"scale":1/math.sqrt(128),"dropout_p":0.,
                                              "is_causal":False,"return_debug_mask":False})
                self.assertEqual(seen.args[1].shape,(1,32,n,128))
                for a,b in zip(seen.args,ref.args):
                    self.assertEqual(a.stride(),b.stride())
                    self.assertTrue(torch.equal(a.view(torch.int16),b.view(torch.int16)))
            self.assertTrue(torch.equal(actual.output,torch.cat(expected_rows)))
            m=actual.provider_metrics
            self.assertEqual((m["actual_attention_provider"],m["provider"],m["native_tick"],m["native_op"]),
                             (B1,NAME,PAIR_TICK,OP_NAME))
            self.assertEqual((m["attention_operator_calls"],m["attention_batch_size"]),(2,2))
            self.assertFalse(m["fused_attention"])
            self.assertFalse(m["shared_packed_row_index"])
            self.assertEqual(self.dispatch.last_decision["native_tick"],PAIR_TICK)
            self.assertEqual(self.dispatch.routing_summary()["reference_fallback_calls"],0)
        self.gather.assert_not_called()
        self.varlen.assert_not_called()

    def test_static_uses_only_dense_and_invalid_second_row_rejects_before_any_op(self):
        self.backend.validate_profile(KVPolicy(attention_backend=NAME),GATHER,"cuda:0",(32,8,128))
        self.resolver.assert_called_once()
        self.resolver.reset_mock()
        q=request_with((2048,2049))
        bad=q.batch_view.flat_block_table.clone()
        bad[-1]=bad[0]
        with patch("layer_streaming.attention.paged.native_flash_sdpa_b2_pack.build_lookup",
                   side_effect=AssertionError("serial path cannot build a packed lookup")):
            cases=(
                replace(q,batch_view=replace(q.batch_view,flat_block_table=bad),
                        selected_pages=replace(q.selected_pages,flat_page_ids=bad)),
                replace(q,batch_view=replace(q.batch_view,query_positions=ints((2047,2047)))),
                replace(q,batch_view=replace(q.batch_view,tail_valid_tokens=ints((16,2)))),
                request_with((2048,2051)),request_with((2049,),(2049,)),
                request_with((2048,),(2,)),request_with((2048,17),(2048,1)),
            )
            for req in cases:
                with self.assertRaises((KVUnsupportedError,ValueError)):
                    self.dispatch.execute(req)
                self.assertFalse(self.dispatch._engine_invoked)
            self.resolver.assert_not_called()
            self.dense.assert_not_called()
            self.varlen.assert_not_called()
            self.gather.assert_not_called()
            self.dispatch.execute(q)
            self.assertEqual(self.dense.call_count,2)

    def manager(self):
        reg=default_paged_registry(load_cuda=False)
        reg.register(PagedProviderBundle(name=NAME,attention_backend=self.backend,
                                        kv_kernel_backend=TorchPagedKVKernelBackend()))
        with patch("layer_streaming.kv.runtime.validate_runtime_provider",return_value=self.backend):
            return PagedKVRuntime(layer_count=1,num_query_heads=32,num_kv_heads=8,head_dim=128,
                page_count=258,page_size=16,device="cpu",dtype=torch.bfloat16,
                policy=KVPolicy(attention_backend=NAME),prefill_backend=GATHER,provider_registry=reg)

    def schedule(self,rt):
        ex=object.__new__(Llama31DecodeExecutor)
        ex.config=SimpleNamespace(max_position_embeddings=131072,vocab_size=128256)
        original=object()
        ex.kv_cache=original
        ex.top_k=10
        ex.requestwise_linear=True
        sched=ContinuousBatchScheduler(rt,ex,SimpleNamespace(device=rt.device,max_work_item_tokens=2048),
                                        max_active=2,max_batch_size=2,prefill_chunk_tokens=2048)
        history,work=[],[]
        def run(executor,runtime,ids,tokens,positions):
            states=executor.kv_cache.states
            q=tuple(map(len,tokens))
            work.append((tuple(ids),q))
            phase="prefill" if all(s.sequence_length==0 for s in states) else "decode"
            rt.append(states,0,tensor(sum(q),8),tensor(sum(q),8),q)
            out=rt.attend(states,0,tensor(sum(q),32),q,query_positions=positions,phase=phase)
            history.append((tuple(ids),tuple(s.sequence_length for s in states),q,out.provider_metrics))
            return {rid:(torch.arange(10.,0.,-1.),torch.arange(10)) for rid in ids}
        self.stack.enter_context(patch("layer_streaming.batch_scheduler.run_batch_work_item",side_effect=run))
        self.addCleanup(sched.close)
        return ex,original,sched,history,work

    def test_actual_pair_work_singletons_and_release(self):
        with self.manager() as rt:
            ex,old,s,history,work=self.schedule(rt)
            s.submit(1,range(2047),SamplingConfig(top_k=1,max_new_tokens=3))
            s.submit(2,range(2048),SamplingConfig(top_k=1,max_new_tokens=3))
            for _ in range(4):
                s.step()
            self.assertEqual(work,[((1,),(2047,)),((2,),(2048,)),((1,2),(1,1)),((1,2),(1,1))])
            self.assertEqual([t[1] for t in history],[(2047,),(2048,),(2048,2049),(2049,2050)])
            self.assertEqual([t[3]["provider"] for t in history],[GATHER,GATHER,NAME,NAME])
            self.assertEqual([t[3]["attention_operator_calls"] for t in history[2:]],[2,2])
            self.assertEqual(self.dense.call_count,4)
            self.assertEqual(self.gather.call_count,2)
            self.assertIs(ex.kv_cache,old)
            self.assertEqual(rt.page_pool.allocated_pages,0)
            self.varlen.assert_not_called()

    def test_reduce_width_then_second_op_failure_aborts_pair_without_publication(self):
        with self.manager() as rt:
            ex,old,s,history,work=self.schedule(rt)
            s.submit(1,range(2044),SamplingConfig(top_k=1,max_new_tokens=7))
            s.submit(2,range(2046),SamplingConfig(top_k=1,max_new_tokens=5))
            for _ in range(3):
                s.step()
            self.assertEqual(self.dense.call_count,2)
            s.cancel(2)
            self.assertEqual(set(s.step()),{1})
            self.assertEqual(history[-1][3]["native_tick"],"planned_native_singleton")
            self.assertEqual(history[-1][3]["actual_attention_provider"],B1)
            self.assertEqual(self.dense.call_count,3)
            s.submit(3,range(17),SamplingConfig(top_k=1,max_new_tokens=3))
            s.step()
            self.assertEqual(history[-1][3]["provider"],GATHER)
            def fails_second(q,*a,**kw):
                if self.dense.call_count==5:
                    raise RuntimeError("injected row two dense failure")
                return (q.clone(),)
            self.dense.side_effect=fails_second
            raw_count=len(history)
            with self.assertRaisesRegex(RuntimeError,"injected row two"):
                s.step()
            self.assertEqual(len(history),raw_count)
            self.assertEqual(work[-1],((1,3),(1,1)))
            self.assertEqual(self.dense.call_count,5)
            self.assertEqual(self.gather.call_count,3)
            self.assertFalse(s.active)
            self.assertIs(ex.kv_cache,old)
            self.assertEqual(rt.page_pool.allocated_pages,0)
            self.assertEqual(rt.dispatcher.routing_summary()["reference_fallback_calls"],0)
            self.varlen.assert_not_called()

    def test_stale_second_handle_rejected_before_first_call(self):
        with self.manager() as rt:
            a,b=rt.create_request(2051),rt.create_request(2051)
            for state,n in ((a,2047),(b,2048)):
                rt.append((state,),0,tensor(n,8),tensor(n,8),(n,))
            rt.append((a,b),0,tensor(2,8),tensor(2,8),(1,1))
            table=b.block_table.handles
            original=table[-1]
            stale=copy(original)
            stale.generation+=1
            table[-1]=stale
            try:
                with self.assertRaisesRegex(KVLifecycleError,"stale PageHandle"):
                    rt.attend((a,b),0,tensor(2,32),(1,1),phase="decode")
                self.resolver.assert_not_called()
                self.dense.assert_not_called()
            finally:
                table[-1]=original
            for state in (a,b): rt.release(state)
            self.assertEqual(rt.page_pool.allocated_pages,0)


class NativeSerialAttentionCLI(unittest.TestCase):
    def test_serial_cli_separate_and_reports_unfused(self):
        with tempfile.TemporaryDirectory() as d:
            LlamaConfig(vocab_size=128256,hidden_size=4096,intermediate_size=14336,
                num_hidden_layers=32,num_attention_heads=32,num_key_value_heads=8,
                max_position_embeddings=131072,rope_theta=500000,torch_dtype="bfloat16",
                rope_scaling=dict(rope_type="llama3",factor=8.0,low_freq_factor=1.0,
                                  high_freq_factor=4.0,original_max_position_embeddings=8192)).save_pretrained(d)
            args=["--checkpoint",d,"--device","cuda","--mode","single","--plan-only",
                  "--max-active","2","--max-batch-size","2","--prefill-chunk-tokens","2048",
                  "--page-count","258","--host-budget-mib","19456","--native-b2-2k-serial-attention"]
            out=StringIO()
            with patch("tools.serve_gloo_pp_cpu.CheckpointManifest.from_path"), \
                 patch("tools.serve_gloo_pp_cpu.require_visible_cuda",side_effect=AssertionError("CPU plan reached CUDA")), \
                 redirect_stdout(out):
                main(args)
                for flags in (["--native-b2-2k"],["--native-b4-short"],["--page-count","257"],
                              ["--prefill-chunk-tokens","512"]):
                    with redirect_stderr(StringIO()),self.assertRaises(SystemExit):
                        main(args+flags)
            data=json.loads(out.getvalue())
            self.assertNotIn("native_b2_2k",data)
            profile=data["native_b2_2k_serial_attention"]
            self.assertEqual((profile["decode"],profile["singleton_decode"],profile["prefill"]),(NAME,B1,GATHER))
            self.assertEqual(profile["attention_calls_by_width"],{"1":1,"2":2})
            self.assertFalse(profile["fused_attention"])
            self.assertFalse(profile["fallback"])
            self.assertEqual((profile["max_full_prefill"],profile["max_visible"],profile["max_context"]),(2048,2050,2051))


if __name__=="__main__":
    unittest.main()
