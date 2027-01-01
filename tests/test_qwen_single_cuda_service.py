import argparse
from contextlib import contextmanager, redirect_stderr
from http.client import HTTPConnection
import io
import json
import socket
import struct
from threading import Event, Thread
from time import monotonic, sleep
from types import SimpleNamespace
import unittest
from unittest import mock

import torch

from layer_streaming import ContinuousBatchScheduler, SamplingConfig, batch_scheduler
from layer_streaming.kv import PagedKVRuntime
from layer_streaming.kv_policy import KVPolicy
from layer_streaming.service import StreamingBatchService, make_http_server
from tools.qwen_single_cuda_service import (
    CAPACITY, MAX_PREFILL, PAGE_COUNT, SingleRequestWorkRuntime, validate_qwen_service_args,
)


class QwenSingleServeTest(unittest.TestCase):
    def test_profile_requires_loopback_explicit_cap_and_single_queue_worker(self):
        args = dict(mode="single",device="cuda",devices=None,layer_counts=None,host="127.0.0.1",
                    aligned_bf16=False,resident_lm_head=False,requestwise_numerics=False,
                    expert_cache_mib=0,gpu_memory_budget_mib=None,chat_template_date=None,
                    kv_attention_backend="native_flash_sdpa_decode",kv_prefill_backend="gather_sdpa_prefill",
                    max_active=1,max_batch_size=1,max_queued=32,page_size=16,page_count=PAGE_COUNT,
                    prefill_chunk_tokens=MAX_PREFILL)
        parser=argparse.ArgumentParser()
        with mock.patch.dict("os.environ",{},clear=True):
            validate_qwen_service_args(SimpleNamespace(**args),parser)
            generic = dict(args, kv_attention_backend="generic_cuda", page_count=7, prefill_chunk_tokens=81)
            limits = validate_qwen_service_args(SimpleNamespace(**generic), parser)
            self.assertEqual((limits.max_request_length, limits.max_visible_length), (112, 81))
            for bad in (dict(page_count=5), dict(max_active=2), dict(host="0.0.0.0"),
                        dict(kv_prefill_backend=None), dict(page_size=32)):
                with self.subTest(bad=bad), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    validate_qwen_service_args(SimpleNamespace(**dict(generic, **bad)), parser)
            long_args = {**args, "kv_attention_backend": "native_flash_sdpa_decode_2k",
                         "page_count": 129, "prefill_chunk_tokens": 2050}
            long = validate_qwen_service_args(SimpleNamespace(**long_args),parser)
            self.assertEqual((long.max_request_length, long.max_visible_length), (2051, 2050))
            for key, value in (
                ("mode","pp2"),("device","cpu"),("host","0.0.0.0"),("max_active",2),("max_batch_size",2),
                ("max_queued",33),("page_count",PAGE_COUNT+1),("prefill_chunk_tokens",MAX_PREFILL-1),
                ("kv_attention_backend",None),("kv_attention_backend","native_flash_sdpa_decode_mha"),
                ("kv_prefill_backend",None),("aligned_bf16",True),
            ):
                with self.subTest(key=key), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    validate_qwen_service_args(SimpleNamespace(**{**args,key:value}),parser)

    @contextmanager
    def running(self, *, pull=False, capacity=CAPACITY):
        # Real paged request ownership on CPU; no GPU/native-op claims here.
        page_count = (capacity + 15) // 16
        prefill = MAX_PREFILL if capacity == CAPACITY else capacity - 1
        with PagedKVRuntime(layer_count=1,num_query_heads=2,num_kv_heads=1,head_dim=4,
                            page_count=page_count,page_size=16,device="cpu",dtype=torch.bfloat16,
                            policy=KVPolicy(attention_backend="reference_paged_exact"),
                            allow_reference=True) as kv:
            stub=SimpleNamespace(device=torch.device("cpu"))
            exec=SimpleNamespace(top_k=2,kv_cache=None,
                                 config=SimpleNamespace(vocab_size=16,max_position_embeddings=40960))
            sched=ContinuousBatchScheduler(kv,exec,SingleRequestWorkRuntime(stub,prefill),
                    max_queued=1,max_active=1,prefill_chunk_tokens=prefill,max_batch_size=1,
                    max_context_tokens=capacity)
            svc=StreamingBatchService(sched,pull_delivery=pull)
            srv=make_http_server(svc,readiness=lambda:(svc.is_ready(),{"model_type":"qwen3"}))
            worker=Thread(target=srv.serve_forever,kwargs={"poll_interval":0.01},daemon=True)
            worker.start()
            try:
                yield svc,kv,srv.server_port
            finally:
                srv.shutdown()
                srv.server_close()
                worker.join(timeout=2)
                svc.close()

    def request(self,port,method,path,body=None):
        conn=HTTPConnection("127.0.0.1",port,timeout=5)
        try:
            headers={} if body is None else {"Content-Type":"application/json"}
            conn.request(method,path,body=None if body is None else json.dumps(body),headers=headers)
            res=conn.getresponse()
            return res.status,res.getheader("Content-Type"),res.read()
        finally:
            conn.close()

    def test_readiness_and_reject_context_or_queue_before_stream_header(self):
        with self.running() as (svc,kv,port):
            code,_,body=self.request(port,"GET","/healthz")
            self.assertEqual((code,json.loads(body)["status"]),(200,"ready"))
            with mock.patch.object(kv,"create_request") as create:
                code,ct,_=self.request(port,"POST","/v1/generate",
                        {"prompt_tokens":[2]*CAPACITY,"sampling":{"top_k":1,"max_new_tokens":1}})
                self.assertEqual((code,ct),(400,"application/json"))
                create.assert_not_called()
                self.assertFalse(svc.streams)
                svc.submit(1,[2],sampling=SamplingConfig(top_k=1,max_new_tokens=1))
                code,ct,body=self.request(port,"POST","/v1/generate",
                        {"request_id":2,"prompt_tokens":[2],"sampling":{"top_k":1,"max_new_tokens":1}})
                self.assertEqual((code,ct),(400,"application/json"))
                self.assertIn("queue is full",json.loads(body)["error"])
                create.assert_not_called()
            svc.close()
            code,_,body=self.request(port,"GET","/healthz")
            self.assertEqual((code,json.loads(body)["status"]),(503,"not_ready"))
            self.assertEqual(kv.profile_stats()["kv_pool_allocated_pages"],0)

    def test_http_sse_completion_and_active_disconnect_release_actual_cpu_pages(self):
        with self.running() as (svc,kv,port):
            seen=[]
            def work(executor,runtime,request_ids,tokens,positions):
                self.assertEqual(len(request_ids),1)
                state=executor.kv_cache.states[0]
                n=len(tokens[0])
                seen.append((request_ids[0],n))
                k=torch.ones((n,1,4),dtype=torch.bfloat16)
                kv.append((state,),0,k,k,(n,))
                return {request_ids[0]:(torch.tensor([2.0,1.0]),torch.tensor([5,2]))}
            with mock.patch.object(batch_scheduler,"run_batch_work_item",side_effect=work):
                code,ct,body=self.request(port,"POST","/v1/generate",
                        {"request_id":1,"prompt_tokens":[2,3],
                         "sampling":{"top_k":1,"max_new_tokens":2}})
                self.assertEqual(code,200)
                self.assertTrue(ct.startswith("text/event-stream"))
                self.assertEqual(body.count(b"event: token"),2)
                self.assertIn(b'"finish_reason":"length"',body)
                self.assertEqual(seen,[(1,2),(1,1)])
                self.assertEqual(kv.profile_stats()["kv_pool_allocated_pages"],0)

                svc.submit(2,[2,3],sampling=SamplingConfig(top_k=1,max_new_tokens=8))
                svc.pump()  # get exactly one work item before closing the stream
                self.assertEqual(kv.profile_stats()["active_requests"],1)
                self.assertGreater(kv.profile_stats()["kv_pool_allocated_pages"],0)
                with mock.patch.object(svc,"_start_background"):
                    stream=svc.stream(2)
                    self.assertIn(b"event: token",next(stream))
                    stream.close()
                self.assertIn((2,"cancelled"),svc.scheduler.recent)
                self.assertNotIn(2,svc.scheduler.requests)
                self.assertEqual(svc.cleanup_errors.maxlen,64)
                self.assertFalse(svc.cleanup_errors)
                stats=kv.profile_stats()
                for name in ("active_requests","kv_pool_allocated_pages","total_pin_count",
                             "pending_append_fences","pending_attention_fences"):
                    self.assertEqual(stats[name],0,name)

    def _one_work_item(self, kv, executor, request_ids, tokens):
        state = executor.kv_cache.states[0]
        n = len(tokens[0])
        key = torch.ones((n, 1, 4), dtype=torch.bfloat16)
        kv.append((state,), 0, key, key, (n,))
        return {request_ids[0]: (torch.tensor([2.0, 1.0]), torch.tensor([5, 2]))}

    def _eventually(self, callback, *, timeout=3.0):
        deadline = monotonic() + timeout
        while not callback():
            if monotonic() > deadline:
                self.fail("timed out waiting for a service transition")
            sleep(0.01)

    def test_long_pull_pauses_after_token_and_keeps_queue_isolated(self):
        with self.running(pull=True, capacity=2051) as (svc, kv, port):
            work_log = []

            def work(executor, runtime, request_ids, tokens, positions):
                work_log.append((request_ids[0], len(tokens[0]), positions[0][-1]))
                return self._one_work_item(kv, executor, request_ids, tokens)

            with mock.patch.object(batch_scheduler, "run_batch_work_item", side_effect=work):
                svc.submit(11, [2] * 2048, sampling=SamplingConfig(top_k=1,max_new_tokens=3))
                first = svc.events(11)
                self.assertEqual(next(first)[0], "token")
                self.assertEqual(work_log, [(11, 2048, 2047)])
                svc.submit(12, [3], sampling=SamplingConfig(top_k=1,max_new_tokens=2))
                result = []
                waiter = Thread(target=lambda: result.append(svc.collect(12)), daemon=True)
                waiter.start()
                try:
                    self._eventually(lambda: 12 in svc._consumer_demand)
                    self.assertEqual(work_log, [(11, 2048, 2047)])
                    self.assertIsNone(svc.scheduler.requests[12].state)
                    code, kind, _ = self.request(port, "POST", "/v1/generate", {
                        "request_id": 13, "prompt_tokens": [2],
                        "sampling": {"top_k": 1, "max_new_tokens": 1},
                    })
                    self.assertEqual((code, kind), (429, "application/json"))
                    self.assertEqual(work_log, [(11, 2048, 2047)])
                    first.close()
                    self.assertIn((11, "cancelled"), svc.scheduler.recent)
                    waiter.join(timeout=2)
                    self.assertFalse(waiter.is_alive())
                finally:
                    first.close()
                self.assertEqual(result[0]["token_ids"], [5, 5])
                self.assertEqual(work_log, [(11, 2048, 2047), (12, 1, 0), (12, 1, 1)])
                self.assertEqual(kv.profile_stats()["active_requests"], 0)
                self.assertEqual(kv.profile_stats()["kv_pool_allocated_pages"], 0)

    def _wire_request(self, request_id):
        body = json.dumps({"request_id": request_id, "prompt_tokens": [2, 3],
                           "sampling": {"top_k": 1, "max_new_tokens": 12}}).encode()
        return (b"POST /v1/generate HTTP/1.1\r\nHost: localhost\r\n"
                b"Content-Type: application/json\r\nContent-Length: "
                + str(len(body)).encode() + b"\r\n\r\n" + body)

    @unittest.skipUnless(hasattr(socket, "SO_LINGER"), "requires TCP linger")
    def test_local_rst_cancels_demand_before_and_after_first_token(self):
        for observed in (0, 1):
            with self.subTest(observed=observed), self.running(pull=True) as (svc, kv, port):
                entered, finish = Event(), Event()
                seen = []

                def work(impl, runtime, request_ids, tokens, positions):
                    seen.append(request_ids[0])
                    if len(seen) == observed + 1:
                        entered.set()
                        if not finish.wait(3):
                            raise RuntimeError("CPU test barrier timed out")
                    return self._one_work_item(kv, impl, request_ids, tokens)

                with mock.patch.object(batch_scheduler, "run_batch_work_item", side_effect=work):
                    with socket.create_connection(("127.0.0.1", port), timeout=3) as sock:
                        sock.sendall(self._wire_request(20))
                        if observed:
                            with sock.makefile("rb") as reply:
                                self.assertTrue(reply.readline().startswith(b"HTTP/1.1 200"))
                                line = reply.readline()
                                while line not in (b"", b"\r\n"):
                                    line = reply.readline()
                                self.assertEqual(line, b"\r\n")
                                self.assertEqual(reply.readline(), b"event: token\n")
                                self.assertIn(b'"request_id":20', reply.readline())
                        self.assertTrue(entered.wait(2))
                        sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
                    finish.set()
                    self._eventually(lambda: (20, "cancelled") in svc.scheduler.recent)
                self.assertEqual(seen, [20] * (observed + 1))
                stats = kv.profile_stats()
                for name in ("active_requests","kv_pool_allocated_pages","total_pin_count",
                             "pending_append_fences","pending_attention_fences"):
                    self.assertEqual(stats[name], 0, name)

    def test_long_sse_scores_all_three_visible_positions_and_rejects_2052(self):
        with self.running(pull=True, capacity=2051) as (svc, kv, port):
            observed = []

            def work(impl, runtime, request_ids, tokens, positions):
                observed.append(positions[0][-1])
                return self._one_work_item(kv, impl, request_ids, tokens)

            with mock.patch.object(batch_scheduler, "run_batch_work_item", side_effect=work):
                bad = {"prompt_tokens": [2] * 2048, "sampling": {"top_k": 1, "max_new_tokens": 4}}
                self.assertEqual(self.request(port, "POST", "/v1/generate", bad)[:2],
                                 (400, "application/json"))
                self.assertFalse(observed)
                good = {**bad, "sampling": {"top_k": 1, "max_new_tokens": 3}}
                status, ct, body = self.request(port, "POST", "/v1/generate", good)
                self.assertEqual(status, 200)
                self.assertTrue(ct.startswith("text/event-stream"))
                self.assertEqual(body.count(b"event: token"), 3)
                self.assertEqual(observed, [2047, 2048, 2049])
                self.assertIn(b'"finish_reason":"length"', body)
                self.assertEqual(kv.profile_stats()["active_requests"], 0)

    def test_queued_socket_reset_allocates_no_kv_and_does_not_cancel_active(self):
        with self.running(pull=True) as (svc, kv, port):
            work_log = []

            def work(impl, runtime, request_ids, tokens, positions):
                work_log.append(request_ids[0])
                return self._one_work_item(kv, impl, request_ids, tokens)

            with mock.patch.object(batch_scheduler, "run_batch_work_item", side_effect=work):
                svc.submit(30, [2], sampling=SamplingConfig(top_k=1,max_new_tokens=2))
                active = svc.events(30)
                try:
                    self.assertEqual(next(active)[0], "token")
                    with socket.create_connection(("127.0.0.1", port), timeout=3) as sock:
                        sock.sendall(self._wire_request(31))
                        self._eventually(lambda: 31 in svc._consumer_demand)
                        self.assertIsNone(svc.scheduler.requests[31].state)
                        sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
                    self._eventually(lambda: (31, "cancelled") in svc.scheduler.recent)
                    self.assertEqual(work_log, [30])
                    self.assertEqual(next(active)[0], "token")
                    self.assertEqual(next(active)[0], "done")
                finally:
                    active.close()
                self.assertEqual(work_log, [30, 30])
                self.assertIn((30, "finished"), svc.scheduler.recent)
                self.assertEqual(kv.profile_stats()["active_requests"], 0)
