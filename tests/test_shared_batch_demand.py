"""Model-neutral consumer policy with autonomous localhost, actual CPU KV, and mocked GPU ops."""
from contextlib import ExitStack, closing, contextmanager
from dataclasses import FrozenInstanceError
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler
import json
import socket
import socketserver
import struct
from threading import Event, Thread
from time import monotonic, sleep
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from layer_streaming.attention.paged.dispatcher import default_paged_registry
from layer_streaming.attention.paged.native_flash_sdpa_b2_2k_serial import NAME, PAIR_TICK
from layer_streaming.batch_scheduler import ContinuousBatchScheduler
from layer_streaming.chat import SamplingConfig
from layer_streaming.kv import PagedKVRuntime
from layer_streaming.kv.kernel_backend import TorchPagedKVKernelBackend
from layer_streaming.kv_policy import KVPolicy
from layer_streaming.llama31 import Llama31DecodeExecutor
from layer_streaming.providers.base import PagedProviderBundle
from layer_streaming.service import BatchDemandPolicy, StreamingBatchService, make_http_server

GATHER="gather_sdpa_prefill"
B1="native_flash_sdpa_decode_2k"


def bf(n,heads):
    return torch.zeros(n,heads,128,dtype=torch.bfloat16,device="cpu")


def wait_for(fn, name,timeout=5):
    end=monotonic()+timeout
    while not fn():
        if monotonic()>=end:
            raise AssertionError("timeout waiting for "+name)
        sleep(.005)


@contextmanager
def actual_cpu():
    with ExitStack() as stack:
        reg=default_paged_registry(load_cuda=False)
        backend=default_paged_registry().get(NAME).attention_backend
        reg.register(PagedProviderBundle(NAME,backend,TorchPagedKVKernelBackend()))
        with patch("layer_streaming.kv.runtime.validate_runtime_provider",return_value=backend):
            kv=stack.enter_context(PagedKVRuntime(
                1,32,8,128,258,device="cpu",dtype=torch.bfloat16,
                policy=KVPolicy(attention_backend=NAME),provider_registry=reg,prefill_backend=GATHER))
        ex=object.__new__(Llama31DecodeExecutor)
        ex.config=SimpleNamespace(max_position_embeddings=131072,vocab_size=128256)
        ex.kv_cache=object()
        ex.top_k=10
        ex.requestwise_linear=True
        runtime=SimpleNamespace(device=kv.device,max_work_item_tokens=2048,max_work_item_requests=2)
        sched=ContinuousBatchScheduler(kv,ex,runtime,max_active=2,max_batch_size=2,
                                       prefill_chunk_tokens=2048,max_queued=2)
        stack.callback(sched.close)
        recorded=SimpleNamespace(work=[],attention=[],released=[],dense=[],dense_pause=None)
        def work(executor,model_runtime,ids,tokens,positions):
            states=executor.kv_cache.states
            sizes=tuple(map(len,tokens))
            phase="prefill" if all(x.sequence_length==0 for x in states) else "decode"
            recorded.work.append((tuple(ids),sizes))
            kv.append(states,0,bf(sum(sizes),8),bf(sum(sizes),8),sizes)
            out=kv.attend(states,0,bf(sum(sizes),32),sizes,query_positions=positions,phase=phase)
            recorded.attention.append((tuple(ids),out.provider_metrics))
            return {i:(torch.tensor([3.,2.,1.]),torch.tensor([i+10,i+20,i+30])) for i in ids}
        def dense(q,k,v,**options):
            recorded.dense.append(k.shape[-2])
            if recorded.dense_pause is not None:
                recorded.dense_pause()
            return (q.clone(),)
        manager_release=kv.release
        def release(r):
            recorded.released.append(r.request_id)
            return manager_release(r)
        for target,value in {
            "layer_streaming.attention.paged.dispatcher.detected_architecture":"sm86",
            "layer_streaming.attention.paged.native_flash_sdpa.NativeFlashSDPADecodeBackend.admit_stream":None,
            "layer_streaming.attention.paged.native_flash_sdpa.native_flash_op":dense,
            "torch.cuda.get_device_capability":(8,6),
        }.items():
            stack.enter_context(patch(target,return_value=value))
        stack.enter_context(patch.object(kv,"release",side_effect=release))
        stack.enter_context(patch("layer_streaming.batch_scheduler.run_batch_work_item",side_effect=work))
        stack.enter_context(patch("layer_streaming.attention.paged.reference.F.scaled_dot_product_attention",
                                  side_effect=lambda q,*a,**k:torch.zeros_like(q)))
        stack.enter_context(patch("layer_streaming.attention.paged.native_flash_sdpa_b2.native_varlen_flash_op",
                                  side_effect=AssertionError("unexpected fallback or varlen")))
        yield sched,kv,recorded


def submit(service,rid,n,points):
    return service.submit(rid,(rid,)*n,sampling=SamplingConfig(top_k=1,max_new_tokens=points))


def payload(rid,n,points):
    return json.dumps({"request_id":rid,"prompt_tokens":[rid]*n,
                       "sampling":{"top_k":1,"temperature":0,"max_new_tokens":points}})


def zero(kv):
    stat=kv.profile_stats()
    return tuple(stat[name] for name in ("kv_pool_allocated_pages","active_requests","total_pin_count",
                                         "pending_append_fences","pending_attention_fences"))==(0,0,0,0,0)


@contextmanager
def server_for(service, *, bounded_send_buffer=None):
    server=make_http_server(service,host="127.0.0.1")
    if bounded_send_buffer is not None:
        original=server.get_request
        def accept():
            conn,peer=original()
            conn.setsockopt(socket.SOL_SOCKET,socket.SO_SNDBUF,bounded_send_buffer)
            return conn,peer
        server.get_request=accept
    worker=Thread(target=server.serve_forever,kwargs={"poll_interval":.01},daemon=True)
    worker.start()
    try:
        yield server.server_port
    finally:
        server.shutdown()
        server.server_close()
        worker.join(timeout=2)
        service.close()


class BatchDemandCPU(unittest.TestCase):
    def test_only_validated_schedules_admit_opt_in_no_default_timer(self):
        for val in (0,121,True,2.5):
            with self.assertRaisesRegex(ValueError,"1..120"):
                BatchDemandPolicy(val)
        cfg=BatchDemandPolicy(30)
        self.assertEqual(cfg.write_timeout_seconds,5)
        with self.assertRaises(FrozenInstanceError):
            cfg.idle_lease_seconds=11
        with actual_cpu() as (sched,kv,tape):
            with self.assertRaisesRegex(ValueError,"explicit pull"):
                StreamingBatchService(sched,batch_demand_policy=cfg)
            with self.assertRaisesRegex(ValueError,"queue bound"):
                StreamingBatchService(sched,pull_delivery=True,batch_demand_policy=cfg,max_pending_events=3)
            with self.assertRaisesRegex(RuntimeError,"single-request scheduler"):
                StreamingBatchService(sched,pull_delivery=True)
            legacy=StreamingBatchService(sched)
            submit(legacy,1,15,3)
            self.assertIsNone(legacy._pump_thread)
            self.assertFalse(hasattr(legacy,"_consumer_idle_since"))
            self.assertEqual(legacy.max_pending_events,256)
            legacy.close()
            self.assertFalse(tape.work)
        class Legacy:
            def has_consumer_work(self, ids):
                raise ValueError("needs validated phase-separated schedule")
        with self.assertRaisesRegex(ValueError,"validated phase-separated"):
            StreamingBatchService(Legacy(),pull_delivery=True,batch_demand_policy=cfg)

    def test_no_credit_queued_submit_is_autonomously_reaped_and_late_progresses(self):
        with actual_cpu() as (sched,kv,tape):
            service=StreamingBatchService(sched,pull_delivery=True,batch_demand_policy=BatchDemandPolicy(2))
            self.addCleanup(service.close)
            clock=[100.]
            service._consumer_clock=lambda:clock[0]
            r=submit(service,1,15,3)
            self.assertTrue(service._pump_thread.is_alive())
            self.assertEqual(r.status,"queued")
            self.assertEqual(kv.page_pool.allocated_pages,0)
            clock[0]+=2.1
            wait_for(lambda:1 not in service.streams,"unattached lease reap")
            self.assertNotIn(1,sched.requests)
            self.assertEqual(r.status,"cancelled")
            self.assertEqual(list(service.events(1)),[])
            submit(service,2,16,2)
            rows=list(service.events(2))
            self.assertEqual([x[0] for x in rows],["token","token","done"])
            self.assertEqual(tape.work,[((2,),(16,)),((2,),(1,))])
            self.assertTrue(zero(kv))
            self.assertFalse(service.cleanup_errors)
            service.close()

    def test_queued_consumer_credit_survives_older_uncredited_active_leases(self):
        with actual_cpu() as (sched,kv,tape):
            service=StreamingBatchService(sched,pull_delivery=True,batch_demand_policy=BatchDemandPolicy(2))
            self.addCleanup(service.close)
            clock=[100.]
            service._consumer_clock=lambda:clock[0]
            for rid in (1,2):
                submit(service,rid,15+rid,6)
            a,b=service.events(1),service.events(2)
            self.assertEqual(next(a)[0],"token")
            self.assertEqual(next(b)[0],"token")
            self.assertEqual(kv.page_pool.allocated_pages,3)
            charged=submit(service,3,18,1)
            out=[]
            worker=Thread(target=lambda:out.extend(service.events(3)),daemon=True)
            worker.start()
            try:
                wait_for(lambda:3 in service._consumer_demand,"later queued credit")
                self.assertEqual(charged.status,"queued")
                clock[0]+=3.0
                worker.join(timeout=4)
                self.assertFalse(worker.is_alive())
                self.assertEqual([event for event,_ in out],["token","done"])
                self.assertEqual(charged.status,"finished")
                self.assertEqual(next(a),("done",{"status":"cancelled"}))
                self.assertEqual(next(b),("done",{"status":"cancelled"}))
                self.assertEqual(tape.work,[((1,),(16,)),((2,),(17,)),((3,),(18,))])
                self.assertTrue(zero(kv))
                self.assertFalse(service.cleanup_errors)
            finally:
                a.close();b.close()
                service.close()

    def test_all_terminal_owners_retire_even_if_attached_generator_is_paused(self):
        with actual_cpu() as (sched,kv,tape):
            s=StreamingBatchService(sched,pull_delivery=True,batch_demand_policy=BatchDemandPolicy(2))
            self.addCleanup(s.close)
            clock=[100.]
            s._consumer_clock=lambda:clock[0]
            terminal=[]
            for rid in range(1,5):
                submit(s,rid,15,1)
                events=s.events(rid)
                self.addCleanup(events.close)
                terminal.append(events)
                self.assertEqual(next(events)[0],"token")
                wait_for(lambda:rid not in s.streams and rid not in sched.requests,"terminal owner retire")
                self.assertFalse(s._consumer_attached)
                self.assertTrue(zero(kv))
            # Borrowed buffers still deliver their ordinary done event after ownership ends.
            self.assertEqual([next(item)[1]["status"] for item in terminal],["finished"]*4)
            submit(s,5,16,4)
            stalled=s.events(5)
            self.addCleanup(stalled.close)
            self.assertEqual(next(stalled)[0],"token")
            self.assertIn(5,s._consumer_attached)
            clock[0]+=2.1
            wait_for(lambda:5 not in s.streams and 5 not in sched.requests,"abandoned attached idle retire")
            self.assertFalse(s._consumer_attached)
            self.assertEqual(next(stalled),("done",{"status":"cancelled"}))
            submit(s,6,16,4)
            on_close=s.events(6)
            self.addCleanup(on_close.close)
            self.assertEqual(next(on_close)[0],"token")
            submit(s,7,16,4)   # no consumer ever attaches
            s.close()
            self.assertFalse(s.streams)
            self.assertFalse(s._consumer_idle_since)
            self.assertFalse(s._consumer_attached)
            self.assertFalse(sched.requests)
            self.assertEqual(next(on_close),("done",{"status":"cancelled"}))
            self.assertTrue(zero(kv))
            self.assertFalse(s.cleanup_errors)

    def test_readiness_failure_notifies_attached_consumer_and_never_retries(self):
        with actual_cpu() as (sched,kv,tape):
            s=StreamingBatchService(sched,pull_delivery=True,batch_demand_policy=BatchDemandPolicy(2))
            self.addCleanup(s.close)
            has=sched.has_consumer_work
            calls=[]
            def fails_if_credited(demand):
                if demand:
                    calls.append(demand)
                    raise ValueError("injected schedule readiness rejection")
                return has(demand)
            with patch.object(sched,"has_consumer_work",side_effect=fails_if_credited):
                submit(s,1,15,2)
                self.assertEqual(list(s.events(1)),[("error",{"error":"injected schedule readiness rejection"})])
            self.assertEqual(calls,[frozenset({1})])
            self.assertFalse(s.streams)
            self.assertFalse(sched.requests)
            self.assertFalse(tape.work)
            self.assertTrue(zero(kv))
            s.close()

    def test_real_strict_readiness_drift_after_first_tick_retires_terminal(self):
        with actual_cpu() as (sched,kv,tape):
            s=StreamingBatchService(sched,pull_delivery=True,batch_demand_policy=BatchDemandPolicy(2))
            self.addCleanup(s.close)
            submit(s,1,16,4)
            events=s.events(1)
            self.addCleanup(events.close)
            self.assertEqual(next(events)[0],"token")
            self.assertEqual(kv.page_pool.allocated_pages,1)
            with s.lock:
                sched.max_batch_size=3
                s._wake.set()
            self.assertEqual(next(events),("error",{"error":"strict batch scheduling limits changed after validation"}))
            self.assertEqual(list(events),[])
            wait_for(lambda:s._pump_thread is None,"broken-readiness worker exits")
            self.assertEqual(tape.work,[((1,),(16,))])
            self.assertEqual(tape.released,[1])
            self.assertFalse(s.streams)
            self.assertFalse(s._consumer_demand)
            self.assertFalse(s._consumer_attached)
            self.assertFalse(sched.requests)
            self.assertTrue(zero(kv))
            self.assertFalse(s.cleanup_errors)

    def test_opt_in_worker_start_failure_rolls_back_just_the_submit(self):
        with actual_cpu() as (sched,kv,tape):
            s=StreamingBatchService(sched,pull_delivery=True,batch_demand_policy=BatchDemandPolicy(2))
            self.addCleanup(s.close)
            broken=SimpleNamespace(start=lambda:(_ for _ in ()).throw(RuntimeError("thread start refused")))
            with patch("layer_streaming.service.Thread",return_value=broken):
                with self.assertRaisesRegex(RuntimeError,"thread start refused"):
                    submit(s,1,16,3)
            self.assertIsNone(s._pump_thread)
            self.assertFalse(s.streams)
            self.assertFalse(sched.requests)
            self.assertFalse(tape.work)
            self.assertTrue(zero(kv))
            submit(s,2,16,1)
            self.assertEqual([event for event,_ in s.events(2)],["token","done"])
            self.assertEqual(tape.work,[((2,),(16,))])
            self.assertEqual(list(sched.recent),[(1,"cancelled"),(2,"finished")])
            self.assertFalse(s.cleanup_errors)

    def test_credit_wait_and_actual_attention_pin_outlive_lease_and_cancel(self):
        entered=Event()
        exit_dense=Event()
        cancelled=Event()
        with actual_cpu() as (sched,kv,tape):
            service=StreamingBatchService(sched,pull_delivery=True,batch_demand_policy=BatchDemandPolicy(2))
            clock=[100.]
            service._consumer_clock=lambda:clock[0]
            self.addCleanup(service.close)
            rid=submit(service,1,16,4)
            gen=service.events(1)
            self.assertEqual(next(gen)[0],"token")
            def pause():
                entered.set()
                if not exit_dense.wait(4):
                    raise AssertionError("test did not release admitted attention")
            tape.dense_pause=pause
            delivered=[]
            step_thread=Thread(target=lambda:delivered.append(next(gen, None)),daemon=True)
            step_thread.start()
            try:
                self.assertTrue(entered.wait(3))
                clock[0]+=10
                def end_stream():
                    service.release_stream(1)
                    cancelled.set()
                cancel_thread=Thread(target=end_stream,daemon=True)
                cancel_thread.start()
                self.assertFalse(cancelled.wait(.07))
                self.assertEqual(tape.released,[])  # original work/fence owns state
                self.assertEqual(rid.status,"active")
            finally:
                exit_dense.set()
            step_thread.join(3)
            cancel_thread.join(3)
            self.assertTrue(cancelled.is_set())
            self.assertEqual(tape.released,[1])
            self.assertEqual(tape.attention[-1][1]["actual_attention_provider"],B1)
            self.assertTrue(zero(kv))
            gen.close()
            self.assertFalse(service.cleanup_errors)
            service.close()


class BatchDemandWireCPU(unittest.TestCase):
    def test_two_actual_local_streams_pair_autonomously_and_stalled_peer_expires(self):
        with actual_cpu() as (sched,kv,tape):
            s=StreamingBatchService(sched,pull_delivery=True,batch_demand_policy=BatchDemandPolicy(2))
            clock=[100.]
            s._consumer_clock=lambda:clock[0]
            release_first_ticks=Event()
            b_writing=Event()
            release_b_write=Event()
            first_credit_counts=[]
            actual_pump=s.pump
            actual_write=socketserver._SocketWriter.write
            b_writes=[0]
            def scheduled_pump():
                # Only hold dispatch outside both locks until the actual HTTP
                # handlers have granted their credits. The real autonomous
                # worker chooses, consumes and alternates all work thereafter.
                if len(tape.work)<3:
                    if not release_first_ticks.wait(4):
                        raise AssertionError("clients did not release startup gate")
                    wait_for(lambda: len(s._consumer_demand)==2,"actual two handler credits")
                    first_credit_counts.append(len(s._consumer_demand))
                return actual_pump()
            def observe_closed_writer(out,data):
                if bytes(data).startswith(b"event: token") and b'"request_id":2' in data:
                    b_writes[0]+=1
                    if b_writes[0]==2:
                        self.assertEqual(out._sock.gettimeout(),2)
                        b_writing.set()
                        if not release_b_write.wait(4):
                            raise TimeoutError("fixture writer never released")
                return actual_write(out,data)
            with patch.object(s,"pump",side_effect=scheduled_pump), \
                 patch.object(socketserver._SocketWriter,"write",new=observe_closed_writer), server_for(s) as port:
                with closing(HTTPConnection("127.0.0.1",port,timeout=5)) as a, \
                     closing(HTTPConnection("127.0.0.1",port,timeout=5)) as b:
                    try:
                        a.request("POST","/v1/generate",payload(1,15,5))
                        ra=a.getresponse()
                        b.request("POST","/v1/generate",payload(2,16,6))
                        rb=b.getresponse()
                        self.assertEqual((ra.status,rb.status),(200,200))
                        release_first_ticks.set()
                        self.assertTrue(b_writing.wait(4))
                        left=ra.read()
                        self.assertEqual(left.count(b"event: token"),5)
                        self.assertIn(b'"finish_reason":"length"',left)
                        with s.lock:
                            self.assertEqual(s.token_counts[2],2)
                            self.assertFalse(2 in s._consumer_demand)
                            saved=s.scheduler.requests[2]
                            self.assertEqual(saved.status,"active")
                            self.assertLessEqual(s.streams[2].qsize(),2)
                        self.assertEqual(first_credit_counts,[2,2,2])
                        self.assertEqual(tape.work[:3],[((1,),(15,)),((2,),(16,)),((1,2),(1,1))])
                        self.assertEqual(tape.attention[2][1]["native_tick"],PAIR_TICK)
                        self.assertEqual(tape.attention[2][1]["attention_operator_calls"],2)
                        self.assertEqual(tape.attention[3][1]["native_tick"],"planned_native_singleton")
                        clock[0]+=2.1
                        wait_for(lambda: saved.status=="cancelled","autonomous slow active lease")
                        self.assertNotIn(2,s.streams)
                        self.assertNotIn(2,sched.requests)
                        self.assertIsNone(saved.state)
                        self.assertTrue(zero(kv))
                        with closing(HTTPConnection("127.0.0.1",port,timeout=5)) as late:
                            late.request("POST","/v1/generate",payload(3,17,2))
                            r=late.getresponse()
                            self.assertEqual(r.status,200)
                            self.assertEqual(r.read().count(b"event: token"),2)
                        release_b_write.set()
                        right=rb.read()
                        self.assertEqual(right.count(b"event: token"),2)
                        self.assertIn(b'"status":"cancelled"',right)
                        self.assertNotIn(b"consumer_idle_timeout",right)
                        wait_for(lambda:not s.streams,"terminal retire")
                        self.assertTrue(zero(kv))
                        self.assertFalse(s.cleanup_errors)
                    finally:
                        release_first_ticks.set()
                        release_b_write.set()

    def test_configured_real_socket_write_timeout_handler_and_exact_release(self):
        with actual_cpu() as (sched,kv,tape):
            s=StreamingBatchService(sched,pull_delivery=True,batch_demand_policy=BatchDemandPolicy(1))
            actual_write=socketserver._SocketWriter.write
            injected=[]
            def blocked_write(out,data):
                if bytes(data).startswith(b"event: token") and b'"request_id":1' in data:
                    injected.append(out._sock.gettimeout())
                    raise TimeoutError("fixture socket send timed out")
                return actual_write(out,data)
            with patch.object(socketserver._SocketWriter,"write",new=blocked_write),server_for(s) as port:
                with closing(HTTPConnection("127.0.0.1",port,timeout=4)) as one:
                    one.request("POST","/v1/generate",payload(1,15,6))
                    r=one.getresponse()
                    self.assertEqual(r.status,200)
                    self.assertEqual(r.read(),b"")
                wait_for(lambda:1 not in s.streams,"specific timed-out stream release")
                self.assertEqual(injected,[1.])
                self.assertEqual(tape.work,[((1,),(15,))])
                self.assertEqual(tape.released,[1])
                self.assertTrue(zero(kv))
                with closing(HTTPConnection("127.0.0.1",port,timeout=4)) as fresh:
                    fresh.request("POST","/v1/generate",payload(2,16,2))
                    r=fresh.getresponse()
                    self.assertEqual(r.status,200)
                    self.assertEqual(r.read().count(b"event: token"),2)
                self.assertFalse(s.cleanup_errors)
                self.assertTrue(zero(kv))

    def test_opt_in_queue_is_borrowed_before_headers_even_if_lease_expires(self):
        with actual_cpu() as (sched,kv,tape):
            s=StreamingBatchService(sched,pull_delivery=True,batch_demand_policy=BatchDemandPolicy(2))
            clock=[100.]
            s._consumer_clock=lambda:clock[0]
            waiting, allow_headers=Event(),Event()
            logs=[]
            real_headers=BaseHTTPRequestHandler.end_headers
            def blocked_headers(handler):
                waiting.set()
                if not allow_headers.wait(3):
                    raise TimeoutError("header fixture did not release")
                return real_headers(handler)
            def peer(port):
                with closing(HTTPConnection("127.0.0.1",port,timeout=4)) as c:
                    c.request("POST","/v1/generate",payload(1,15,5))
                    result=c.getresponse()
                    logs.append((result.status,result.read()))
            with patch.object(BaseHTTPRequestHandler,"end_headers",new=blocked_headers),server_for(s) as port:
                worker=Thread(target=peer,args=(port,),daemon=True)
                worker.start()
                try:
                    self.assertTrue(waiting.wait(3))
                    with s.lock:
                        self.assertIn(1,s._consumer_attached)
                        self.assertNotIn(1,s._consumer_demand)
                    clock[0]+=2.1
                    wait_for(lambda:1 not in sched.requests,"no-credit header lease retire")
                    self.assertFalse(tape.work)
                    self.assertTrue(zero(kv))
                finally:
                    allow_headers.set()
                worker.join(3)
                self.assertFalse(worker.is_alive())
                self.assertEqual(logs,[(200,b'event: done\ndata: {"status":"cancelled"}\n\n')])
                self.assertFalse(s.streams)
                self.assertFalse(s.cleanup_errors)

    def test_real_nonreader_os_send_times_out_and_late_client_runs(self):
        with actual_cpu() as (sched,kv,tape):
            # Enlarge only this synthetic token's SSE output, and shrink real
            # TCP buffers so the peer genuinely stops the OS send operation.
            tokenizer=SimpleNamespace(decode=lambda ids,**kw:"x"*(2**21) if ids[0]==11 else "ok")
            s=StreamingBatchService(sched,tokenizer,pull_delivery=True,batch_demand_policy=BatchDemandPolicy(1))
            s._consumer_clock=lambda:100.  # exclude idle expiry as the cause
            write=socketserver._SocketWriter.write
            observed=[]
            def real_write(out,data):
                try:
                    return write(out,data)
                except TimeoutError:
                    observed.append((out._sock.gettimeout(),len(data)))
                    raise
            with patch.object(socketserver._SocketWriter,"write",new=real_write),                  server_for(s,bounded_send_buffer=4096) as port:
                with socket.socket() as nonreader:
                    nonreader.setsockopt(socket.SOL_SOCKET,socket.SO_RCVBUF,4096)
                    nonreader.connect(("127.0.0.1",port))
                    body=payload(1,15,8).encode()
                    nonreader.sendall((f"POST /v1/generate HTTP/1.1\r\nHost: localhost\r\n"
                                       f"Content-Length: {len(body)}\r\n\r\n").encode()+body)
                    # Do not read headers or body. A genuine timed-out send,
                    # not an injected exception, must drive cleanup.
                    wait_for(lambda:bool(observed),"OS nonreader socket timeout")
                    wait_for(lambda:1 not in s.streams,"OS send-timeout retire")
                    self.assertEqual(observed[0][0],1.)
                    self.assertGreater(observed[0][1],2**21)
                    self.assertEqual(tape.work,[((1,),(15,))])
                    self.assertEqual(tape.released,[1])
                    self.assertTrue(zero(kv))
                    with closing(HTTPConnection("127.0.0.1",port,timeout=4)) as late:
                        late.request("POST","/v1/generate",payload(2,16,2))
                        r=late.getresponse()
                        self.assertEqual(r.status,200)
                        self.assertEqual(r.read().count(b"event: token"),2)
                    self.assertTrue(zero(kv))
                    self.assertFalse(s.cleanup_errors)

    def test_rst_only_releases_its_stream(self):
        with actual_cpu() as (sched,kv,tape):
            s=StreamingBatchService(sched,pull_delivery=True,batch_demand_policy=BatchDemandPolicy(2))
            first_writing=Event()
            allow_write=Event()
            write=socketserver._SocketWriter.write
            def paused(out,data):
                if bytes(data).startswith(b"event: token") and b'"request_id":1' in data:
                    first_writing.set()
                    if not allow_write.wait(4):
                        raise TimeoutError("RST fixture gate not released")
                return write(out,data)
            with patch.object(socketserver._SocketWriter,"write",new=paused),server_for(s) as port:
                with closing(HTTPConnection("127.0.0.1",port,timeout=4)) as peer:
                    peer.request("POST","/v1/generate",payload(1,16,5))
                    r=peer.getresponse()
                    self.assertEqual(r.status,200)
                    try:
                        self.assertTrue(first_writing.wait(3))
                        sock=r.fp.raw._sock
                        sock.setsockopt(socket.SOL_SOCKET,socket.SO_LINGER,struct.pack("ii",1,0))
                        r.close()
                        peer.close()
                    finally:
                        allow_write.set()
                wait_for(lambda:1 not in s.streams,"RST release")
                self.assertEqual(tape.released,[1])
                self.assertEqual(tape.work,[((1,),(16,))])
                with closing(HTTPConnection("127.0.0.1",port,timeout=4)) as two:
                    two.request("POST","/v1/generate",payload(2,17,2))
                    r=two.getresponse()
                    self.assertEqual(r.read().count(b"event: token"),2)
                self.assertTrue(zero(kv))
                self.assertFalse(s.cleanup_errors)


if __name__=="__main__":
    unittest.main()
