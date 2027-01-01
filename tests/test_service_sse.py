import unittest
import json
from http.client import HTTPConnection
from threading import Event, Thread, current_thread
from types import SimpleNamespace
from unittest.mock import patch

import torch

from layer_streaming import ContinuousBatchScheduler, SamplingConfig
from layer_streaming import batch_scheduler
from layer_streaming.service import StreamingBatchService, make_http_server
from tests.test_batch_scheduler import FakeKVRuntime


class SSEServiceTest(unittest.TestCase):
    def service(self):
        kv = FakeKVRuntime(pages=64)
        scheduler = ContinuousBatchScheduler(
            kv, SimpleNamespace(top_k=2, kv_cache=None),
            SimpleNamespace(device=torch.device("cpu")),
        )
        return StreamingBatchService(scheduler), kv

    def test_token_stream_and_disconnect_cancel(self):
        service, kv = self.service()
        self.addCleanup(service.close)
        self._stream_and_disconnect(service, kv)

    def test_fast_second_submit_cancels_and_joins_first_worker(self):
        # Let the original background pump do its next step before submit
        # returns. Wait outside the service lock, including on failure.
        for iteration in range(2):
            with self.subTest(iteration=iteration):
                service, kv = self.service()
                pump, submit = service.pump, service.submit
                ready, served, detached = Event(), Event(), Event()
                steps = []
                timeouts = []

                def gated_pump():
                    steps.append(current_thread())
                    result = pump()
                    if len(steps) == 2 and not ready.wait(5):
                        timeouts.append("handover")
                    if len(steps) == 3:
                        served.set()
                        if not detached.wait(5):
                            timeouts.append("disconnect")
                    return result

                def immediate_submit(request_id, *args, **kwargs):
                    result = submit(request_id, *args, **kwargs)
                    if request_id == 2:
                        ready.set()
                        self.assertTrue(served.wait(5), "worker missed second submit")
                    return result

                try:
                    with patch.object(service, "pump", gated_pump), patch.object(service, "submit", immediate_submit):
                        self._stream_and_disconnect(service, kv)
                finally:
                    ready.set()
                    detached.set()
                    service.close()
                self.assertEqual(timeouts, [])
                self.assertEqual(len(steps), 3)
                self.assertEqual(len(set(steps)), 1)
                self.assertFalse(steps[0].is_alive())
                self.assertIn((2, "cancelled"), service.scheduler.recent)
                self.assertFalse(service.cleanup_errors)

    def _stream_and_disconnect(self, service, kv):
        service.submit(1, [1], sampling=SamplingConfig(top_k=1, max_new_tokens=2))

        def work(executor, runtime, request_ids, tokens, positions):
            for state, submitted in zip(executor.kv_cache.states, tokens):
                state.sequence_length += len(submitted)
            return {request_id: (torch.tensor([2.0, 1.0]), torch.tensor([5, 2]))
                    for request_id in request_ids}

        with patch.object(batch_scheduler, "run_batch_work_item", side_effect=work):
            events = list(service.stream(1))
        self.assertEqual(len(events), 3)
        self.assertTrue(events[0].startswith(b"event: token\ndata: "))
        self.assertIn(b'"token_id":5', events[0])
        self.assertIn(b'"status":"finished"', events[-1])
        self.assertEqual(kv.released, [1])
        self.assertEqual(service.streams, {})

        with patch.object(batch_scheduler, "run_batch_work_item", side_effect=work):
            # The first stream can leave a live pump waiting for this submission.
            service.submit(2, [2], sampling=SamplingConfig(top_k=1, max_new_tokens=20))
            stream = service.stream(2)
            self.assertIn(b"event: token", next(stream))
            stream.close()
        self.assertNotIn(2, service.scheduler.requests)
        self.assertIn(next(status for rid, status in service.scheduler.recent if rid == 2),
                      {"cancelled", "finished"})
        self.assertEqual(kv.released, [1, 2])
        self.assertEqual(service.streams, {})
        self.assertEqual(service.scheduler.requests, {})

    def test_terminal_chat_and_offline_batch_share_scheduler(self):
        class TinyTokenizer:
            def encode(self, prompt, add_special_tokens=True):
                return [1, 2] if prompt == "hello" and add_special_tokens else []

            def decode(self, tokens, skip_special_tokens=True):
                return "a" * len(tokens)

        service, kv = self.service()
        service.tokenizer = TinyTokenizer()
        service.submit(11, service.encode_prompt("hello"),
                       sampling=SamplingConfig(top_k=1, max_new_tokens=2))
        service.submit(12, [3, 4],
                       sampling=SamplingConfig(top_k=1, max_new_tokens=1))
        seen = []

        def work(executor, runtime, request_ids, tokens, positions):
            seen.append(tuple(request_ids))
            for state, submitted in zip(executor.kv_cache.states, tokens):
                state.sequence_length += len(submitted)
            return {request_id: (torch.tensor([2.0, 1.0]), torch.tensor([5, 2]))
                    for request_id in request_ids}

        with patch.object(batch_scheduler, "run_batch_work_item", side_effect=work):
            first = service.collect(11)
            second = service.collect(12)
        self.assertIn((11, 12), seen)
        self.assertEqual(first, {"request_id": 11, "token_ids": [5, 5],
                                 "text": "aa", "status": "finished"})
        self.assertEqual(second["token_ids"], [5])
        self.assertEqual(sorted(kv.released), [11, 12])
        self.assertEqual(service.streams, {})

    def test_model_error_emits_error_event_and_releases_request(self):
        service, kv = self.service()
        service.submit(3, [3], sampling=SamplingConfig(top_k=1, max_new_tokens=1))
        with patch.object(batch_scheduler, "run_batch_work_item",
                          side_effect=RuntimeError("model failed")):
            events = list(service.stream(3))
        self.assertEqual(len(events), 1)
        self.assertIn(b"event: error", events[0])
        self.assertIn(b"model failed", events[0])
        self.assertEqual(kv.released, [3])

    def test_collect_error_releases_request(self):
        service, kv = self.service()
        service.submit(4, [4], sampling=SamplingConfig(top_k=1, max_new_tokens=1))
        with patch.object(batch_scheduler, "run_batch_work_item",
                          side_effect=RuntimeError("model failed")):
            with self.assertRaisesRegex(RuntimeError, "model failed"):
                service.collect(4)
        self.assertEqual(kv.released, [4])
        self.assertEqual(service.streams, {})

    def test_terminal_retirement_bounds_history_across_many_requests(self):
        service, kv = self.service()
        config = SamplingConfig(top_k=1, max_new_tokens=1)

        def work(executor, runtime, request_ids, tokens, positions):
            for state, submitted in zip(executor.kv_cache.states, tokens):
                state.sequence_length += len(submitted)
            return {request_id: (torch.tensor([2.0, 1.0]), torch.tensor([5, 2]))
                    for request_id in request_ids}

        with patch.object(batch_scheduler, "run_batch_work_item", side_effect=work):
            for request_id in range(1, 1001):
                service.submit(request_id, [1], sampling=config)
                if request_id % 4 == 0:
                    service.cancel(request_id)
                events = list(service.events(request_id))
                self.assertEqual(events[-1][0], "done")
        self.assertEqual(service.scheduler.requests, {})
        self.assertEqual(service.streams, {})
        self.assertEqual(len(service.scheduler.recent), 64)
        self.assertGreaterEqual(len(kv.released), 750)
        self.assertLessEqual(len(kv.released), 1000)
        with self.assertRaisesRegex(ValueError, "must increase"):
            service.submit(1, [1], sampling=config)
        service.cancel(1)

    def test_cleanup_failure_keeps_terminal_error_for_every_stream(self):
        service, _ = self.service()
        config = SamplingConfig(top_k=1, max_new_tokens=1)
        service.submit(1, [1], sampling=config)
        service.submit(2, [2], sampling=config)
        with (patch.object(service.scheduler, "step", side_effect=RuntimeError("rank failed")),
              patch.object(service.scheduler, "cancel", side_effect=[
                  RuntimeError("remote cleanup failed"), None,
              ]) as cancel):
            service.pump()
        self.assertEqual(cancel.call_count, 2)
        self.assertIn(b"rank failed", b"".join(service.stream(1)))
        self.assertIn(b"rank failed", b"".join(service.stream(2)))
        self.assertEqual(service.streams, {})

    def test_local_http_sse_endpoint(self):
        service, kv = self.service()
        server = make_http_server(service)
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()

        def work(executor, runtime, request_ids, tokens, positions):
            for state, submitted in zip(executor.kv_cache.states, tokens):
                state.sequence_length += len(submitted)
            return {request_id: (torch.tensor([2.0, 1.0]), torch.tensor([5, 2]))
                    for request_id in request_ids}

        try:
            connection = HTTPConnection("127.0.0.1", server.server_port, timeout=2)
            with patch.object(batch_scheduler, "run_batch_work_item", side_effect=work):
                connection.request(
                    "POST", "/v1/generate",
                    body=json.dumps({
                        "request_id": 7, "prompt_tokens": [1, 2],
                        "sampling": {"top_k": 1, "max_new_tokens": 1},
                    }), headers={"Content-Type": "application/json"},
                )
                response = connection.getresponse()
                body = response.read()
            self.assertEqual(response.status, 200)
            self.assertIn("text/event-stream", response.getheader("Content-Type"))
            self.assertIn(b"event: token", body)
            self.assertIn(b"event: done", body)
            self.assertEqual(kv.released, [7])
            connection.close()
        finally:
            server.shutdown()
            server.server_close()
            worker.join(timeout=2)

    def test_http_minimal_request_uses_default_sampling(self):
        kv = FakeKVRuntime(pages=64)
        scheduler = ContinuousBatchScheduler(
            kv, SimpleNamespace(top_k=10, kv_cache=None),
            SimpleNamespace(device=torch.device("cpu")),
        )
        service = StreamingBatchService(scheduler)
        server = make_http_server(service)
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()

        def work(executor, runtime, request_ids, tokens, positions):
            for state, submitted in zip(executor.kv_cache.states, tokens):
                state.sequence_length += len(submitted)
            return {request_id: (torch.arange(10, 0, -1, dtype=torch.float32),
                                 torch.arange(10)) for request_id in request_ids}

        try:
            connection = HTTPConnection("127.0.0.1", server.server_port, timeout=5)
            with patch.object(batch_scheduler, "run_batch_work_item", side_effect=work):
                connection.request("POST", "/v1/generate", body=json.dumps({
                    "request_id": 1, "prompt_tokens": [1],
                }), headers={"Content-Type": "application/json"})
                response = connection.getresponse()
                body = response.read()
            self.assertEqual(response.status, 200)
            self.assertEqual(body.count(b"event: token"), 64)
            self.assertIn(b"event: done", body)
            self.assertEqual(kv.released, [1])
            connection.close()
        finally:
            server.shutdown()
            server.server_close()
            worker.join(timeout=2)

    def test_background_pump_bounds_slow_client_and_advances_other_request(self):
        kv = FakeKVRuntime(pages=64)
        scheduler = ContinuousBatchScheduler(
            kv, SimpleNamespace(top_k=2, kv_cache=None),
            SimpleNamespace(device=torch.device("cpu")),
        )
        service = StreamingBatchService(scheduler, max_pending_events=2)
        service.submit(1, [1], sampling=SamplingConfig(top_k=1, max_new_tokens=20))
        service.submit(2, [2], sampling=SamplingConfig(top_k=1, max_new_tokens=1))

        def work(executor, runtime, request_ids, tokens, positions):
            for state, submitted in zip(executor.kv_cache.states, tokens):
                state.sequence_length += len(submitted)
            return {request_id: (torch.tensor([2.0, 1.0]), torch.tensor([5, 2]))
                    for request_id in request_ids}

        completed, pump = Event(), service.pump

        def observe_completion():
            result = pump()
            if {1, 2} <= service.completed:
                completed.set()
            return result

        try:
            with (patch.object(batch_scheduler, "run_batch_work_item", side_effect=work),
                  patch.object(service, "pump", observe_completion)):
                slow = service.events(1)
                next(slow)
                self.assertTrue(completed.wait(2))
                self.assertTrue({1, 2} <= service.completed)
                self.assertLessEqual(service.streams[1].qsize(), 2)
                self.assertEqual(list(service.events(2))[-1][0], "done")
                slow.close()
                self.assertIn((1, "cancelled"), service.scheduler.recent)
        finally:
            service.close()

    def test_text_prompt_uses_tokenizer_and_streams_cumulative_text(self):
        class TinyTokenizer:
            def encode(self, prompt, add_special_tokens=True):
                return [1, 2] if prompt == "hello" and add_special_tokens else []

            def decode(self, tokens, skip_special_tokens=True):
                return "".join({5: "a", 2: "b"}[token] for token in tokens)

        service, kv = self.service()
        service.tokenizer = TinyTokenizer()
        server = make_http_server(service)
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()

        def work(executor, runtime, request_ids, tokens, positions):
            for state, submitted in zip(executor.kv_cache.states, tokens):
                state.sequence_length += len(submitted)
            return {request_id: (torch.tensor([2.0, 1.0]), torch.tensor([5, 2]))
                    for request_id in request_ids}

        try:
            connection = HTTPConnection("127.0.0.1", server.server_port, timeout=2)
            with patch.object(batch_scheduler, "run_batch_work_item", side_effect=work):
                connection.request("POST", "/v1/generate", body=json.dumps({
                    "request_id": 9, "prompt": "hello",
                    "sampling": {"top_k": 1, "max_new_tokens": 2},
                }), headers={"Content-Type": "application/json"})
                response = connection.getresponse()
                body = response.read()
            self.assertEqual(response.status, 200)
            self.assertIn(b'"text":"a"', body)
            self.assertEqual(kv.released, [9])
            self.assertEqual(service.generated, {})
            connection.close()
            with self.assertRaisesRegex(ValueError, "require a tokenizer"):
                StreamingBatchService(service.scheduler).encode_prompt("hello")
        finally:
            server.shutdown()
            server.server_close()
            worker.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
