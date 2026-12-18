"""True TCP loopback; deliberately excluded from guarded CPU profiles."""
from http.client import HTTPConnection
import json
from threading import Barrier, Event, Thread
import unittest
from unittest.mock import patch

from layer_streaming import batch_scheduler
from layer_streaming.service import make_http_server
from tests.test_alpha_service_regression import BrokenTokenizer, fixture


class AlphaServiceLoopbackTest(unittest.TestCase):
    def test_two_sse_clients_wake_and_healthy_client_keeps_output_order(self):
        svc, kv, remote, _, work, execute = fixture(BrokenTokenizer())
        server = make_http_server(svc)
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        gate = Barrier(2, timeout=4)
        first_at_start = Event()
        real_start = svc._start_background
        results = {}
        errors = []

        def start_both():
            first_at_start.set()
            gate.wait()
            real_start()

        def client(rid):
            conn = HTTPConnection("127.0.0.1", server.server_port, timeout=5)
            try:
                conn.request("POST", "/v1/generate", json.dumps({
                    "request_id": rid, "prompt_tokens": [1],
                    "sampling": {"top_k": 1, "max_new_tokens": 2},
                }), {"Content-Type": "application/json"})
                reply = conn.getresponse()
                results[rid] = (reply.status, reply.read())
            except Exception as error:
                errors.append(error)
            finally:
                conn.close()

        clients = [Thread(target=client, args=(rid,), daemon=True) for rid in (1, 2)]
        try:
            with patch.object(svc, "_start_background", side_effect=start_both), patch.object(
                batch_scheduler, "run_batch_work_item", side_effect=execute
            ):
                clients[0].start()
                self.assertTrue(first_at_start.wait(3))
                clients[1].start()
                for thread in clients:
                    thread.join(6)
                self.assertFalse(any(thread.is_alive() for thread in clients))
                self.assertFalse(errors)
                bad_status, bad = results[1]
                ok_status, ok = results[2]
                self.assertEqual((bad_status, ok_status), (200, 200))
                self.assertEqual(bad.count(b"event: error"), 1)
                self.assertNotIn(b"event: done", bad)
                self.assertEqual(ok.count(b"event: token"), 2)
                self.assertEqual(ok.count(b"event: done"), 1)
                self.assertNotIn(b"event: error", ok)
                self.assertLess(ok.find(b"event: token"), ok.rfind(b"event: token"))
                self.assertLess(ok.rfind(b"event: token"), ok.find(b"event: done"))
                self.assertEqual(work, [(1, 2), (2,)])
                self.assertCountEqual(kv.released, [1, 2])
                self.assertCountEqual(remote, [1, 2])
        finally:
            gate.abort()
            server.shutdown()
            server.server_close()
            worker.join(2)
            svc.close()
