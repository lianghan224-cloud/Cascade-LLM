"""Client replay records actual SSE tokens and disconnects."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from threading import Thread
import unittest

from tools.replay_validation_service import replay_one


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        assert request["prompt_tokens"] == [1, 2]
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        self.end_headers()
        try:
            self.wfile.write(b'event: token\ndata: {"token_id":3}\n\n')
            self.wfile.write(b'event: token\ndata: {"token_id":4}\n\n')
            self.wfile.write(b'event: done\ndata: {"status":"finished"}\n\n')
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass
        self.close_connection = True

    def log_message(self, *_args):
        pass


class ReplayValidationServiceTest(unittest.TestCase):
    def test_replay_counts_actual_new_tokens_and_client_boundary(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            url = "http://127.0.0.1:{}/v1/generate".format(server.server_port)
            sample = {"id": "test", "input_ids": [1, 2]}
            result = replay_one(url, sample, 1, seed=1, max_new_tokens=2,
                                eos_ids=[], timeout=5, cancel_after_first=False)
            self.assertEqual(result["token_ids"], [3, 4])
            self.assertEqual(result["actual_new_tokens"], 2)
            self.assertEqual(result["status"], "finished")
            self.assertGreaterEqual(result["client_generation_seconds"],
                                    result["client_ttft_seconds"])
            cancelled = replay_one(url, sample, 2, seed=1, max_new_tokens=2,
                                   eos_ids=[], timeout=5, cancel_after_first=True)
            self.assertEqual(cancelled["actual_new_tokens"], 1)
            self.assertEqual(cancelled["status"], "client_disconnect_after_first_token")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)


if __name__ == "__main__":
    unittest.main()
