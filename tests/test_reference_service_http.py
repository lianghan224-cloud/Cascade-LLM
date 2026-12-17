"""Loopback integration tests for the explicit HF reference service."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from threading import Event, Thread
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from layer_streaming.reference_server import ReferenceEngine, make_server


def call(server, path, body=None):
    url = "http://127.0.0.1:" + str(server.server_port) + path
    request = Request(url, data=None if body is None else json.dumps(body).encode())
    try:
        with urlopen(request, timeout=10) as response:
            return response.status, json.load(response)
    except HTTPError as error:
        with error:
            return error.code, json.load(error)


class ServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        checkpoint = Path(cls.tmp.name) / "model"
        subprocess.run([sys.executable, "-m", "tools.create_tiny_llama_checkpoint",
                        "--output", str(checkpoint)], check=True)
        tokenizer_path = checkpoint / "tokenizer_config.json"
        tokenizer_config = json.loads(tokenizer_path.read_text())
        tokenizer_config["chat_template"] = "{{ messages[-1]['content'] }}"
        tokenizer_path.write_text(json.dumps(tokenizer_config))
        cls.engine = ReferenceEngine(checkpoint, "cpu", 64, 8, "fixture")

    def start(self, engine, slots=4):
        server = make_server(engine, slots=slots)
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(thread.join, 5)
        self.addCleanup(server.shutdown)
        return server

    def test_generation_and_health(self):
        server = self.start(self.engine)
        self.assertEqual(call(server, "/health"),
                         (200, {"status": "ready", "engine": "hf-reference"}))
        self.assertEqual(call(server, "/v1/models")[1]["data"][0]["id"], "fixture")
        request = {"model": "fixture", "prompt": "hello", "max_tokens": 2}
        status, reply = call(server, "/v1/completions", request)
        self.assertEqual(status, 200, reply)
        self.assertEqual(reply["choices"][0]["text"], "tok_142 tok_143")
        self.assertEqual(reply["usage"]["completion_tokens"], 2)
        self.assertEqual(reply["choices"][0]["finish_reason"], "length")

    def test_chat_completion(self):
        server = self.start(self.engine)
        status, reply = call(server, "/v1/chat/completions", {
            "model": "fixture", "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 2,
        })
        self.assertEqual(status, 200, reply)
        self.assertEqual(reply["object"], "chat.completion")
        self.assertEqual(reply["choices"][0]["message"],
                         {"role": "assistant", "content": "tok_142 tok_143"})

    def test_invalid_requests(self):
        server = self.start(self.engine)
        endpoint = "/v1/completions"
        for body in ([], {"prompt": ""}, {"prompt": "ok", "max_tokens": 9},
                     {"prompt": "ok", "temperature": 0.3}, {"prompt": "ok", "stream": True},
                     {"prompt": "ok", "max_tokens": True}, {"prompt": "hello " * 66}):
            with self.subTest(body=body):
                self.assertEqual(call(server, endpoint, body)[0], 400)
        self.assertEqual(call(server, endpoint, {"prompt": "x" * 65536})[0], 413)
        self.assertEqual(call(server, "/missing")[0], 404)

    def test_overload_and_recovery(self):
        started, finish = Event(), Event()

        class BlockedEngine:
            def complete(self, body, chat):
                started.set()
                if not finish.wait(5):
                    raise RuntimeError("test timed out")
                return {"completed": True}

        server = self.start(BlockedEngine(), slots=1)
        results = []
        worker = Thread(target=lambda: results.append(call(server, "/v1/completions", {})))
        worker.start()
        try:
            self.assertTrue(started.wait(5))
            self.assertEqual(call(server, "/health")[0], 503)
        finally:
            finish.set()
            worker.join(5)
        self.assertEqual(results, [(200, {"completed": True})])


if __name__ == "__main__":
    unittest.main(verbosity=2)
