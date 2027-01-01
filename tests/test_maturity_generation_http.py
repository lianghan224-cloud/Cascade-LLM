"""CPU-only real loopback requests. Run separately from socket-denied tests."""
from http.client import HTTPConnection
import json
from threading import Thread
import unittest

from layer_streaming.entry_manifest import serve_manifest
from layer_streaming.service import make_http_server
from tests.test_maturity_generation import TinyFixture


class TinyGenerationHTTP(TinyFixture, unittest.TestCase):
    def test_http_json_and_sse_share_defaults_and_reject_bad_limits(self):
        def run(svc, identity):
            with make_http_server(svc) as server:
                worker = Thread(target=server.serve_forever,kwargs={"poll_interval":.05},daemon=True)
                worker.start()
                def post(body, accept):
                    client = HTTPConnection("127.0.0.1",server.server_port,timeout=30)
                    try:
                        client.request("POST","/v1/generate",json.dumps(body),
                                       {"Content-Type":"application/json","Accept":accept})
                        response = client.getresponse()
                        return response.status,response.read().decode()
                    finally:
                        client.close()
                try:
                    for accept in ("application/json","text/event-stream"):
                        code, text = post(self.request(sampling={"top_k":2}), accept)
                        self.assertEqual(code,400)
                        self.assertIn("[1, 1]",json.loads(text)["error"])
                        for opts,tokens,reason in (({},[self.extra],"eos"),
                                ({"sampling":{"max_new_tokens":3}},[self.extra],"eos"),
                                ({"sampling":{"max_new_tokens":3},"eos_token_ids":[]},self.greedy,"length")):
                            code,text = post(self.request(**opts),accept)
                            self.assertEqual(code,200,text)
                            if accept == "application/json":
                                done = json.loads(text)
                                self.assertEqual(done["token_ids"],tokens)
                            else:
                                events = [x.splitlines() for x in text.strip().split("\n\n")]
                                self.assertEqual([e[0] for e in events], ["event: token"]*len(tokens)+["event: done"])
                                self.assertEqual([json.loads(e[1][6:])["token_id"] for e in events[:-1]],tokens)
                                done = json.loads(events[-1][1][6:])
                                self.assertEqual(done["output_tokens"],len(tokens))
                            self.assertEqual((done["status"],done["finish_reason"]),("finished",reason))
                finally:
                    server.shutdown()
                    worker.join(timeout=5)
            self.clean(svc)
        serve_manifest(self.multi(),on_ready=run)
