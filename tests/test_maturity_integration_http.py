"""Real installed-probe SSE client against a separate local CPU manifest service."""
import json
from threading import Thread
import unittest

from layer_streaming.entry_manifest import load_manifest, serve_manifest
from layer_streaming.service import make_http_server
from tests.test_maturity_integration import NaturalFixture
from tools import entry_probe


class InstalledDelivery(NaturalFixture, unittest.TestCase):
    def test_repeated_prompt_owner_order_and_real_sse_reasons_match_cli_hf(self):
        cli = self.cli("run")
        doc = self.reference()
        out = self.root / "delivery"
        out.mkdir()
        entry_probe.save(out / "run.json", dict(requests=self.requests))

        def run(service, identity):
            rows = entry_probe.natural_rows(doc, self.manifest, self.requests,
                                            service.default_eos_token_ids, self.model.config.vocab_size)
            with make_http_server(service, readiness=lambda: (service.is_ready(), {"identity": identity})) as http:
                worker = Thread(target=http.serve_forever, kwargs={"poll_interval": .05}, daemon=True)
                worker.start()
                try:
                    entry_probe.client(http.server_port, out)
                finally:
                    http.shutdown()
                    worker.join(timeout=5)
            self.assertFalse(worker.is_alive())
            wire = json.loads((out / "http.json").read_text())
            self.assertEqual(wire["identity"], cli["identity"])
            self.assertEqual(wire["finish_reasons"], [row["finish_reason"] for row in rows])
            comparison = entry_probe.compare_deliveries(
                self.requests, cli["results"], wire, [row["token_ids"] for row in rows],
                natural=rows, vocab=self.model.config.vocab_size)
            for key in ("cli_http_equal", "hf_equal", "hf_tokens_equal", "hf_reasons_equal", "natural"):
                self.assertTrue(comparison[key])
            self.clean(service)

        serve_manifest(load_manifest(self.path), on_ready=run)
