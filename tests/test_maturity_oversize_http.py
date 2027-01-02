"""Real CPU loopback comparison. No adapter stubs, simulated device or qualification."""
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
import os
import unittest
from unittest.mock import patch

import torch
from layer_streaming.entry_manifest import load_manifest, serve_manifest
from layer_streaming.service import make_http_server
from tools.d3_observe import runtime_id
from tools.make_manifest_tiny_checkpoint import fixture
from tools.practical_oversize import OWNER, case_for, numerical
from tools import practical_oversize_hf as hf
from tools.release_d2_evidence import validate_runs
from tools.release_d2_http import live_free
from tests.test_maturity_oversize_hf import sample


class OversizeLoopback(unittest.TestCase):
    def test_real_accelerate_vs_ordinary_rows_same_file_and_owner(self):
        self.assertIsNone(torch.version.cuda)
        with TemporaryDirectory() as folder,patch.dict(os.environ,CUDA_VISIBLE_DEVICES="-1"):
            root = Path(folder)
            _, manifest = fixture(root)
            path = root/"requests.json"
            hf.save(path,sample())
            hf.run(manifest,path,None,root/"ref",cpu_fixture=True)
            ref, [record] = hf.validate(root/"ref",manifest,path,binding=None)
            entry = load_manifest(manifest)
            case = case_for(dict(limits=dict(entry.limits),native=dict(max_context=128,prefill_batch_tokens=8)),record)
            candidates = []
            def run(service,identity):
                self.assertEqual(identity["checkpoint_sha256"],ref["checkpoint_sha256"])
                with make_http_server(service) as server:
                    thread = Thread(target=server.serve_forever,kwargs=dict(poll_interval=.05))
                    thread.start()
                    try:
                        rows = live_free(server,service,case,10,cuda=False,selected_only=True)
                    finally:
                        server.shutdown()
                        thread.join(timeout=5)
                    self.assertFalse(thread.is_alive())
                self.assertFalse(service.streams or service.scheduler.requests or service.cleanup_errors)
                validate_runs(case,rows,"free",practical=True,ordinary=True)
                live = runtime_id(service)
                self.assertIsNone(live["card"])
                self.assertEqual(live["weights"],ref["loaded"])
                self.assertEqual(rows["kv_allocated_at_end"],0)
                candidates.append(rows)
            for _ in range(2):
                serve_manifest(entry,on_ready=run)
            first,repeat = candidates
            result = numerical(record,first["raw"][OWNER],repeat["raw"][OWNER],
                               first["terminal"][OWNER]["tokens"])
            self.assertTrue(result["practical"],result)
            self.assertTrue(result["serial_independent_bitwise"])
            self.assertEqual(len(result["positions"]),3)
            self.assertFalse(ref["qualification"])
