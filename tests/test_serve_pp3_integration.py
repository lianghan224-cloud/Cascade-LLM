"""Public PP=3 CPU service runs a real tiny batch through the scheduler."""

from http.client import HTTPConnection
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest

import psutil


ROOT = Path(__file__).resolve().parents[1]


class ServePP3IntegrationTest(unittest.TestCase):
    def test_two_three_and_four_rank_tiny_generation(self):
        for count in (2, 3, 4):
            with self.subTest(ranks=count):
                self._run(count)

    def _run(self, count):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "checkpoint"
            environment = dict(os.environ, CUDA_VISIBLE_DEVICES="",
                               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                               OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
            subprocess.run([
                sys.executable, str(ROOT / "tools/create_tiny_llama_checkpoint.py"),
                "--output", str(checkpoint), "--layers", str(max(3, count)),
                "--hidden-size", "16", "--intermediate-size", "32",
                "--vocab-size", "32", "--max-context", "128",
            ], check=True, cwd=ROOT, env=environment, capture_output=True)
            with socket.socket() as listener:
                listener.bind(("127.0.0.1", 0))
                port = listener.getsockname()[1]
            command = [
                sys.executable, "-m", "torch.distributed.run", "--standalone",
                "--nproc_per_node={}".format(count),
                str(ROOT / "tools/serve_gloo_pp_cpu.py"),
                "--checkpoint", str(checkpoint), "--mode", "pp", "--pp", str(count),
                "--layer-counts", "1,2" if count == 2 else
                ",".join("1" for _ in range(count)),
                "--port", str(port),
            ]
            with tempfile.TemporaryFile(mode="w+t") as log:
                process = subprocess.Popen(command, cwd=ROOT, env=environment,
                                           stdout=log, stderr=subprocess.STDOUT,
                                           text=True)
                try:
                    deadline = time.monotonic() + 30
                    while time.monotonic() < deadline:
                        log.seek(0)
                        content = log.read()
                        if "SSE listening" in content:
                            break
                        if process.poll() is not None:
                            self.fail("PP service exited: " + content[-1500:])
                        time.sleep(0.1)
                    else:
                        self.fail("PP service startup timed out: " + content[-1500:])
                    connection = HTTPConnection("127.0.0.1", port, timeout=15)
                    connection.request("POST", "/v1/generate", body=json.dumps({
                        "request_id": 1, "prompt_tokens": [1, 2],
                        "sampling": {"top_k": 1, "max_new_tokens": 2},
                    }), headers={"Content-Type": "application/json"})
                    response = connection.getresponse()
                    body = response.read()
                    connection.close()
                    self.assertEqual(response.status, 200)
                    self.assertEqual(body.count(b"event: token"), 2)
                    self.assertEqual(body.count(b"event: done"), 1)
                    self.assertNotIn(b"event: error", body)
                finally:
                    if process.poll() is None:
                        workers = psutil.Process(process.pid).children(recursive=True)
                        coordinators = [worker for worker in workers
                                        if worker.is_running() and
                                        worker.environ().get("LOCAL_RANK") == "0"]
                        if not coordinators:
                            process.kill()
                            process.wait(timeout=2)
                            self.fail("PP rank zero was unavailable for normal shutdown")
                        coordinators[0].send_signal(signal.SIGINT)
                        try:
                            status = process.wait(timeout=12)
                        except subprocess.TimeoutExpired:
                            process.kill()
                            process.wait(timeout=2)
                            self.fail("PP workers did not exit after rank-zero shutdown")
                        log.seek(0)
                        self.assertEqual(status, 0, log.read()[-1500:])


if __name__ == "__main__":
    unittest.main()
