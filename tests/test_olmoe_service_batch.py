"""The public OLMoE service constructs the real engine and shared batch KV."""

from contextlib import contextmanager, redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from safetensors.torch import save_file
from transformers import OlmoeForCausalLM

from layer_streaming import ExecutionPolicy
from layer_streaming.chat import SamplingConfig
from layer_streaming.kv import PagedKVRuntime
from layer_streaming.moe.adapters import OlmoeModelAdapter
from layer_streaming.moe.olmoe_engine import OlmoeStreamingEngine
from tools.serve_gloo_pp_cpu import main
from tests.test_moe_adapter import tiny_olmoe_config
from tests.test_olmoe_public_batch import CPUExpertTransfer, FakeEvent, FakeStream


class OlmoeServiceBatchTest(unittest.TestCase):
    def test_plan_and_public_batch_service_share_one_kv_pool(self):
        torch.manual_seed(619)
        config = tiny_olmoe_config()
        reference = OlmoeForCausalLM(config).to(torch.bfloat16).eval()
        with TemporaryDirectory() as directory:
            checkpoint = Path(directory)
            # This CPU fixture needs checkpoint bytes, not the HF exporter.
            # With Accelerate installed, save_pretrained imports TorchDynamo's
            # CUDA Event type registry, incompatible with the no-CUDA guard.
            config.architectures = ["OlmoeForCausalLM"]
            config.torch_dtype = torch.bfloat16
            config.save_pretrained(checkpoint)
            save_file({key: value.detach().clone().contiguous()
                       for key, value in reference.state_dict().items()},
                      checkpoint / "model.safetensors", metadata={"format": "pt"})
            args = ["--checkpoint", str(checkpoint), "--mode", "single",
                    "--device", "cuda", "--safety-margin-mib", "0",
                    "--gpu-memory-budget-mib", "64", "--vocab-chunk-mib", "1",
                    "--page-count", "8", "--max-active", "4",
                    "--max-batch-size", "4", "--prefill-chunk-tokens", "2",
                    "--top-k", "3"]
            output = StringIO()
            with redirect_stdout(output):
                main(args + ["--plan-only"])
            plan = json.loads(output.getvalue())
            self.assertEqual(plan["kv"]["pool_bytes"], 2 * 8 * 16 * 2 * 8 * 2 * 2)
            self.assertEqual(plan["scheduler"]["max_work_item_tokens"], 8)
            with redirect_stdout(output := StringIO()):
                main(args + ["--plan-only", "--page-count", "256",
                             "--max-batch-size", "16", "--prefill-chunk-tokens", "128",
                             "--gpu-memory-budget-mib", "1"])
            split = json.loads(output.getvalue())
            self.assertGreaterEqual(split["scheduler"]["max_work_item_tokens"], 1)
            self.assertLess(split["scheduler"]["max_work_item_tokens"], 16 * 128)
            self.assertLessEqual(split["streaming_budget"]["gpu_total_bytes"], 1 << 20)
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                main(args + ["--plan-only", "--mode", "pp2"])
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                main(args + ["--plan-only", "--device", "cpu"])
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                main(args + ["--plan-only", "--gpu-weight-budget-mib", "1024"])
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                main(args + ["--plan-only", "--gpu-memory-budget-mib", "1",
                             "--safety-margin-mib", "1024"])

            class Resident(dict):
                device = torch.device("cpu")

            weights = Resident(reference.state_dict())
            weights.nbytes = plan["streaming_budget"]["gpu_resident_bytes"]
            sidecar = OlmoeModelAdapter().build_moe_plan(
                config, ExecutionPolicy(vocab_chunk_bytes=1 << 20))
            stream = FakeStream()
            transfer = CPUExpertTransfer(
                sidecar.execution_plan, weights,
                max(unit.transfer_bytes for unit in sidecar.execution_plan.units
                    if unit.operation == "expert"), stream)
            manager = PagedKVRuntime(
                layer_count=config.num_hidden_layers,
                num_query_heads=config.num_attention_heads,
                num_kv_heads=config.num_key_value_heads,
                head_dim=config.hidden_size // config.num_attention_heads,
                page_count=8, page_size=16, dtype=torch.bfloat16,
                device="cpu", allow_reference=True)
            manager.device = torch.device("cuda:0")
            active = [stream]

            @contextmanager
            def use_stream(selected):
                previous = active[0]
                active[0] = selected
                try:
                    yield
                finally:
                    active[0] = previous

            class CPUAttentionRuntime:
                device = torch.device("cpu")
                compute_stream = stream
                fail_next = False
                observed = []

                def run_units(self, executor, state, units):
                    if units and units[0].layer_id == 0:
                        self.observed.append(executor.kv_cache.query_lengths)
                    if self.fail_next:
                        self.fail_next = False
                        raise RuntimeError("injected attention failure")
                    for unit in units:
                        state = executor(unit, weights, state)
                    return state

            runtime = CPUAttentionRuntime()
            opened = SimpleNamespace(store=None, resident=weights, runtime=runtime,
                                     vocab_runtime=None)
            engines = []

            def construct(*positional, **options):
                engine = OlmoeStreamingEngine(*positional, **options)
                self.assertIsNone(engine.executor._owned_kv_manager)
                self.assertIs(options["kv_runtime"], manager)
                engine.device = torch.device("cpu")
                manager.device = torch.device("cpu")
                engines.append(engine)
                return engine

            class FakeServer:
                server_port = 8000

                def __init__(self, service):
                    self.service = service

                def server_close(self):
                    pass

                def serve_forever(self):
                    service = self.service
                    case = test_case
                    with torch.inference_mode():
                        for request_id, prompt in enumerate(((2, 3), (2,),
                                                              (2, 3, 4), (2,)), 1):
                            service.submit(request_id, prompt,
                                           sampling=SamplingConfig(top_k=1 if request_id == 1 else 3,
                                                                   max_new_tokens=3),
                                           eos_token_ids=(range(config.vocab_size)
                                                          if request_id == 1 else ()),
                                           seed=request_id)
                        service.pump()
                        service.submit(5, (2,), sampling=SamplingConfig(
                            top_k=2, max_new_tokens=1), seed=5)
                        service.cancel(3)
                        for _ in range(8):
                            service.pump()
                            if all(service.scheduler.requests[item].status in
                                   {"finished", "cancelled"} for item in (1, 2, 4, 5)):
                                break
                        case.assertEqual(service.scheduler.requests[1].status, "finished")
                        case.assertEqual(service.scheduler.requests[3].status, "cancelled")
                        case.assertEqual(service.scheduler.requests[5].status, "finished")
                        with patch.object(service, "_start_background"):
                            for request_id in (1, 2, 3, 4, 5):
                                events = list(service.events(request_id))
                                case.assertEqual(events[-1][0], "done")
                                if request_id == 1:
                                    case.assertEqual(sum(event == "token" for event, _ in events), 1)
                        service.submit(6, (2,), sampling=SamplingConfig(
                            top_k=1, max_new_tokens=3))
                        service.pump()
                        with patch.object(service, "_start_background"):
                            disconnected = service.events(6)
                            case.assertEqual(next(disconnected)[0], "token")
                            disconnected.close()
                        case.assertIn((6, "cancelled"), service.scheduler.recent)
                        service.submit(7, (2,), sampling=SamplingConfig(
                            top_k=1, max_new_tokens=1))
                        service.pump()
                        with patch.object(service, "_start_background"):
                            case.assertEqual(list(service.events(7))[-1][0], "done")
                        service.submit(8, (2,), sampling=SamplingConfig(
                            top_k=1, max_new_tokens=2))
                        runtime.fail_next = True
                        service.pump()
                        with patch.object(service, "_start_background"):
                            case.assertEqual(list(service.events(8))[-1][0], "error")
                        case.assertEqual(manager.page_pool.allocated_pages, 0)
                        case.assertEqual(transfer.temporary_cache.used_bytes, 0)
                        case.assertEqual(transfer._tickets, {})
                        case.assertEqual(len(transfer.loads),
                                         sum(sum(block.metrics.selected_experts_per_step)
                                             for block in engines[0].blocks))
                        case.assertIn((2, 1, 2, 1), runtime.observed)
                        case.assertIn((1,), runtime.observed)
                        case.assertTrue(all(sum(lengths) <= engines[0].max_work_item_tokens
                                            for lengths in runtime.observed))
                    raise KeyboardInterrupt

            test_case = self
            with (patch("tools.olmoe_single_cuda_service.PagedKVRuntime", return_value=manager),
                  patch("tools.olmoe_single_cuda_service.OlmoeStreamingEngine",
                        side_effect=construct),
                  patch("tools.olmoe_single_cuda_service.make_http_server",
                        side_effect=lambda service, **_: FakeServer(service)),
                  patch("tools.serve_gloo_pp_cpu.AutoTokenizer.from_pretrained",
                        return_value=SimpleNamespace(decode=lambda *_args, **_kwargs: "x")),
                  patch("layer_streaming.moe.olmoe_engine.open_dense_streaming_resources",
                        return_value=opened),
                  patch("layer_streaming.moe.olmoe_engine.ExpertTransferEngine",
                        return_value=transfer),
                  patch("layer_streaming.moe.olmoe_engine.SelectedExpertHostBridge",
                        return_value=SimpleNamespace(
                            copy=lambda ids: tuple(ids.reshape(-1).tolist()))),
                  patch.object(torch.cuda, "device_count", return_value=1),
                  patch.object(torch.cuda, "set_device") as select_device,
                  patch.object(torch.cuda, "mem_get_info", return_value=(1 << 30, 1 << 30)),
                  patch.object(torch.cuda, "empty_cache"),
                  patch.object(torch.cuda, "synchronize"),
                  patch.object(torch.cuda, "current_stream", return_value=stream),
                  patch.object(torch.cuda, "stream", side_effect=use_stream),
                  patch.object(torch.cuda, "Event", side_effect=FakeEvent),
                  redirect_stdout(StringIO())):
                main(args)
            select_device.assert_called_once_with(torch.device("cuda:0"))
            self.assertEqual(len(engines), 1)
            self.assertTrue(engines[0].closed)
            self.assertTrue(transfer.closed)
            self.assertEqual(manager.page_pool.allocated_pages, 0)


if __name__ == "__main__":
    unittest.main()
