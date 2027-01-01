"""Public phased serving and immutable Qwen numerics. CPU doubles, never a GPU acceptance."""
from contextlib import ExitStack, closing, redirect_stderr, redirect_stdout
from dataclasses import replace
from http.client import HTTPConnection
from io import StringIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from layer_streaming.attention.paged import default_paged_registry
from layer_streaming.attention.paged.native_flash_sdpa_b2_2k_serial import NAME as SERIAL
from layer_streaming.attention.paged.native_flash_sdpa_b4_short import NAME as FOUR
from layer_streaming.attention.paged.native_flash_sdpa_b2_2k import NAME as UNQUALIFIED_LONG_PACKED
from layer_streaming.batch_service_plan import resolve_phased_batch_service
from layer_streaming.kv import PagedKVRuntime
from layer_streaming.kv.kernel_backend import TorchPagedKVKernelBackend
from layer_streaming.qwen3 import Qwen3DecodeExecutor
from tools import serve_gloo_pp_cpu as cli
from tests.test_shared_batch_demand import bf, payload, wait_for, zero

GATHER = "gather_sdpa_prefill"
CONFIG = dict(model_type="qwen3", architectures=["Qwen3ForCausalLM"], num_hidden_layers=36, hidden_size=4096,
              intermediate_size=12288, vocab_size=151936, num_attention_heads=32,
              num_key_value_heads=8, head_dim=128, hidden_act="silu", rms_norm_eps=1e-6,
              max_position_embeddings=40960, rope_theta=1e6, torch_dtype="bfloat16",
              attention_bias=False, rope_scaling=None, tie_word_embeddings=False,
              use_sliding_window=False, sliding_window=None)


class PublicPhasedQwen(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.directory = Path(self.stack.enter_context(TemporaryDirectory()))
        (self.directory / "config.json").write_text(json.dumps(CONFIG))
        self.args = ["--checkpoint", str(self.directory), "--mode", "single", "--device", "cuda",
                     "--native-phased-decode", SERIAL, "--kv-prefill-backend", GATHER,
                     "--max-active", "2", "--max-batch-size", "2", "--prefill-chunk-tokens", "2048",
                     "--port", "0", "--page-count", "258"]
        self.manifest = self.stack.enter_context(patch.object(cli.CheckpointManifest, "from_path"))

    def test_public_plan_and_model_specific_refusals(self):
        from layer_streaming.model_config import load_local_model_config
        with (patch("torch.cuda.init", side_effect=AssertionError("CPU plan touched CUDA")),
              patch.object(cli, "require_visible_cuda", side_effect=AssertionError("CPU plan probed GPU")),
              redirect_stdout(StringIO()) as stream):
            cli.main(self.args + ["--plan-only"])
        meta = json.loads(stream.getvalue())
        helper = meta["native_phased_decode"]
        self.assertEqual((helper["decode_widths"], helper["lm_head"], helper["fallback"]),
                         ([1,2], "streamed", False))
        self.assertEqual((helper["attention_mode"], helper["attention_calls_by_width"]),
                         ("serial_two_dense_calls", {"1":1, "2":2}))
        allow = resolve_phased_batch_service(default_paged_registry(), decode=SERIAL, prefill=GATHER)
        cfg = load_local_model_config(self.directory)
        numerical = allow.qualify_model(cfg, device="cuda:0").dense_numerics
        self.assertIs(numerical.executor_type, Qwen3DecodeExecutor)
        self.assertTrue(numerical.stream_lm_head)
        deny = resolve_phased_batch_service(default_paged_registry(), decode=UNQUALIFIED_LONG_PACKED, prefill=GATHER)
        with self.assertRaisesRegex(ValueError, "not qualified this phased Decode"):
            deny.qualify_model(cfg, device="cuda:0")
        for mutation in (dict(partial_rotary_factor=.5), dict(rope_theta=10000),
                         dict(mlp_bias=True), dict(tie_word_embeddings=True), dict(use_sliding_window=True),
                         dict(architectures=["Qwen3MoeForCausalLM"]), dict(max_position_embeddings=8192),
                         dict(attention_dropout=.1), dict(sliding_window=4096)):
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                changed = SimpleNamespace(**(vars(cfg) | mutation))
                allow.qualify_model(changed, device="cuda:0")
        for more in (["--max-batch-size", "4"], ["--page-count", "256"],
                     ["--resident-lm-head"], ["--native-b2"], ["--kv-attention-backend", "native_flash_sdpa_decode"]):
            self.manifest.reset_mock()
            with self.subTest(more=more), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                cli.main(self.args + more + ["--plan-only"])
            self.manifest.assert_not_called()

    def test_public_short_four_is_a_separate_bounded_opt_in(self):
        from layer_streaming.model_config import load_local_model_config
        args = list(self.args)
        for key, value in (('--native-phased-decode', FOUR), ('--max-active', '4'),
                           ('--max-batch-size', '4'), ('--prefill-chunk-tokens', '64'),
                           ('--page-count', '16')):
            args[args.index(key) + 1] = value
        with patch.object(cli, 'require_visible_cuda', side_effect=AssertionError("plan touched CUDA")), redirect_stdout(StringIO()) as stream:
            cli.main(args + ["--plan-only"])
        route = json.loads(stream.getvalue())['native_phased_decode']
        self.assertEqual((route['decode'], route['decode_widths'], route['max_context'], route['workspace_reserve_bytes']),
                         (FOUR, [1, 2, 4], 64, 16 << 20))
        self.assertEqual((route['lm_head'], route['fallback'], route['status']),
                         ('streamed', False, 'experimental_not_device_qualified'))
        self.manifest.reset_mock()
        for replace_arg in (['--max-batch-size', '3'], ['--max-active', '8'],
                            ['--prefill-chunk-tokens', '2048'], ['--page-count', '15'],
                            ['--resident-lm-head'], ['--kv-prefill-backend', 'generic_cuda']):
            with self.subTest(args=replace_arg), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                cli.main(args + replace_arg + ['--plan-only'])
        self.manifest.assert_not_called()
        cfg = load_local_model_config(self.directory)
        plan = resolve_phased_batch_service(default_paged_registry(), decode=FOUR, prefill=GATHER)
        self.assertIs(plan.qualify_model(cfg, device="cuda:0").dense_numerics.executor_type, Qwen3DecodeExecutor)
        with self.assertRaisesRegex(ValueError, 'Qwen3-8B'):
            plan.qualify_model(SimpleNamespace(**(vars(cfg) | {'num_hidden_layers': 28})), device="cuda:0")

    def test_rank_constructs_the_real_qwen_executor_without_another_weight_loader(self):
        from layer_streaming.adapter import ExecutionPolicy
        from layer_streaming.engine import DenseRankStreamingEngine
        from layer_streaming.model_config import load_local_model_config
        from layer_streaming.parallel_topology import plan_pipeline_ranks
        cfg = load_local_model_config(self.directory)
        service = resolve_phased_batch_service(default_paged_registry(), decode=SERIAL, prefill=GATHER)
        receipt = service.qualify_model(cfg, device="cuda:0")
        policy = ExecutionPolicy(vocab_chunk_bytes=4 << 20, linear_backend=receipt.dense_numerics.linear_backend)
        plan = receipt.adapter.build_execution_plan(cfg, policy)
        rank, = plan_pipeline_ranks(plan, ["cuda:0"])
        kv = object()
        # Establish the real model class / host RoPE / streaming vocabulary ABI.
        # No checkpoint read. Avoid substituting either the executor or rank engine.
        opened = SimpleNamespace(store=object(), resident=SimpleNamespace(device=torch.device("cpu")),
                                 runtime=SimpleNamespace(), vocab_runtime=SimpleNamespace(stream_lm_head=True,
                                 requestwise_projection=False), timings_seconds={})
        limits = dict(slots=2, prefetch_depth=2, top_k=10, max_batch_tokens=2048,
                      page_count=258, page_size=16, gpu_weight_budget_bytes=4 << 30,
                      pinned_budget_bytes=1 << 30, requestwise_linear=True, phased_model=receipt)
        with patch("layer_streaming.engine.open_dense_streaming_resources",return_value=opened) as loader:
            with DenseRankStreamingEngine(cfg,self.directory,plan,rank,"cuda:0",kv,**limits) as engine:
                self.assertIs(type(engine.executor),Qwen3DecodeExecutor)
                self.assertEqual(opened.runtime.resource_envelope.phase_workspace,
                                 service.prefill_workspace_bytes + service.decode_workspace_bytes)
                self.assertIs(engine.executor.resident,opened.resident)
                self.assertIs(engine.executor.vocab_runtime,opened.vocab_runtime)
                self.assertIs(engine.executor.kv_cache,kv)
                self.assertTrue(engine.executor.requestwise_linear)
                self.assertFalse(engine.executor.vocab_runtime.requestwise_projection)
                freq = engine.executor.rotary.inv_freq
                self.assertEqual((freq.device.type,freq.dtype),("cpu",torch.float32))
                self.assertIs(engine.executor.rotary.original_inv_freq,freq)
            self.assertEqual(loader.call_count,1)
            with self.assertRaisesRegex(ValueError, "attention workspace"):
                DenseRankStreamingEngine(cfg,self.directory,plan,rank,"cuda:0",kv,
                    attention_workspace_bytes=service.prefill_workspace_bytes+service.decode_workspace_bytes-1,**limits)
            self.assertEqual(loader.call_count,1)
            self.assertFalse(loader.call_args.kwargs["allow_extra"])
            loader.reset_mock()
            # A mutable/miswired receipt must never instantiate a different class
            # or allocate/load temporary model resources before being rejected.
            forged = replace(receipt, _facts=replace(receipt._facts, dense_numerics=replace(
                receipt.dense_numerics, executor_type=object)))
            with self.assertRaisesRegex(ValueError, "changed after qualification"):
                DenseRankStreamingEngine(cfg,self.directory,plan,rank,"cuda:0",kv,
                                         **(limits | {"phased_model":forged}))
            loader.assert_not_called()

    def test_rank_receives_same_qualified_backend_and_linear_plan(self):
        from layer_streaming.adapter import ExecutionPolicy
        from layer_streaming.backend_plan import resolve_backend_plan
        from layer_streaming.engine import DenseRankStreamingEngine
        from layer_streaming.model_config import load_local_model_config
        from layer_streaming.parallel_topology import plan_pipeline_ranks
        cfg = load_local_model_config(self.directory)
        plan = resolve_backend_plan(cfg, "serve", device="cuda", phased=SERIAL,
                prefill=GATHER, decode=SERIAL, width=2).with_phased_service(
                    default_paged_registry(), prefill=GATHER, decode=SERIAL)
        receipt = plan.qualify_service_model(cfg, device="cuda:0")
        storage = receipt.adapter.build_execution_plan(cfg, ExecutionPolicy(
            vocab_chunk_bytes=4<<20, linear_backend=receipt.dense_numerics.linear_backend))
        rank,=plan_pipeline_ranks(storage,["cuda:0"])
        opened=SimpleNamespace(store=object(),resident=SimpleNamespace(device=torch.device("cpu")),
            runtime=SimpleNamespace(),vocab_runtime=SimpleNamespace(stream_lm_head=True,requestwise_projection=False),timings_seconds={})
        limits=dict(slots=2,prefetch_depth=2,top_k=10,max_batch_tokens=2048,page_count=258,page_size=16,
            gpu_weight_budget_bytes=4<<30,pinned_budget_bytes=1<<30,requestwise_linear=True,phased_model=receipt)
        with patch("layer_streaming.backend_capability._sm_for_device",return_value=86), \
             patch("layer_streaming.engine.open_dense_streaming_resources",return_value=opened) as loader:
            with DenseRankStreamingEngine(cfg,self.directory,storage,rank,"cuda:0",object(),backend_plan=plan,**limits) as engine:
                same=loader.call_args.kwargs["backend_phase_plan"]
                self.assertIs(same,engine.backend_plan.linear)
                self.assertEqual(same.decode_widths,(1,2))
                self.assertEqual(same.decode_m_values,(1,))
                self.assertEqual(same.prefill_m_limit,2048)
                self.assertEqual(engine.backend_plan.device,"cuda:0")
                self.assertIs(engine.backend_plan.service,receipt._service)
            loader.reset_mock()
            wrong=resolve_backend_plan(cfg,"serve",device="cuda",phased=SERIAL,prefill=GATHER,decode=SERIAL,width=2).with_phased_service(default_paged_registry(),prefill=GATHER,decode=SERIAL)
            with self.assertRaisesRegex(ValueError,"different backend service plan"):
                DenseRankStreamingEngine(cfg,self.directory,storage,rank,"cuda:0",object(),backend_plan=wrong,**limits)
            loader.assert_not_called()

    def test_real_http_two_ids_one_model_step_with_device_and_weights_emulated(self):
        # One real CLI/server/registry/binder/scheduler, KV page pool, work-item
        # mapper and dense serial composer. CUDA math and weights are doubles.
        registry = default_paged_registry()
        registered = registry.get(SERIAL)
        registry.register(replace(registered, kv_kernel_backend=TorchPagedKVKernelBackend()), replace=True)
        trace, errors, work, outcomes = [], [], [], {}
        runtime = SimpleNamespace(device=torch.device("cuda:0"), max_work_item_requests=2,
                                  max_work_item_tokens=2048)
        def kv_factory(**kw):
            self.assertIs(kw["provider_registry"], registry)
            self.assertIs(kw["allow_reference"], False)
            with patch("layer_streaming.kv.runtime.validate_runtime_provider", return_value=registered.attention_backend):
                kv = PagedKVRuntime(**(kw | dict(device="cpu", layer_count=1)))
            kv.device = kw["device"]  # identity-only check at public construction
            return kv
        def engine(cfg, checkpoint, plan, rank, device, kv, **kw):
            numerics = kw["phased_model"].dense_numerics
            self.assertIs(numerics.executor_type, Qwen3DecodeExecutor)
            self.assertTrue(plan.vocab.stream_lm_head)
            ex = object.__new__(numerics.executor_type)
            ex.config, ex.kv_cache, ex.requestwise_linear, ex.top_k = cfg, kv, True, 10
            ex.vocab_runtime = SimpleNamespace(stream_lm_head=True, requestwise_projection=False)
            ex.resident = SimpleNamespace(device=device)
            ex.begin = lambda ids, *, position_ids, output_positions: SimpleNamespace(
                inputs=ids, positions=position_ids, output_positions=output_positions)
            ex.finish = lambda state:state
            def run(executor, state):
                states, sizes = executor.kv_cache.states, executor.kv_cache.query_lengths
                ids = tuple(r.request_id for r in states)
                positions = tuple(tuple(t.tolist()) for t in state.positions.flatten().split(sizes))
                phase = "prefill" if all(r.sequence_length==0 for r in states) else "decode"
                work.append((ids, sizes, positions))
                kv.append(states,0,bf(sum(sizes),8),bf(sum(sizes),8),sizes)
                attention = kv.attend(states,0,bf(sum(sizes),32),sizes,query_positions=positions,phase=phase)
                trace.append((ids, attention.provider_metrics))
                state.topk_values = torch.arange(10,0,-1.).expand(1,len(ids),10)
                state.topk_indices = torch.stack([torch.arange(11+i,21+i) for i in ids]).unsqueeze(0)
                return state
            runtime.run = run
            return SimpleNamespace(resident=ex.resident, executor=ex, local_plan=plan, runtime=runtime,
                                   timings_seconds=dict(arena_allocation=0,checkpoint_fill=0,resident_load=0),
                                   close=lambda:None)
        def started(server, service):
            self.assertEqual(service.max_pending_events,2)
            manager = service.scheduler.kv_runtime
            manager.device = runtime.device = torch.device("cpu")  # substitute CPU allocations during execution
            original = service.pump
            def pump():
                # Gate on real HTTP client credits, not a fabricated scheduled batch.
                if len(work)<3:
                    wait_for(lambda:len(service._consumer_demand)==2,"two HTTP clients credited")
                return original()
            self.stack.enter_context(patch.object(service, "pump", side_effect=pump))
            def exercise():
                try:
                    with closing(HTTPConnection("127.0.0.1",server.server_port,timeout=10)) as a, \
                         closing(HTTPConnection("127.0.0.1",server.server_port,timeout=10)) as b:
                        a.request("POST","/v1/generate",payload(1,15,3))
                        ra=a.getresponse()
                        b.request("POST","/v1/generate",payload(2,16,4))
                        rb=b.getresponse()
                        for rid,resp in ((1,ra),(2,rb)):
                            self.assertEqual(resp.status,200)
                            outcomes[rid]=resp.read().decode()
                    wait_for(lambda:zero(manager),"all requests and pages retired")
                    self.assertFalse(service.cleanup_errors)
                except BaseException as e:
                    errors.append(e)
                finally:
                    server.shutdown()
            self.worker=Thread(target=exercise,daemon=True); self.worker.start()
        with self.stack as st:
            st.enter_context(patch.dict(os.environ, {}, clear=False))
            os.environ.pop("WORLD_SIZE", None)
            for target, value in (
                ("layer_streaming.attention.paged.default_paged_registry",registry),
                ("tools.serve_gloo_pp_cpu.require_visible_cuda",None),
                ("torch.cuda.set_device",None),("torch.cuda.mem_get_info",(64<<30,64<<30)),
                ("torch.cuda.synchronize",None),("torch.cuda.empty_cache",None),
                ("tools.serve_gloo_pp_cpu.AutoTokenizer.from_pretrained",None),
                ("tools.serve_gloo_pp_cpu.collect_stop_token_ids",()),
                ("layer_streaming.attention.paged.dispatcher.detected_architecture","sm86"),
                ("torch.cuda.get_device_capability",(8,6)),
                ("layer_streaming.attention.paged.native_flash_sdpa.NativeFlashSDPADecodeBackend.admit_stream",None),
                ("layer_streaming.attention.paged.native_flash_sdpa.native_flash_op",lambda q,*a,**kw:(q.clone(),)),
            ): st.enter_context(patch(target,return_value=value))
            st.enter_context(patch("layer_streaming.attention.paged.reference.F.scaled_dot_product_attention",
                                   side_effect=lambda q,*a,**kw:torch.zeros_like(q)))
            st.enter_context(patch.object(cli,"PagedKVRuntime",side_effect=kv_factory))
            st.enter_context(patch.object(cli,"DenseRankStreamingEngine",side_effect=engine))
            with redirect_stdout(StringIO()):
                cli.main(self.args,on_listening=started)
            self.worker.join(10)
            self.assertFalse(self.worker.is_alive())
            if errors: raise errors[0]
        self.assertEqual(work[:3],[((1,),(15,),(tuple(range(15)),)),
                                   ((2,),(16,),(tuple(range(16)),)), ((1,2),(1,1),((15,),(16,)))])
        pair=trace[2][1]
        self.assertEqual((pair["provider"],pair["actual_attention_provider"],pair["attention_operator_calls"]),
                         (SERIAL,"native_flash_sdpa_decode_2k",2))
        self.assertEqual((outcomes[1].count("event: token"),outcomes[2].count("event: token")),(3,4))
        for rid in (1,2):
            self.assertIn('"token_id":'+str(11+rid),outcomes[rid])
            self.assertIn('"finish_reason":"length"',outcomes[rid])
