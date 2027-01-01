"""Offline generation semantics with actual local BF16 weights."""
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import asdict, replace
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import GenerationConfig, PreTrainedTokenizerFast

from layer_streaming.chat import SamplingConfig, collect_stop_token_ids
from layer_streaming.cli import main
from layer_streaming.entry_manifest import checkpoint_digest, load_manifest, serve_manifest
from tests.entry_manifest_fixture import fixture, hf_ids


class GenerationPolicy(unittest.TestCase):
    def test_special_marker_must_not_resolve_to_unknown(self):
        from layer_streaming.generation_session import GenerationSession
        from tests.test_generation_session import FakeExecutor, FakeModelRuntime

        for vocab in (7, 48):
            config = SimpleNamespace(model_type="llama", vocab_size=vocab)
            marker = "<|eot_id|>"
            tok = SimpleNamespace(eos_token_id=None, all_special_ids=[0,5],
                                  all_special_tokens=[], unk_token_id=0)
            for special, value, expected in ((False,5,"length"),(True,0,"length"),(True,5,"eos_token")):
                tok.all_special_tokens = [marker] if special else []
                tok.convert_tokens_to_ids = lambda _: value
                stops = collect_stop_token_ids(config, tok)
                with GenerationSession(FakeExecutor(tokens=(value,)), FakeModelRuntime(),
                                       eos_token_ids=stops) as session:
                    chunks = list(session.stream([1], max_new_tokens=1))
                    self.assertEqual(chunks[0].finish_reason, expected)

    def test_strict_eos_before_admission_and_prefill(self):
        from layer_streaming import ContinuousBatchScheduler, GenerationSession
        from layer_streaming.service import StreamingBatchService
        from tests.test_batch_scheduler import FakeKVRuntime
        from tests.test_generation_session import FakeExecutor, FakeModelRuntime

        executor = FakeExecutor()
        executor.config = SimpleNamespace(vocab_size=48)
        executor.top_k = 2
        runtime = FakeModelRuntime()
        runtime.device = torch.device("cpu")
        kv = FakeKVRuntime(pages=64)
        scheduler = ContinuousBatchScheduler(kv, executor, runtime)
        service = StreamingBatchService(scheduler, default_eos_token_ids=[47,5])
        self.addCleanup(service.close)
        for bad in ([47.25],[-0.25],[True],["5"],[-1],[48],[1,True],[5,47.25]):
            for path, reject in (
                ("batch", lambda: scheduler.submit(1,[1],eos_token_ids=bad)),
                ("service", lambda: service.submit(1,[1],eos_token_ids=bad)),
                ("json", lambda: service.submit_body(dict(prompt_tokens=[1],eos_token_ids=bad),0)),
                ("session", lambda: GenerationSession(executor,runtime,eos_token_ids=bad)),
                ("stop", lambda: GenerationSession(executor,runtime,stop_token_ids=bad)),
            ):
                with self.subTest(path=path, bad=bad), self.assertRaisesRegex(ValueError,"eos|stop|vocabulary"):
                    reject()
        self.assertFalse(scheduler.requests or scheduler.queued or service.streams or kv.released)
        self.assertIsNone(service.last_request_id)
        req = service.submit(1,[1],eos_token_ids=[0,47,47])
        self.assertEqual(req.eos_token_ids, {0,47})
        service.release_stream(1)
        with GenerationSession(executor,runtime,eos_token_ids=[5,47]) as session:
            with self.assertRaisesRegex(ValueError,"stop|vocabulary"):
                list(session.stream([1],stop_token_ids=[5,-0.25]))
            self.assertEqual(runtime.run_calls, 0)
            self.assertEqual(list(session.stream([1]))[0].finish_reason, "eos_token")

    def test_omitted_sampling_binds_to_destination_without_clipping_explicit_values(self):
        from layer_streaming import ContinuousBatchScheduler, GenerationSession
        from layer_streaming.service import StreamingBatchService
        from tests.test_batch_scheduler import FakeKVRuntime
        from tests.test_generation_session import FakeExecutor, FakeModelRuntime

        for vocab in (7,9,10):
            for cap in (1,4,13):
                with self.subTest(vocab=vocab,cap=cap):
                    executor = FakeExecutor()
                    executor.config = SimpleNamespace(vocab_size=vocab)
                    executor.top_k = cap
                    runtime = FakeModelRuntime()
                    runtime.device = torch.device("cpu")
                    scheduler = ContinuousBatchScheduler(FakeKVRuntime(pages=64),executor,runtime)
                    service = StreamingBatchService(scheduler)
                    self.addCleanup(service.close)
                    limit = min(vocab,cap)
                    omitted = SamplingConfig(max_new_tokens=1)
                    self.assertNotIn("top_k",omitted.as_dict())
                    self.assertEqual(replace(omitted,top_k=10).as_dict()["top_k"],10)
                    self.assertEqual(SamplingConfig.for_executor(executor,**asdict(omitted)).top_k,limit)
                    req = service.submit(None,[1],sampling=omitted)
                    self.assertEqual(req.sampling.top_k,limit)
                    service.release_stream(req.request_id)
                    with GenerationSession(executor,runtime,omitted) as session:
                        self.assertEqual(session.generation_config.top_k,limit)
                    for k in (1,limit):
                        req = service.submit_body(dict(prompt_tokens=[1],sampling=dict(top_k=k)),0)
                        self.assertEqual(req.sampling.top_k,k)
                        service.release_stream(req.request_id)
                    for k in (limit+1, max(limit+1,10)):
                        with self.assertRaisesRegex(ValueError,"top_k"):
                            service.submit(None,[1],sampling=SamplingConfig(top_k=k))
                    self.assertFalse(scheduler.requests or scheduler.queued or service.streams)

    def test_only_declared_special_tokens_of_registered_family_are_stops(self):
        marker = "<|eot_id|>"
        cfg = SimpleNamespace(model_type="llama", vocab_size=7)
        tok = SimpleNamespace(eos_token_id=4, unk_token_id=0, all_special_tokens=[marker],
                              all_special_ids=[6], convert_tokens_to_ids=lambda _: 6)
        self.assertEqual(collect_stop_token_ids(cfg,tok), {4,6})
        other = SimpleNamespace(model_type="qwen3", vocab_size=7)
        self.assertEqual(collect_stop_token_ids(other,tok), {4})
        tok.all_special_tokens = []
        self.assertEqual(collect_stop_token_ids(cfg,tok), {4})
        tok.eos_token_id = None
        self.assertEqual(collect_stop_token_ids(cfg,tok), set())

    def test_explicit_checkpoint_values_and_no_implicit_config_default(self):
        config = SimpleNamespace(model_type="llama", vocab_size=8, eos_token_id=2)
        tok = SimpleNamespace(eos_token_id=4, all_special_tokens=[])
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            def resolved():
                return collect_stop_token_ids(config,tok,checkpoint=root)
            raw = root/"config.json"
            gen = root/"generation_config.json"
            raw.write_text("{}")
            self.assertEqual(resolved(), {4})
            tok.eos_token_id = None
            self.assertEqual(resolved(), set())
            tok.eos_token_id = 4
            raw.write_text('{"eos_token_id": [1,3,1]}')
            gen.write_text('{"max_length": 45}')
            self.assertEqual(resolved(), {1,3})
            for value,expected in ((0,{0}),([0,5,5],{0,5}),([],set()),(None,set())):
                gen.write_text(json.dumps(dict(eos_token_id=value)))
                self.assertEqual(resolved(), expected)
            for bad in ("[]", "not JSON", '{"eos_token_id":1,"eos_token_id":2}',
                        *[json.dumps(dict(eos_token_id=x)) for x in (True,-1,8,"3",1.5,[1,False],[1,None])]):
                gen.write_text(bad)
                with self.subTest(bad=bad), self.assertRaisesRegex(ValueError,"generation_config"):
                    resolved()
            gen.write_text("{}")
            raw.write_text('{"eos_token_id":"3"}')
            with self.assertRaisesRegex(ValueError,"config.json"):
                resolved()

    def test_omitted_top_k_is_bounded_but_explicit_top_k_is_never_clipped(self):
        for cap,expected in ((1,1),(4,4),(12,10)):
            executor = SimpleNamespace(top_k=cap, config=SimpleNamespace(vocab_size=16))
            self.assertEqual(SamplingConfig.for_executor(executor,max_new_tokens=1).top_k,expected)
            self.assertEqual(SamplingConfig.for_executor(executor,top_k=cap).top_k,cap)
            for invalid in (cap+1,0,True,None,1.5):
                with self.assertRaisesRegex(ValueError,rf"top_k.*\[1, {cap}\]"):
                    SamplingConfig.for_executor(executor,top_k=invalid)

    def test_single_request_stream_bounds_and_mutable_settings(self):
        from layer_streaming.generation_session import GenerationSession
        from tests.test_generation_session import FakeExecutor, FakeModelRuntime

        executor = FakeExecutor(tokens=(5,6,8))
        executor.top_k = 2
        runtime = FakeModelRuntime()
        with self.assertRaisesRegex(ValueError, r"top_k.*\[1, 2\]"):
            GenerationSession(executor, runtime, SamplingConfig(top_k=3))
        self.assertEqual(runtime.run_calls, 0)
        with GenerationSession(executor, runtime, eos_token_ids=[6,7]) as session:
            self.assertEqual(session.generation_config.top_k, 2)
            chunks = list(session.stream(torch.tensor([[1]])))
            self.assertEqual([chunk.token_id for chunk in chunks], [5,6])
            self.assertEqual(chunks[-1].finish_reason, "eos_token")
            session.reset()
            chunks = list(session.stream(torch.tensor([[1]]), max_new_tokens=1))
            self.assertEqual(chunks[-1].finish_reason, "length")
            session.reset()
            session.generation_config.top_k = 3
            with self.assertRaisesRegex(ValueError, r"top_k.*\[1, 2\]"):
                list(session.stream(torch.tensor([[1]])))
            self.assertIsNone(session.model_state)
        self.assertEqual(executor.kv_cache.close_calls, 1)


class TinyFixture:
    prompt = [1,3,6]

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.model, self.path = fixture(self.root)
        self.ckpt = self.root/"tiny"
        self.greedy = hf_ids(self.model,self.prompt,3)
        self.eos = self.model.config.eos_token_id
        self.assertNotIn(self.eos, self.greedy)
        self.extra = self.greedy[0]

    def manifest(self):
        data = json.loads(self.path.read_text())
        self.path.write_text(json.dumps(dict(data, checkpoint_sha256=checkpoint_digest(self.ckpt))))
        return load_manifest(self.path)

    def multi(self):
        cfg = self.model.generation_config
        cfg.eos_token_id = [self.eos,self.extra]
        cfg.save_pretrained(self.ckpt)
        return self.manifest()

    def request(self, **fields):
        return dict(prompt_tokens=self.prompt, **fields)

    def clean(self, svc):
        self.assertFalse(svc.scheduler.requests or svc.streams or svc.cleanup_errors)
        stats = svc.scheduler.kv_runtime.profile_stats()
        self.assertEqual((stats["active_requests"],stats["kv_pool_allocated_pages"]), (0,0))


class TinyGeneration(TinyFixture, unittest.TestCase):
    def test_legacy_serve_top_k_deferred_until_vocab_is_known(self):
        from safetensors.torch import save_file
        from tools.run_llama31 import main as run
        from tools.serve_gloo_pp_cpu import main as serve
        config = self.ckpt/"config.json"
        for vocab in (7,9,10):
            data = json.loads(config.read_text())
            config.write_text(json.dumps(dict(data, vocab_size=vocab, eos_token_id=vocab-1)))
            weights = self.model.state_dict()
            for name in ("model.embed_tokens.weight","lm_head.weight"):
                weights[name] = weights[name][:vocab].clone()
            save_file(weights, self.ckpt/"model.safetensors",metadata={"format":"pt"})
            tok = PreTrainedTokenizerFast(
                tokenizer_object=Tokenizer(WordLevel(vocab={str(i):i for i in range(vocab)},unk_token="0")),
                pad_token="0",bos_token="1",eos_token=str(vocab-1),unk_token="0")
            tok.save_pretrained(self.ckpt)
            argv = ["--mode","single","--device","cpu","--checkpoint",str(self.ckpt),"--plan-only"]
            cli = ["run","--device","cpu","--checkpoint",str(self.ckpt),"--prompt","3","--max-new-tokens","1"]
            for suffix,expected in (([],vocab),(["--top-k","4"],4)):
                text = StringIO()
                with redirect_stdout(text):
                    serve(argv+suffix)
                self.assertEqual(json.loads(text.getvalue())["scheduler"]["top_k"],expected)
                text = StringIO()
                with patch("sys.argv",cli+suffix), redirect_stdout(text):
                    run()
                self.assertEqual(len(json.loads(text.getvalue())["topk_per_step"][0]["indices"]),expected)
            errors = StringIO()
            with redirect_stderr(errors), self.assertRaises(SystemExit):
                serve(argv+["--top-k",str(vocab+1)])
            self.assertIn("top_k",errors.getvalue())
            with patch("sys.argv",cli+["--top-k",str(vocab+1)]), self.assertRaisesRegex(SystemExit,"top_k"):
                run()

    def test_same_type_executor_copy_rejected_before_submit_and_restoration_works(self):
        from copy import copy

        def run(service, identity):
            body = self.request(sampling={"max_new_tokens":3},eos_token_ids=[])
            with patch.object(service.scheduler, "executor", copy(service.scheduler.executor)):
                with self.assertRaisesRegex(ValueError,"executor"):
                    service.submit_body(body,0.)
                self.clean(service)
            request = service.submit_body(body,0.)
            self.assertEqual(service.collect(request.request_id)["token_ids"], self.greedy)
            self.clean(service)
        serve_manifest(self.manifest(),on_ready=run)

    def test_active_binding_drift_releases_real_kv_before_publication(self):
        from copy import copy

        def run(service, identity):
            scheduler = service.scheduler
            executor = scheduler.executor
            config = SamplingConfig(top_k=1, max_new_tokens=3)
            # One live Decode owner, then another request queued behind it.
            first = scheduler.submit(41, self.prompt, config)
            self.assertEqual(scheduler.step(), {41:self.greedy[0]})
            self.assertGreater(scheduler.kv_runtime.page_pool.allocated_pages, 0)
            second = scheduler.submit(42, self.prompt, config)
            with patch.object(scheduler, "executor", copy(executor)):
                with self.assertRaisesRegex(ValueError, "executor"):
                    scheduler.step()
            self.assertEqual(first.generated, self.greedy[:1])
            self.assertEqual(second.generated, [])
            for item in (first,second):
                self.assertEqual(scheduler.retire(item.request_id), "cancelled")
            self.clean(service)

            # A callback that changes capacity in finish must not publish a row.
            req = scheduler.submit(43, self.prompt, config)
            def mutate(_):
                executor.top_k = 2
            with patch.object(executor, "logits_observer", mutate), patch.object(executor, "top_k", 1):
                with self.assertRaisesRegex(ValueError, "top_k"):
                    scheduler.step()
            self.assertFalse(req.generated)
            self.assertEqual(scheduler.retire(43), "cancelled")
            self.clean(service)
            restored = service.submit_body(self.request(sampling={"max_new_tokens":3},eos_token_ids=[]),0.)
            self.assertEqual(service.collect(restored.request_id)["token_ids"], self.greedy)
            self.clean(service)
        serve_manifest(self.manifest(),on_ready=run)

    def test_hf_multi_eos_and_explicit_overrides(self):
        before = load_manifest(self.path)
        manifest = self.multi()
        with self.assertRaisesRegex(ValueError,"changed"):
            before.verify()
        cfg = GenerationConfig.from_pretrained(self.ckpt,local_files_only=True)
        ids = torch.tensor([self.prompt])
        expected = self.model.generate(input_ids=ids,attention_mask=torch.ones_like(ids),
            generation_config=cfg,do_sample=False,max_new_tokens=3)[0,len(self.prompt):].tolist()
        self.assertEqual(expected,[self.extra])

        def run(svc, identity):
            self.assertEqual(svc.default_eos_token_ids, set(cfg.eos_token_id))
            for opts in ({}, {"sampling":{}}, {"sampling":{"max_new_tokens":3}}):
                req = svc.submit_body(self.request(**opts),0.)
                self.assertEqual(req.sampling.top_k,1)
                result = svc.collect(req.request_id)
                self.assertEqual((result["token_ids"],result["finish_reason"]), (expected,"eos"))
                self.clean(svc)
            for stops in ([], [self.eos]):
                req = svc.submit_body(self.request(sampling={"max_new_tokens":3},eos_token_ids=stops),0.)
                result = svc.collect(req.request_id)
                self.assertEqual((result["token_ids"],result["finish_reason"]), (self.greedy,"length"))
                self.clean(svc)
            for bad in (dict(sampling={"top_k":2}),dict(eos_token_ids=[True]),
                        dict(eos_token_ids=[self.model.config.vocab_size]),dict(eos_token_ids=None)):
                with self.assertRaises(ValueError):
                    svc.submit_body(self.request(**bad),0.)
                self.clean(svc)
            req = svc.submit(None,self.prompt)
            self.assertEqual(svc.collect(req.request_id)["token_ids"],expected)
            self.clean(svc)
        serve_manifest(manifest,on_ready=run)

    def test_literal_word_does_not_terminate_even_without_a_configured_eos(self):
        raw = self.ckpt/"config.json"
        config = json.loads(raw.read_text())
        config.pop("eos_token_id",None)
        raw.write_text(json.dumps(config))
        vocab = {str(i) if i!=self.extra else "<|eot_id|>":i for i in range(config["vocab_size"])}
        tok = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(WordLevel(vocab=vocab,unk_token="0")),
                                       pad_token="0",bos_token="1",unk_token="0")
        self.assertNotIn("<|eot_id|>",tok.all_special_tokens)
        tok.save_pretrained(self.ckpt)

        def run(svc, identity):
            self.assertFalse(svc.default_eos_token_ids)
            self.assertEqual(svc.tokenizer.convert_tokens_to_ids("<|eot_id|>"),self.extra)
            req = svc.submit_body(self.request(sampling={"max_new_tokens":3}),0.)
            out = svc.collect(req.request_id)
            self.assertEqual((out["token_ids"],out["finish_reason"]), (self.greedy,"length"))
            self.clean(svc)
        serve_manifest(self.manifest(),on_ready=run)

    def test_cli_defaults_length_and_explicit_out_of_range(self):
        self.multi()
        source = self.root/"inputs.json"
        output = self.root/"output.json"
        argv = ["run","--execution-manifest",str(self.path),"--requests",str(source),"--output",str(output)]
        source.write_text(json.dumps([self.request(sampling={"top_k":2})]))
        errors = StringIO()
        with redirect_stderr(errors):
            self.assertEqual(main(argv),2)
        self.assertIn("[1, 1]",errors.getvalue())
        self.assertFalse(output.exists())
        source.write_text(json.dumps([self.request(),self.request(sampling={"max_new_tokens":3}),
            self.request(sampling={"max_new_tokens":3},eos_token_ids=[])]))
        self.assertEqual(main(argv),0)
        rows = json.loads(output.read_text())["results"]
        self.assertEqual([(row["token_ids"],row["finish_reason"]) for row in rows],
                         [([self.extra],"eos"),([self.extra],"eos"),(self.greedy,"length")])

    def test_cancel_after_real_prefill_releases_pages(self):
        def run(svc, identity):
            req = svc.submit_body(self.request(sampling={"max_new_tokens":3},eos_token_ids=[]),0.)
            svc.pump()
            self.assertEqual(req.generated,[self.extra])
            self.assertGreater(svc.scheduler.kv_runtime.page_pool.allocated_pages,0)
            svc.cancel(req.request_id)
            events = list(svc.events(req.request_id))
            self.assertEqual([k for k,v in events],["token","done"])
            self.assertEqual(events[-1][1]["status"],"cancelled")
            self.clean(svc)
        serve_manifest(self.multi(),on_ready=run)
