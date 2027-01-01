"""Cross-entry CPU controls with a separate local checkpoint and frozen prompt set."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import unittest
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from layer_streaming.adapter import LlamaModelAdapter, register_model_adapter, unregister_model_adapter
from layer_streaming.cli import main
from layer_streaming.entry_manifest import checkpoint_digest, load_manifest, serve_manifest
from layer_streaming.model_contracts import StandardAttentionLayer
from tests.entry_manifest_fixture import fixture, hf_ids
from tools import entry_probe, serve_native_varlen_research


FAMILY = "independent_standard_rotary"
ARCH = "IndependentRotaryLM"


class EntryPlanning(unittest.TestCase):
    def test_cpu_manifest_enforces_aggregate_budget_and_context_during_refill(self):
        from tools.release_d2_capture import run_scheduler
        from tools.release_d2_evidence import validate_runs
        from layer_streaming.entry_manifest import SDPA
        with TemporaryDirectory() as folder:
            model, path = fixture(folder)
            doc = json.loads(path.read_bytes())
            provider = "legacy_gather_sdpa_reference"
            doc["cpu_attention"] = provider
            doc["limits"].update(max_active=6, max_batch_size=4, max_context_tokens=60,
                                 max_work_item_tokens=24, prefill_chunk_tokens=15, page_count=64)
            requests = [dict(id=str(i), prompt_ids=list(range(1, n+1)), forced_ids=[5]*12)
                        for i,n in enumerate((31,16,5,9,17,15,33,2))]
            requests[0]["cancel_tick"] = 2
            requests[-1]["admit_tick"] = 3
            case = dict(schema="cascade.d2.case.v1", case_id="mixed", panel="boundary",
                        requests=requests, limits=dict(max_active=6, max_batch_requests=4,
                        max_batch_tokens=24, max_context_tokens=60, prefill_chunk_tokens=15,
                        page_size=16, page_count=64), assertions=dict(require_live_join=True,
                        require_post_cancel=True, required_widths=[4]))

            def check(service, identity):
                self.assertEqual(identity["effective_limits"]["max_work_item_tokens"], 24)
                self.assertEqual(identity["effective_limits"]["max_context_tokens"], 60)
                self.assertEqual(set(identity["phase_providers"].values()), {provider})
                cap = run_scheduler(service.scheduler,case,"teacher")
                validate_runs(case,cap,"teacher")
                self.assertEqual(max(sum(map(len,c["ids"])) for c in cap["calls"]), 24)
                self.assertEqual(cap["kv_allocated_at_end"],0)

            path.write_text(json.dumps(doc))
            serve_manifest(load_manifest(path), on_ready=check)
            for key in ("max_work_item_tokens","max_context_tokens"):
                for invalid in (0, False, 1.5, "24"):
                    path.write_text(json.dumps(dict(doc, limits={**doc["limits"], key:invalid})))
                    with self.assertRaisesRegex(ValueError, "integer execution limit"):
                        load_manifest(path)
            del doc["cpu_attention"]
            path.write_text(json.dumps(dict(doc, profile=SDPA)))
            with self.assertRaisesRegex(ValueError, "unknown execution limits"):
                load_manifest(path)

    def test_live_join_needs_a_distinct_older_decode_in_the_same_call(self):
        from tools.release_d2_capture import run_scheduler
        from tools.release_d2_evidence import validate_runs

        with TemporaryDirectory() as folder:
            _, path = fixture(folder)
            doc = json.loads(path.read_bytes())
            doc["cpu_attention"] = "legacy_gather_sdpa_reference"
            doc["limits"].update(prefill_chunk_tokens=1, max_active=2, max_batch_size=2,
                                 max_work_item_tokens=2, max_context_tokens=32, page_count=64)
            path.write_text(json.dumps(doc))

            def check(service, identity):
                for arm in ("teacher", "free"):
                    for size in (1, 3, 4):
                        with self.subTest(arm=arm, size=size):
                            case = dict(schema="cascade.d2.case.v1", case_id="join", panel="boundary",
                                        limits=dict(max_active=2, max_batch_requests=2, max_batch_tokens=2,
                                                    max_context_tokens=32, page_size=16, page_count=64,
                                                    prefill_chunk_tokens=1),
                                        requests=[dict(id="early", prompt_ids=[3, 4, 5, 6][:size],
                                                       forced_ids=[7] if size > 1 else [7, 8, 9, 10]),
                                                  dict(id="late", prompt_ids=[11], forced_ids=[12, 13],
                                                       admit_tick=1)], assertions=dict(require_live_join=True))
                            cap = run_scheduler(service.scheduler, case, arm)
                            self.assertFalse(cap["kv_allocated_at_end"])
                            decode = [r["owners"] for r in cap["calls"] if r["phase"] == "decode"]
                            if size == 1:
                                self.assertIn("require_live_join", validate_runs(case, cap, arm)["flags"])
                            else:
                                if size == 4:
                                    self.assertEqual(decode[0], ["late"])
                                    self.assertEqual(set(decode[1]), {"early", "late"})
                                with self.assertRaisesRegex(ValueError, "require_live_join"):
                                    validate_runs(case, cap, arm)
            serve_manifest(load_manifest(path), on_ready=check)

    def test_d2_plan_checks_the_actual_service_arguments_and_host_budget(self):
        from layer_streaming.entry_manifest import SDPA
        from tests.test_release_d2 import case
        from tools import qualify_release_d2 as d2
        from tools.practical_score import check_planned_arguments
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            _,path = fixture(root,shape=(256,8,4))
            panel = case()
            (root/"case.json").write_text(json.dumps(panel))
            limits = panel["limits"]
            cfg = json.loads(path.read_bytes())
            cfg.update(profile=SDPA, native=dict(sm="sm86",workspace_mib=32,
                       max_context=limits["max_context_tokens"],prefill_batch_tokens=limits["max_batch_tokens"]),
                       limits=dict(page_count=limits["page_count"],page_size=limits["page_size"],
                       max_batch_size=limits["max_batch_requests"],max_active=limits["max_active"],
                       prefill_chunk_tokens=limits["prefill_chunk_tokens"],max_queued=11,
                       pinned_budget_mib=128,safety_margin_mib=1152,host_budget_mib=128,
                       gpu_weight_budget_mib=512,slots=3,prefetch_depth=1,vocab_chunk_mib=4),
                       checkpoint=str(root/"tiny"))
            path.write_text(json.dumps(cfg))
            argv = ["plan","--case",str(root/"case.json"),"--entry-manifest",str(path),
                    "--checkpoint",cfg["checkpoint"],"--sm","sm86","--workspace-mib","32",
                    "--gpu-weight-mib","512","--output"]
            self.assertEqual(d2.main([*argv,str(root/"good")]),0)
            evidence = json.loads((root/"good"/"receipt.json").read_bytes())
            self.assertEqual(evidence["scope"],"PLAN_ONLY_GPU_NOT_RUN")
            plan = json.loads((root/"good"/"plan.json").read_bytes())
            self.assertEqual((plan["scheduler"]["top_k"],plan["scheduler"]["max_queued"]),(1,11))
            self.assertEqual((plan["slots"],plan["prefetch_depth"],plan["safety_margin_mib"]),(3,1,1152))
            m = load_manifest(path)
            with patch.object(serve_native_varlen_research,"main") as target:
                serve_manifest(m)
            args = target.call_args.args[0]
            self.assertEqual(args,evidence["argv"])
            for key,value in m.limits:
                self.assertEqual(args[args.index("--"+key.replace("_","-"))+1],str(value))
            actual = dict(configured_limits=dict(m.limits))
            check_planned_arguments(dict(args=args),cfg,actual)
            with self.assertRaisesRegex(ValueError,"planning"):
                check_planned_arguments(dict(args=args[:-2]),cfg,actual)
            invalid = dict(cfg["limits"],vocab_chunk_mib=8)
            path.write_text(json.dumps(dict(cfg,limits=invalid)))
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                d2.main([*argv,str(root/"bad-vocab-chunk")])
            self.assertFalse((root/"bad-vocab-chunk"/"receipt.json").exists())
            cfg["limits"]["host_budget_mib"] = 1
            path.write_text(json.dumps(cfg))
            with self.assertRaisesRegex(ValueError,"exceed host budget"):
                d2.main([*argv,str(root/"small")])
            self.assertFalse((root/"small"/"receipt.json").exists())


class NaturalFixture:
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.model, self.path = fixture(self.root, shape=(120, 6, 2), seed=9081)
        self.cp = self.root / "tiny"
        # A random untrained head can get stuck on a single token. Give the
        # whole vocabulary a cyclic output embedding before defining prompts.
        # Retain the randomly initialized attention, MLP and norm weights.
        with torch.no_grad():
            embedding = self.model.get_input_embeddings().weight
            self.model.get_output_embeddings().weight.copy_(embedding.roll(1, 0))
            embedding.mul_(8)
        save_file(self.model.state_dict(), self.cp / "model.safetensors", metadata={"format": "pt"})
        register_model_adapter(FAMILY, LlamaModelAdapter, architectures=(ARCH,),
                               layer_semantics=StandardAttentionLayer("dense", "none"))
        self.addCleanup(unregister_model_adapter, FAMILY)
        config = json.loads((self.cp / "config.json").read_text())
        config.update(model_type=FAMILY, architectures=[ARCH])
        (self.cp / "config.json").write_text(json.dumps(config))

        anchor = [5, 9, 8, 11, 14]
        greedy = hf_ids(self.model, anchor, 4)
        # Exercise a real Decode stop, independent of the generated token IDs.
        self.assertNotEqual(greedy[0], greedy[1], "tiny control requires distinct Prefill and Decode IDs")
        stop = greedy[1]
        other = next(t for t in range(config["vocab_size"]) if t not in greedy)
        self.eos = [other, stop]
        self.model.generation_config.eos_token_id = self.eos
        self.model.generation_config.save_pretrained(self.cp)
        self.manifest = json.loads(self.path.read_text())
        self.manifest["checkpoint_sha256"] = checkpoint_digest(self.cp)
        self.manifest["limits"].update(max_active=2, max_batch_size=2)
        self.path.write_text(json.dumps(self.manifest))

        self.requests = [
            dict(prompt_tokens=anchor, sampling=dict(max_new_tokens=4), eos_token_ids=[]),
            dict(prompt_tokens=anchor, sampling=dict(max_new_tokens=4)),
            dict(prompt_tokens=list(range(14, 31)), sampling=dict(max_new_tokens=4)),
            dict(prompt_tokens=anchor, sampling=dict(max_new_tokens=1), eos_token_ids=[other, greedy[0]]),
        ]

    def reference(self):
        rows = []
        for body in self.requests:
            prompt = body["prompt_tokens"]
            limit = body["sampling"]["max_new_tokens"]
            eos = body.get("eos_token_ids", self.eos)
            if eos:
                ids = torch.tensor([prompt])
                options = {"eos_token_id": eos} if "eos_token_ids" in body else {}
                output = self.model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                                             do_sample=False, max_new_tokens=limit, **options)
                tokens = output[0, len(prompt):].tolist()
            else:
                tokens = hf_ids(self.model, prompt, limit)
            rows.append(dict(token_ids=tokens, eos_token_ids=eos,
                             finish_reason="eos" if tokens[-1] in eos else "length"))
        return dict(schema="cascade.natural.v1", checkpoint_sha256=self.manifest["checkpoint_sha256"],
                    requests=self.requests, rows=rows)

    def cli(self, command):
        workload, output = self.root / "requests.json", self.root / (command + ".json")
        workload.write_text(json.dumps(self.requests))
        self.assertEqual(main([command, "--execution-manifest", str(self.path),
                               "--requests", str(workload), "--output", str(output)]), 0)
        return json.loads(output.read_text())

    def clean(self, service):
        with service.lock:
            self.assertFalse(service.streams or service.scheduler.requests or service.cleanup_errors)
            self.assertFalse(service.scheduler.queued or service.scheduler.active)
            self.assertEqual(service.scheduler.kv_runtime.page_pool.allocated_pages, 0)
            self.assertFalse(service.scheduler.kv_runtime.request_table)


class CrossEntry(NaturalFixture, unittest.TestCase):
    def test_natural_decode_and_queued_refill_after_cancel(self):
        expected = self.reference()["rows"]
        self.assertGreater(len(expected[1]["token_ids"]), 1)
        self.assertEqual(expected[1]["finish_reason"], "eos")
        cli, bench = self.cli("run"), self.cli("benchmark")
        self.assertEqual(cli["identity"], bench["identity"])
        self.assertEqual(cli["identity"]["model_type"], FAMILY)
        for result in (cli, bench):
            self.assertEqual([(r["token_ids"], r["finish_reason"]) for r in result["results"]],
                             [(r["token_ids"], r["finish_reason"]) for r in expected])

        def run(service, identity):
            self.assertEqual(identity, cli["identity"])
            first, second, queued = [service.submit_body(body, perf_counter()) for body in self.requests[:3]]
            service.pump()
            self.assertEqual((first.status, second.status, queued.status), ("active", "active", "queued"))
            self.assertEqual(first.generated, second.generated)
            self.assertEqual(len(first.generated), 1)
            service.cancel(first.request_id)
            service.pump()
            self.assertEqual(queued.status, "active")
            cancelled = service.collect(first.request_id)
            self.assertEqual((cancelled["status"], cancelled["token_ids"]),
                             ("cancelled", expected[0]["token_ids"][:1]))
            for i, req in enumerate((second, queued), 1):
                result = service.collect(req.request_id)
                self.assertEqual((result["token_ids"], result["finish_reason"]),
                                 (expected[i]["token_ids"], expected[i]["finish_reason"]))
            self.clean(service)
        serve_manifest(load_manifest(self.path), on_ready=run)

    def test_external_non_aligned_heads_resolve_only_selected_operator(self):
        args = ["--research-sm", "sm86", "--research-max-context", "64",
                "--research-max-requests", "4", "--research-workspace-mib", "2",
                "--research-prefill-batch-tokens", "16", "--", "--checkpoint", str(self.cp),
                "--max-active", "4", "--max-batch-size", "4", "--prefill-chunk-tokens", "8",
                "--page-count", "48", "--plan-only"]
        with (patch("tools.serve_gloo_pp_cpu.load_rank_host_arena", side_effect=AssertionError("loaded")),
              patch("tools.serve_gloo_pp_cpu.require_visible_cuda", side_effect=AssertionError("probed"))):
            with redirect_stdout(StringIO()) as out:
                serve_native_varlen_research.main(["--gather-sdpa", *args])
            plan = json.loads(out.getvalue())
            self.assertEqual(plan["model_compatibility"]["geometry"]["head_dim"], 20)
            route = plan["native_phased_decode"]
            self.assertEqual(route["model_type"], FAMILY)
            self.assertFalse(route["fallback"] or route["execution"]["measured"])
            decode = route["execution"]["decode"]
            self.assertEqual((decode["operator_width_at_max"], decode["operator_calls_per_layer_at_max"]),
                             (1, 4))
            with redirect_stderr(StringIO()) as error, self.assertRaises(SystemExit):
                serve_native_varlen_research.main(args)
            self.assertIn("aligned head dimension", error.getvalue())


class DeliveryAccounting(unittest.TestCase):
    def test_reference_stops_and_cli_http_reason_are_independent_checks(self):
        req = [dict(prompt_tokens=[3], sampling=dict(max_new_tokens=3))]
        manifest = dict(checkpoint_sha256="a"*64)
        expected = dict(eos_token_ids=[2, 6], token_ids=[7, 6], finish_reason="eos")
        doc = dict(schema="cascade.natural.v1", requests=req, rows=[expected], **manifest)
        rows = entry_probe.natural_rows(doc, manifest, req, {2, 6}, 8)
        for changed in (dict(token_ids=[6, 7, 6]), dict(finish_reason="length"),
                        dict(eos_token_ids=[6]), dict(token_ids=[7, True])):
            with self.subTest(changed=changed), self.assertRaises(RuntimeError):
                entry_probe.natural_rows(dict(doc, rows=[dict(expected, **changed)]), manifest, req, {2, 6}, 8)
        for changed in (dict(checkpoint_sha256="b"*64), dict(requests=[dict(req[0], eos_token_ids=[])])):
            with self.assertRaises(RuntimeError):
                entry_probe.natural_rows(dict(doc, **changed), manifest, req, {2, 6}, 8)

        def compare(tokens, cli_reason, http_reason):
            cli = [dict(status="finished", token_ids=tokens, finish_reason=cli_reason)]
            http = dict(rows=[tokens], finish_reasons=[http_reason])
            return entry_probe.compare_deliveries(req, cli, http, [expected["token_ids"]], natural=rows, vocab=8)

        for args in (([7, 6], "eos", "length"), ([7, 6], "length", "length"),
                     ([7], "length", "length"), ([7, 6, 6], "eos", "eos")):
            with self.subTest(args=args), self.assertRaises(RuntimeError):
                compare(*args)
        fork = compare([7, 4, 3], "length", "length")
        self.assertTrue(fork["cli_http_equal"])
        self.assertFalse(fork["hf_equal"] or fork["hf_tokens_equal"] or fork["hf_reasons_equal"])
        correction = compare([7, 2], "eos", "eos")
        self.assertTrue(correction["hf_reasons_equal"])
        self.assertFalse(correction["hf_tokens_equal"] or correction["hf_equal"])

    def test_fixed_probe_still_requires_full_delivery_and_preserves_unscored_arm(self):
        req = [dict(sampling=dict(max_new_tokens=2), eos_token_ids=[])]
        cli = [dict(status="finished", token_ids=[1, 2], finish_reason="length")]
        http = dict(rows=[[1, 2]], finish_reasons=["length"])
        result = entry_probe.compare_deliveries(req, cli, http, None)
        self.assertIsNone(result["hf_equal"])
        self.assertFalse(result["natural"])
        with self.assertRaises(RuntimeError):
            entry_probe.compare_deliveries([dict(sampling=dict(max_new_tokens=3))], cli, http, [[1, 2]])
        with self.assertRaises(RuntimeError):
            entry_probe.compare_deliveries(req, [dict(cli[0], finish_reason="eos")],
                                           dict(http, finish_reasons=["eos"]), [[1, 2]])
