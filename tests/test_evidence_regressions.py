"""Offline numerical, planning and receipt regressions. No device operations."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tests.test_practical_score import fixture
from tests.test_service_quality import fork, result
from tools import practical_score
from tools.practical_bench import check_service_rows, validate_metrics
from tools.practical_campaign import score_status


class PhaseBudget(unittest.TestCase):
    def test_requestwise_16_by_128_combined_exact_and_short(self):
        from layer_streaming import ExecutionPolicy, LlamaModelAdapter
        from layer_streaming.attention.paged import native_varlen_research as native
        from layer_streaming.engine import plan_dense_rank_budget
        from layer_streaming.parallel_topology import plan_pipeline_ranks
        from tests.test_maturity_planning import grouped
        from tests.test_plan import tiny_config

        opts = dict(max_batch_requests=16, max_visible_length=128, geometry=(4, 2, 32),
                    max_prefill_tokens=8, max_prefill_batch_tokens=64, workspace_bytes=1 << 20)
        plan = grouped(**opts)
        with self.assertRaisesRegex(ValueError, "varlen"):
            grouped(provider=native.NAME, **opts)
        service = plan.resolve_service(plan.registry())
        execution = plan.execution
        self.assertFalse(execution.report()["measured"])
        self.assertEqual(execution.decode_required_bytes, 576136)
        self.assertEqual(service.attention_workspace_bytes, execution.prefill_required_bytes + (1 << 20))
        cfg = SimpleNamespace(**tiny_config(hidden_size=128, intermediate_size=256))
        work = LlamaModelAdapter().build_execution_plan(cfg, ExecutionPolicy())
        rank = plan_pipeline_ranks(work, ("cuda:0",))[0]
        args = dict(slots=2, page_count=128, page_size=16, max_batch_tokens=64,
                    requestwise_linear=True, gpu_weight_budget_bytes=1 << 28,
                    pinned_budget_bytes=1 << 28, practical_sdpa=True)
        _, bare = plan_dense_rank_budget(work, rank, cfg, **args)
        args["attention_workspace_bytes"] = service.attention_workspace_bytes
        exact = bare.gpu_total_bytes + execution.total_reserved_bytes
        _, admitted = plan_dense_rank_budget(work, rank, cfg, gpu_free_bytes=exact, **args)
        self.assertEqual(admitted.gpu_total_bytes, exact)
        with self.assertRaisesRegex(ValueError, "planned total"):
            plan_dense_rank_budget(work, rank, cfg, gpu_free_bytes=exact-1, **args)


class SixArmGate(unittest.TestCase):
    def test_gate_replays_payloads_even_with_consistent_cached_digests(self):
        from tools import practical_bench as bench, practical_resume
        case, hf, caps = fixture()
        context = dict(scope="PRACTICAL_NUMERICAL_ONLY", coverage=dict(passed=True))
        with TemporaryDirectory() as temp, patch.object(practical_score,"inputs",
                return_value=(case,hf,caps,12,context)):
            root = Path(temp)
            output = root/"score"
            self.assertEqual(practical_score.main(["--hf","ref","--captures","data",
                "--contract","policy","--out",str(output)]),0)
            file = output/"report.json"
            bench.save(root/"complete.json",dict(hf="ref",report_sha256=bench.sha(file),
                                                 rows_sha256=bench.sha(output/"rows.jsonl")))
            gate = dict(reports={str(file):bench.sha(file)},suite=str(root),model="tiny",profile=bench.NEW)
            def run(cmd, *, cpu):
                self.assertTrue(cpu)
                self.assertEqual(cmd[1:3], ["-I","-B"])
                return practical_score.main(list(map(str,cmd[4:])))
            with patch.object(practical_resume,"run",side_effect=run):
                bench.replay_reports(gate,root,root)
                # The recomputed arm still passes, but is no longer the same capture.
                caps["free"]["raw"]["r"][-1,0] = -.06
                with self.assertRaisesRegex(ValueError,"not reproducible"):
                    bench.replay_reports(gate,root,root)

    def test_each_free_projection_fails_separately(self):
        for role in ("free", "free-ordinary"):
            for unchanged_top1 in (True, False):
                with self.subTest(role=role, unchanged_top1=unchanged_top1):
                    case, hf, caps = fixture()
                    if unchanged_top1:
                        caps[role]["raw"]["r"][-1, 0] = -100.
                    else:
                        fork(caps[role], 2)
                    report, _ = result(case, hf, caps)
                    self.assertTrue(report["fixed_trajectory_pass"])
                    self.assertEqual(report["service_quality"]["eligible"], role == "free")
                    self.assertFalse(report["practical"])
                    self.assertEqual(score_status(report), 1)
                    with self.assertRaises(ValueError):
                        validate_metrics(report)

    def test_cli_and_timing_reject_diagnostic_only_damage(self):
        case, hf, caps = fixture()
        for damaged in (False, True):
            with self.subTest(damaged=damaged), TemporaryDirectory() as tmp:
                out = Path(tmp) / "score"
                if damaged:
                    caps["free"]["raw"]["r"][0, 0] = -100.
                context = dict(scope="PRACTICAL_NUMERICAL_ONLY", coverage=dict(passed=True))
                with patch.object(practical_score, "inputs", return_value=(case,hf,caps,12,context)):
                    rc = practical_score.main(["--hf","ref","--captures","data",
                                               "--contract","policy","--out",str(out)])
                report = json.loads((out / "report.json").read_text())
                self.assertEqual(rc, int(damaged))
                self.assertEqual(score_status(report), rc)
                self.assertTrue(report["service_quality"]["eligible"])
                self.assertEqual(report["practical"], not damaged)
                if damaged:
                    with self.assertRaises(ValueError):
                        validate_metrics(report)
                else:
                    validate_metrics(report)

    def test_modified_free_summary_never_grants_timing(self):
        report, _ = result(*fixture())
        validate_metrics(report)
        for role in practical_score.ROLES:
            for mutation in ("missing", "distribution", "denominator", "fractional"):
                with self.subTest(role=role, mutation=mutation):
                    altered = deepcopy(report)
                    phases = altered["by_role"][role]
                    if mutation == "missing":
                        del phases["decode"]
                    elif mutation == "distribution":
                        phases["prefill"]["min_raw_cosine"] = .5
                    elif mutation == "denominator":
                        phases["decode"]["rows"] += 1
                    else:
                        phases["decode"]["top5_hits"] = 9.99
                    with self.assertRaises(ValueError):
                        validate_metrics(altered)
                    with self.assertRaises(ValueError):
                        score_status(altered)

    def test_missing_duplicate_or_changed_persisted_rows(self):
        case, hf, caps = fixture()
        report, rows = result(case, hf, caps)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "rows.jsonl"
            def check(data):
                path.write_text("".join(json.dumps(r)+"\n" for r in data))
                check_service_rows(report, case, path)
            check(rows)
            for role in caps:
                row = next(r for r in rows if r["role"] == role)
                rest = [r for r in rows if r is not row]
                for bad in (rest, rows+[row], rest+[dict(row, kl=1.)]):
                    with self.subTest(role=role), self.assertRaises(ValueError):
                        check(bad)

    def test_valid_fork_excludes_only_different_history(self):
        from tests.test_ordinary_independent import long_fixed_case
        case, hf, caps = long_fixed_case()
        # Keep 100 comparable Decode predictions and a final different-history row.
        import torch
        case["limits"].update(max_context_tokens=105, page_count=27)
        case["requests"][0]["forced_ids"].append(2)
        for role in ("teacher", "free"):
            ref = hf[role]["r"]
            ref["inputs"].append(11 if role=="free" else 2)
            ref["positions"].append(103)
            ref["tokens"].append(11)
            ref["logits"] = torch.cat((ref["logits"], ref["logits"][-1:]))
        for role, cap in caps.items():
            cap["raw"]["r"] = torch.cat((cap["raw"]["r"], cap["raw"]["r"][-1:]))
            cap["terminal"]["r"]["tokens"].append(11)
            last = cap["calls"][-1]
            last["remaining"] = [1]
            cap["calls"].append(dict(last, tick=102, active=[["r",1,1,102]], gens=[[1,102]],
                                     positions=[[103]], remaining=[]))
        for role in ("free", "free-ordinary"):
            cap = caps[role]
            cap["raw"]["r"][-2,10] = 11.001
            cap["calls"][-2]["selected"] = [10]
            cap["calls"][-1]["ids"] = [[10]]
            cap["terminal"]["r"]["tokens"][-2] = 10
            cap["raw"]["r"][-1,0] = -1000.
        report, rows = result(case, hf, caps)
        self.assertTrue(report["practical"])
        validate_metrics(report)
        for role in ("free", "free-ordinary"):
            self.assertEqual(report["by_role"][role]["decode"]["rows"], 100)
            self.assertEqual(max(x["position"] for x in rows if x["role"] == role), 102)
