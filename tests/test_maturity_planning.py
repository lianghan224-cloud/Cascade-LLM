"""Offline contracts for Native planning and observed CPU calls. No CUDA qualification."""
from contextlib import ExitStack
from dataclasses import replace
from types import MappingProxyType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch
import torch.nn.functional as F

from layer_streaming import ContinuousBatchScheduler, ExecutionPolicy, LlamaModelAdapter, SamplingConfig
from layer_streaming.attention.paged import native_varlen_research as native
from layer_streaming.attention.paged.dispatcher import PagedAttentionDispatcher
from layer_streaming.attention.paged.reference import GatherSDPAPrefillBackend
from layer_streaming.batch_schedule import BatchSchedule
from layer_streaming.engine import plan_dense_rank_budget
from layer_streaming.kv.errors import KVUnsupportedError
from layer_streaming.kv.execution import KVExecutionCoordinator
from layer_streaming.parallel_topology import plan_pipeline_ranks
from tests.test_batch_scheduler import FakeKVRuntime
from tests.test_native_ragged_prefill_scope import shape, oracle
from tests.test_native_varlen_research import plan, request
from tests.test_plan import tiny_config
from tests.test_practical_schedule import _PackedExecutor, _advance


def grouped(**options):
    return plan(**dict(dict(provider=native.SDPA, max_visible_length=17, max_batch_requests=3,
                            max_prefill_tokens=3, max_prefill_batch_tokens=9), **options))


class PhaseBudgets(unittest.TestCase):
    def test_audit_cases_never_consult_packed_decode(self):
        with (patch.object(native, "validate_packing_shape", side_effect=AssertionError("Flash ABI")),
              patch.object(native, "workspace_requirement", side_effect=AssertionError("packed budget"))):
            for n, context, geometry, chunk, mib in (
                (16, 128, (4, 2, 32), 8, 1), (32, 128, (4, 2, 32), 8, 1),
                (8, 4096, (32, 8, 128), 64, 384), (16, 4096, (32, 8, 128), 64, 384),
                (16, 4096, (32, 8, 128), 64, 1024),
            ):
                with self.subTest(n=n, context=context, mib=mib):
                    p = grouped(max_visible_length=context, max_batch_requests=n, geometry=geometry,
                                max_prefill_tokens=chunk, max_prefill_batch_tokens=64, workspace_bytes=mib<<20)
                    service = p.resolve_service(p.registry())
                    self.assertIs(service.capability.execution, p.execution)
                    self.assertEqual(service.attention_workspace_bytes,
                                     p.workspace_bytes + service.prefill_workspace_bytes)
                    self.assertLessEqual(p.execution.decode_required_bytes, p.workspace_bytes)
                    if n == 16 and context == 128:
                        self.assertEqual(p.execution.decode_required_bytes, 576136)
        with self.assertRaisesRegex(ValueError, "varlen"):
            grouped(provider=native.NAME, geometry=(4, 2, 32), max_visible_length=128,
                    max_batch_requests=16, max_prefill_tokens=8, max_prefill_batch_tokens=64,
                    workspace_bytes=1<<20)

    def test_selected_geometry_and_indices(self):
        # Flash's vector alignment and packed int32 offsets are not properties
        # of a requestwise SDPA call. No tensors are created for these bounds.
        for kw in (dict(geometry=(6, 2, 30)),
                   dict(max_batch_requests=129, max_prefill_batch_tokens=129,
                        max_visible_length=4096, geometry=(32, 8, 128), workspace_bytes=1<<34)):
            with self.subTest(kw=kw):
                p = grouped(**kw)
                p.resolve_service(p.registry())
                with self.assertRaises(ValueError):
                    replace(p, provider=native.NAME)
        for kw in (dict(geometry=(6, 4, 16)), dict(geometry=(65536, 65536, 16)),
                   dict(geometry=(1, 1, 257)), dict(max_batch_requests=True),
                   dict(max_visible_length=native.SEQ32, max_batch_requests=17,
                        max_prefill_batch_tokens=17, workspace_bytes=1<<50),
                   dict(max_visible_length=native.SEQ32, max_prefill_tokens=native.SEQ32,
                        max_prefill_batch_tokens=native.SEQ32+1)):
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                grouped(**kw)

    def test_decode_ceiling_and_independent_prefill_reservation(self):
        gather = GatherSDPAPrefillBackend()
        pre = gather.estimate_ragged_prefill_bound(3, 17, 3, 9, 6, 2, 16, 2)
        for provider, bound in (
            (native.NAME, native.workspace_requirement((17,)*3, (6, 2, 16), 16)),
            (native.SDPA, gather.estimate_ragged_prefill_bound(3, 17, 1, 3, 6, 2, 16, 2)),
        ):
            with self.subTest(provider=provider), self.assertRaisesRegex(ValueError, "budget"):
                grouped(provider=provider, workspace_bytes=bound-1)
            for ceiling in (bound, bound+1):
                p = grouped(provider=provider, workspace_bytes=ceiling)
                service = p.resolve_service(p.registry())
                self.assertEqual(p.execution.decode_required_bytes, bound)
                self.assertEqual(service.prefill_workspace_bytes, pre)
                self.assertEqual(service.attention_workspace_bytes, pre + ceiling)
                self.assertFalse(p.execution.report()["measured"])
        singleton = plan(provider=native.SDPA, max_prefill_tokens=3)
        self.assertEqual(singleton.execution.prefill_required_bytes,
                         gather.estimate_ragged_prefill_bound(1, 3, 3, 3, 6, 2, 16, 2))
        self.assertEqual(singleton.execution.operator_shape("prefill", 1), (1, 1))
        with self.assertRaises(ValueError):
            singleton.execution.operator_shape("prefill", 2)

    def test_gather_checks_each_phase_before_operator(self):
        p = grouped().execution
        gather = GatherSDPAPrefillBackend()
        for phase, q, bound in (("prefill", 3, p.prefill_required_bytes),
                                ("decode", 1, p.decode_required_bytes)):
            r = shape((17,)*3, (q,)*3)
            with patch.object(F, "scaled_dot_product_attention", wraps=F.scaled_dot_product_attention) as op:
                with self.assertRaisesRegex(KVUnsupportedError, "workspace"):
                    gather.prepare_budgeted_dense(r, bound-1, phase=phase, execution=p)
                op.assert_not_called()
                for budget in (bound, bound+1):
                    op.reset_mock()
                    result = gather.prepare_budgeted_dense(r, budget, phase=phase, execution=p)()
                    widths = [call.args[0].shape[0] for call in op.call_args_list]
                    self.assertEqual(widths, [1, 1, 1])
                    metrics = result.provider_metrics
                    self.assertEqual((metrics["attention_batch_size"], metrics["attention_operator_calls"]),
                                     (widths[0], len(widths)))
                    torch.testing.assert_close(result.output.double(), oracle(r), atol=.05, rtol=.05)

    def test_rank_includes_both_reservations(self):
        cfg = SimpleNamespace(**tiny_config())
        work = LlamaModelAdapter().build_execution_plan(cfg, ExecutionPolicy())
        rank = plan_pipeline_ranks(work, ("cuda:0",))[0]
        p = grouped(geometry=(4, 2, 16))
        service = p.resolve_service(p.registry())
        opts = dict(slots=2, page_count=32, page_size=16, max_batch_tokens=9, requestwise_linear=True,
                    gpu_weight_budget_bytes=1<<28, pinned_budget_bytes=1<<28,
                    practical_sdpa=service.capability.compact_output)
        _, bare = plan_dense_rank_budget(work, rank, cfg, **opts)
        opts["attention_workspace_bytes"] = service.attention_workspace_bytes
        exact = bare.gpu_total_bytes + p.execution.prefill_required_bytes + p.execution.decode_reserved_bytes
        with self.assertRaisesRegex(ValueError, "planned total"):
            plan_dense_rank_budget(work, rank, cfg, gpu_free_bytes=exact-1, **opts)
        for free in (exact, exact+1):
            _, budget = plan_dense_rank_budget(work, rank, cfg, gpu_free_bytes=free, **opts)
            self.assertEqual(budget.gpu_total_bytes, exact)


class ExecutionBinding(unittest.TestCase):
    def test_live_backend_and_executor_identity_survive_queueing(self):
        for change in ("same_name","same_plan","implementation","finish","executor"):
            with self.subTest(change=change):
                plan = grouped()
                s = self.scheduler(plan)
                req = s.submit(17, (2,3), SamplingConfig(top_k=1, max_new_tokens=2))
                s.admit()
                original = s.executor
                if change == "same_name":
                    s.kv_runtime.attention_backend = SimpleNamespace(name=plan.provider)
                elif change == "same_plan":
                    s.kv_runtime.attention_backend = plan.registry().get(plan.provider).attention_backend
                elif change == "implementation":
                    s.kv_runtime.attention_backend.prepare_decode = lambda request: None
                elif change == "finish":
                    s.executor.finish = lambda state: None
                else:
                    s.executor = _PackedExecutor()
                with self.assertRaisesRegex(ValueError,"backend|executor|implementation"):
                    s.step()
                self.assertFalse(req.generated or original.calls or s.executor.calls)
                self.assertEqual(s.kv_runtime.released,[17])
                self.assertFalse(s.queued or s.active)

    def test_queued_top_k_drift_blocks_forward_and_releases_live_state(self):
        for admitted in (False,True):
            with self.subTest(admitted=admitted):
                s = self.scheduler(grouped(), top_k=2)
                req = s.submit(17, (2,3), SamplingConfig(top_k=2,max_new_tokens=2))
                if admitted:
                    s.admit()
                s.executor.top_k = 1
                with self.assertRaisesRegex(ValueError,"top_k"):
                    s.step()
                self.assertFalse(req.generated or s.executor.calls or s.queued or s.active)
                self.assertEqual(req.status,"cancelled")
                self.assertEqual(s.kv_runtime.released,[17] if admitted else [])
                s.retire(17)
                s.executor.top_k = 2
                s.submit(18,(3,),SamplingConfig(top_k=1,max_new_tokens=1))
                self.assertEqual(s.step(),{18:3})

    def test_sampled_short_row_is_rejected_before_delivery(self):
        # This fixture's actual projection returns one candidate per endpoint.
        s = self.scheduler(grouped(), top_k=2)
        cfg = SamplingConfig(top_k=2,temperature=0.8,max_new_tokens=1)
        req = s.submit(17,(2,3),cfg)
        with self.assertRaisesRegex(ValueError, "top_k"):
            s.step()
        self.assertTrue(s.executor.calls)
        self.assertFalse(req.generated)
        self.assertEqual(s.kv_runtime.released,[17])
        self.assertEqual(s.retire(17), "cancelled")
        s.submit(18,(2,3),replace(cfg,top_k=1))
        self.assertEqual(s.step(), {18:3})

    def test_schedule_drift_preserves_reservation_ceiling_and_bound_capability(self):
        from threading import RLock
        for change in ("capability", "limits", "raised", "removed", "malformed"):
            with self.subTest(change=change):
                s = self.scheduler(grouped(), reservation=4)
                s.kv_runtime._lock = RLock()
                s.kv_runtime.request_table = {}  # No external reservations on first admission.
                req = s.submit(17, (2, 3), SamplingConfig(top_k=1, max_new_tokens=2))
                s.admit()
                edits = {"raised": dict(total_reservation_pages=5),
                         "removed": dict(total_reservation_pages=None),
                         "malformed": dict(total_reservation_pages=True),
                         "limits": dict(max_queued=s.max_queued + 1),
                         "capability": dict(capability=replace(s._schedule.capability))}
                s._schedule = replace(s._schedule, **edits[change])
                with self.assertRaisesRegex(ValueError, "implementation|reservation"):
                    s.step()
                self.assertFalse(req.generated or s.executor.calls or s.queued or s.active)
                self.assertEqual(s.kv_runtime.released, [17])

    def scheduler(self, p, *, top_k=1, reservation=None):
        service = p.resolve_service(p.registry())
        kv = FakeKVRuntime(pages=32)
        kv.page_size = p.page_size
        kv.attention_backend = service.registry.get(p.provider).attention_backend
        make = kv.create_request

        def create(limit, request_id):
            state = make(limit, request_id)
            state.pending_append = None
            return state

        kv.create_request = create
        runtime = SimpleNamespace(device=torch.device("cpu"), run=_advance, phase_execution=p.execution,
                                  phase_workspace_bounds=(service.prefill_workspace_bytes, service.decode_workspace_bytes),
                                  resource_envelope=SimpleNamespace(phase_workspace=service.attention_workspace_bytes,
                                                                    check_step=Mock()))
        # Substitute CPU storage only. The capability comes from the private
        # registry. The real scheduler, output selection and budget checks run.
        schedule = BatchSchedule(service.capability, 8, 3, 3, 3, 17, 9, 3,
                                 total_reservation_pages=reservation)
        with patch("layer_streaming.batch_scheduler.prepare_batch_schedule", return_value=schedule):
            executor = _PackedExecutor()
            executor.top_k = top_k
            scheduler = ContinuousBatchScheduler(kv, executor, runtime)
        self.addCleanup(scheduler.close)
        return scheduler

    def test_same_capability_new_provider_uses_same_scheduler(self):
        name = "test_registered_dense_sdpa"
        profiles = MappingProxyType({**native.DECODE_PROFILES, name: native.DECODE_PROFILES[native.SDPA]})
        with patch.object(native, "DECODE_PROFILES", profiles):
            p = grouped(provider=name, geometry=(4, 2, 16))
            service = p.resolve_service(p.registry())
            service.qualify_model(tiny_config(torch_dtype="bfloat16"), device="cuda:0")
            self.assertEqual(service.decode, name)
            s = self.scheduler(p)
            r = SamplingConfig(top_k=1, max_new_tokens=2)
            s.submit(9, (2, 3, 4, 5), r)
            self.assertEqual(s.step(), {9:None})
            self.assertEqual(s.executor.calls[-1][2], ())
            self.assertEqual(s.step(), {9:5})
            self.assertEqual(s.step(), {9:5})
            self.assertEqual(s.kv_runtime.released, [9])
            self.assertEqual([call.args for call in s.model_runtime.resource_envelope.check_step.call_args_list],
                             [(3, p.execution.prefill_required_bytes), (1, p.execution.prefill_required_bytes),
                              (1, p.execution.decode_reserved_bytes)])
        with self.assertRaises(ValueError):
            service.check_registered_route()
        with self.assertRaises(ValueError):
            grouped(provider=name)

    def test_swapped_phase_reserves_or_detached_plan_rejected_before_forward(self):
        for change in ("swapped", "detached"):
            with self.subTest(change=change):
                s = self.scheduler(grouped())
                runtime = s.model_runtime
                if change == "swapped":
                    runtime.phase_workspace_bounds = runtime.phase_workspace_bounds[::-1]
                else:
                    runtime.phase_execution = replace(runtime.phase_execution)
                s.submit(17, (2, 3), SamplingConfig(top_k=1, max_new_tokens=2))
                with self.assertRaisesRegex(ValueError, "workspace|declarations differ"):
                    s.step()
                self.assertEqual(s.executor.calls, [])
                self.assertEqual(s.kv_runtime.released, [17])

    def test_actual_provider_calls_and_no_relabeling(self):
        with ExitStack() as stack:
            stack.enter_context(patch.object(native.NativeVarlenResearchPlan, "check_ordinal"))
            stack.enter_context(patch.object(native.NativeVarlenResearchBackend, "admit_stream"))
            stack.enter_context(patch("layer_streaming.attention.paged.dispatcher.detected_architecture",
                                      return_value="sm89"))
            sdpa = stack.enter_context(patch.object(F, "scaled_dot_product_attention",
                                                   wraps=F.scaled_dot_product_attention))
            packed = Mock(side_effect=lambda q, *a, **kw: (q.clone(),))
            stack.enter_context(patch.object(native.abi, "native_varlen_flash_op", return_value=packed))
            for provider in (native.SDPA, native.NAME):
                p = grouped(provider=provider)
                d = PagedAttentionDispatcher(p.registry(), provider, prefill_provider_name=native.PREFILL)
                for phase, req in (("prefill", shape((3,), (3,))),
                                   ("prefill", shape((11, 12, 17), (2, 3, 1))),
                                   ("decode", request((11, 12, 17)))):
                    sdpa.reset_mock()
                    packed.reset_mock()
                    result = d.execute(req, phase=phase)
                    observed = [call.args[0].shape[0] for call in sdpa.call_args_list + packed.call_args_list]
                    n = req.batch_view.batch_size
                    width, count = p.execution.operator_shape(phase, n)
                    self.assertEqual(observed, [width]*count)
                    self.assertEqual(packed.call_count, int(phase == "decode" and provider == native.NAME))
                    metrics = result.provider_metrics
                    sink = SimpleNamespace(_route_event_sink=None, record_attention_execution=Mock())
                    events = KVExecutionCoordinator(SimpleNamespace(
                        dispatcher=d, _metrics=sink, device=torch.device("cpu")))
                    events._record_dispatch_execution(phase, "paged_dispatcher", "completed",
                                                      states=range(n), returned_metrics=metrics)
                    binding = sink.record_attention_execution.call_args.kwargs["native_phase_binding"]
                    self.assertEqual((binding[0], binding[4], binding[7], binding[8]),
                                     (provider, "cpu_return", phase, n))
                    if phase == "prefill" and provider == native.NAME:
                        self.assertEqual(binding[9:], (None,)*4)
                    else:
                        tick, op = ((native.SDPA_TICK, native.SDPA_OP) if sdpa.called
                                    else (native.TICK, native.abi.VARLEN_OP))
                        self.assertEqual(binding[9:], (tick, op, observed[0], len(observed)))
                    self.assertEqual(d.routing_summary()["fallback_calls"], 0)


class CPUResidentAllowance(unittest.TestCase):
    def test_fixture_ceiling_and_local_headroom(self):
        from layer_streaming.entry_manifest import check_cpu_capacity
        mib = 1024**2
        with patch("layer_streaming.memory.linux_host_headroom", side_effect=AssertionError):
            check_cpu_capacity(127*mib, mib)
            with self.assertRaisesRegex(ValueError, "128 MiB"):
                check_cpu_capacity(127*mib+1, mib)
            with self.assertRaisesRegex(ValueError, "1 MiB"):
                check_cpu_capacity(mib, 1, 1)
            with self.assertRaisesRegex(ValueError, "129 MiB"):
                check_cpu_capacity(128*mib, mib+1, 129)
        need = 2*129*mib
        for host, group, valid in ((need, None, True), (need-1, None, False),
                                   (need+1, need, True), (need+1, need-1, False)):
            with self.subTest(host=host, group=group), patch(
                    "layer_streaming.memory.linux_host_headroom", return_value=(host, group)):
                if valid:
                    check_cpu_capacity(128*mib, mib, 129)
                else:
                    with self.assertRaisesRegex(ValueError, "headroom"):
                        check_cpu_capacity(128*mib, mib, 129)

    def test_operator_owns_budget_and_receipt(self):
        import os
        import tempfile
        from pathlib import Path
        from layer_streaming.entry_manifest import (CPU_CAP_ENV, cpu_resident_limit, load_manifest,
                                                     serve_manifest, execute_requests)
        from tests.entry_manifest_fixture import fixture, body, hf_ids
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ):
            os.environ.pop(CPU_CAP_ENV, None)
            model, path = fixture(Path(folder), shape=(80, 5, 1))
            default = load_manifest(path)
            self.assertEqual(default.cpu_resident_mib, 128)
            for bad in ("0", "-1", "", "16384.0", " 7", "true", "3e4"):
                os.environ[CPU_CAP_ENV] = bad
                with self.assertRaisesRegex(ValueError, CPU_CAP_ENV):
                    cpu_resident_limit()
            os.environ[CPU_CAP_ENV] = "257"
            admitted = load_manifest(path)
            with self.assertRaisesRegex(ValueError, "allowance"):
                serve_manifest(default)
            with self.assertRaisesRegex(ValueError, "manifest fields"):
                replace(default, cpu_resident_mib=257).verify()
            def check(service, identity):
                self.assertEqual(identity["cpu_resident_mib"], 257)
                self.assertEqual(identity["qualification"], "cpu_reference_only")
                out = execute_requests(service, identity, [body([1, 2, 7])])
                self.assertEqual(out["results"][0]["token_ids"], hf_ids(model, [1, 2, 7], 3))
            serve_manifest(admitted, on_ready=check)
            os.environ.pop(CPU_CAP_ENV)
            with self.assertRaisesRegex(ValueError, "allowance"):
                admitted.verify()

    def test_reject_before_allocation(self):
        import os
        import json
        import tempfile
        from pathlib import Path
        from layer_streaming.entry_manifest import CPU_CAP_ENV, load_manifest, serve_manifest
        from tests.entry_manifest_fixture import fixture
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {CPU_CAP_ENV: "1"}):
            _, path = fixture(Path(folder), shape=(256, 8, 2))
            data = json.loads(path.read_text())
            path.write_text(json.dumps(dict(data, cpu_resident_mib=1024)))
            with self.assertRaisesRegex(ValueError, "schema"):
                load_manifest(path)
            path.write_text(json.dumps(data))
            with patch("tools.serve_gloo_pp_cpu.load_rank_host_arena", side_effect=AssertionError), \
                    self.assertRaises(SystemExit):
                serve_manifest(load_manifest(path), on_ready=lambda *_: None)
