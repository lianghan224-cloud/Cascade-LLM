"""No accelerator access. Check failure and arm binding with synthetic metadata."""

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tools import practical_bench as pb


class PracticalBenchTest(unittest.TestCase):
    def test_needs_explicit_single_card_slurm_assignment(self):
        from tools.practical_slurm import allocation
        uid = "GPU-11111111-2222-3333-4444-555555555555"
        env = dict(CASCADE_GPU_AUTHORIZED="yes", ALLOCATED_GPU_UUID=uid, SLURM_JOB_ID="17",
                   SLURM_JOB_GPUS="2", CUDA_VISIBLE_DEVICES="0")
        self.assertEqual(allocation(env),("17","2"))
        with self.assertRaises(ValueError):
            pb.allocation(env,uid)
        for key in ("SLURM_JOB_ID","SLURM_JOB_GPUS","CUDA_VISIBLE_DEVICES"):
            with self.assertRaises(ValueError):
                allocation({k:v for k,v in env.items() if k != key})

    def test_needs_explicit_single_card_authorization(self):
        uid = "GPU-11111111-2222-3333-4444-555555555555"
        for visible, mode in (("0", "direct"), (uid, "rental")):
            env = dict(CASCADE_GPU_AUTHORIZED="yes", ALLOCATED_GPU_UUID=uid, CUDA_VISIBLE_DEVICES=visible)
            binding = dict(uuid=uid, session_id="a"*32, minor="1", name="test device", mode=mode,
                           visible=visible, pci="00000000:17:00.0", node="testnode", sm="sm86",
                           limits=dict(min_free_mib=4096), authorization=dict(basis="fixture"),
                           policy_sha256="b"*64)
            with patch.object(pb,"active",return_value=binding) as active:
                self.assertEqual(pb.allocation(env,uid), binding)
                active.assert_called_once_with(env)
                for key in env:
                    with self.assertRaises(ValueError):
                        pb.allocation({k:v for k,v in env.items() if k != key}, uid)
                for other in ("0,1", "-1", "", uid[:-1]+"6"):
                    with self.assertRaises(ValueError):
                        pb.allocation(dict(env, CUDA_VISIBLE_DEVICES=other), uid)
                for change in (dict(uuid=uid[:-1]+"6"),dict(authorization={"basis":" "}),
                               dict(session_id="bad"),dict(limits={"min_free_mib":2047})):
                    active.return_value = dict(binding,**change)
                    with self.assertRaises(ValueError):
                        pb.allocation(env,uid)
            with patch.object(pb,"active",side_effect=ValueError("expired authorization")):
                with self.assertRaisesRegex(ValueError, "expired"):
                    pb.allocation(env,uid)
            card = dict(gpu_uuid=uid[4:].replace("-",""),device_name=binding["name"],sm="sm86",pci="0000:17:00.0")
            pb.check_card(binding,card)
            for change in (dict(pci="0000:18:00.0"),dict(sm="sm89"),dict(device_name="other")):
                with self.assertRaisesRegex(ValueError,"device"):
                    pb.check_card(binding,dict(card,**change))

    def test_prompt_growth_uses_same_source_and_multi_token_output(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, lens in (("primary",[16]),("long512",[512]),("long1024",[1024]),
                               ("long2048",[2048]),("dynamic",[31,16,5,9,17])):
                folder = root/name
                folder.mkdir()
                rs = [dict(id=str(i),prompt_ids=list(range(n)),forced_ids=[4]*7)
                      for i,n in enumerate(lens)]
                if name == "dynamic":
                    rs[0]["cancel_tick"] = 2
                pb.save(folder/"case.json", dict(requests=rs,limits=dict(max_batch_requests=4)))
                if name.startswith("long"):
                    pb.save(folder/"workload.json",dict(schema="cascade.d3.workload.v1",requests=[
                        dict(id="0",input_ids=rs[0]["prompt_ids"],max_new_tokens=8)]))
            workloads = {name:pb.timing_input(root,name) for name in pb.TIMING}
            self.assertEqual(list(workloads), ["short", "512", "1024", "2048", "dynamic"])
            self.assertEqual([len(r["requests"][0]["input_ids"]) for r in workloads.values()],
                             [16,512,1024,2048,16])
            self.assertEqual(len(workloads["dynamic"]["requests"]),4)
            self.assertEqual(workloads["512"]["requests"][0]["input_ids"], list(range(512)))
            changed = root/"long512"/"workload.json"
            changed.write_text('{"requests":[]}')
            with self.assertRaisesRegex(ValueError, "differs"):
                pb.timing_input(root,"512")
            src = root/"primary"/"case.json"
            invalid = pb.read(src)
            invalid["requests"][0]["forced_ids"] = []
            src.unlink()
            pb.save(src,invalid)
            with self.assertRaisesRegex(ValueError, "short"):
                pb.timing_input(root,"short")

    def test_refuses_wrong_metrics_even_with_pass_flag(self):
        m = dict(rows=100, practical_pass=True, top1_hits=99, top5_hits=490,
                 mean_kl_hf_to_cascade_nats=.001, min_raw_cosine=.995)
        report = dict(scope="PRACTICAL_NUMERICAL_ONLY", practical=True, strict=False,
                      coverage=dict(passed=True), serial_independent_bitwise={"a":True},
                      by_role={r:dict(prefill=dict(m), decode=dict(m))
                               for r in ("teacher", "teacher-ordinary", "serial", "serial2")})
        with self.assertRaisesRegex(ValueError, "fixed-trajectory"):
            pb.validate_metrics(report)
        report["fixed_trajectory_pass"] = True
        with self.assertRaisesRegex(ValueError, "ordinary service"):
            pb.validate_metrics(report)
        item = dict(prompt_length=1, stop="finished", hf_stop="max_new_tokens_eos_disabled",
                    candidate_tokens=[2,2], hf_tokens=[2,2], first_divergent_generated_index=None,
                    same_prefix_rows=2, deliveries=[
                        dict(position=i, generated_index=i, phase=phase, hf=2, candidate=2,
                             hf_second=1, hf_top2_gap=1., hf_candidate_gap=0., hf_top_logit=2.,
                             hf_candidate_logit=2., hf_second_logit=1., top5_hits=5, kl=0., cosine=1.)
                        for i, phase in enumerate(("prefill", "decode"))])
        report.update(natural_by_role={"free-ordinary":{"a":item}}, service_quality=pb.quality({"a":item},{"a"}))
        with self.assertRaisesRegex(ValueError, "diagnostic"):
            pb.validate_metrics(report)
        # One Prefill delivery and one Decode prediction per owner. This keeps
        # the 100-row threshold fixture consistent with both observed schedules.
        owners = ["a"] + [str(i) for i in range(99)]
        report["serial_independent_bitwise"] = dict.fromkeys(owners, True)
        report["observations"] = {r:dict(rows=dict.fromkeys(owners,2))
                                  for r in ("teacher","free","serial","serial2")}
        report["natural_by_role"] = {r:{k:deepcopy(item) for k in owners} for r in ("free","free-ordinary")}
        report["service_quality"] = pb.quality(report["natural_by_role"]["free-ordinary"],owners)
        for role in ("free", "free-ordinary"):
            report["by_role"][role] = deepcopy(report["service_quality"]["phases"])
        report["role_pass"] = dict.fromkeys(pb.ROLES, True)
        pb.validate_metrics(report)
        for key, value in (("top1_hits", 98), ("top5_hits", 489),
                           ("mean_kl_hf_to_cascade_nats", .0011), ("min_raw_cosine", .994)):
            failed = deepcopy(report)
            failed["by_role"]["teacher-ordinary"]["decode"][key] = value
            with self.assertRaises(ValueError):
                pb.validate_metrics(failed)
        report["serial_independent_bitwise"]["a"] = False
        with self.assertRaises(ValueError):
            pb.validate_metrics(report)

    def test_route_and_fence_evidence_required(self):
        phase = "gather_sdpa_prefill"
        route = [pb.NEW, phase, "configured_prefill", False, "cuda_event", phase, phase,
                 "prefill", 1, "requestwise_gather_sdpa", "aten::scaled_dot_product_attention", 1, 1, 3]
        trial = dict(requests=[dict(request_id=91, token_ids=[4])],actual_workers=[{"thread":1}],
                     route_counter=dict(work_items=1, phase_widths=[["prefill",1,1]],
                                        invalid=0, rows=[route]),
                     cuda_events_completed=3, observed_work=dict(sdpa_calls=3, sdpa_physical_width=1, transformer_gemm_rows=21, head_calls=1),
                     ledger=dict(software_weight_h2d_bytes=900), offered_concurrency=1,
                     work_owners=[dict(request_id=91, prefill=[1, 2, 3], decode=[])])
        identity = dict(layer_count=3, requests=[dict(input_ids=[1,2,3])])
        pb.validate_trial(trial, identity, pb.NEW)
        with self.assertRaises(ValueError):
            pb.validate_trial(trial, identity, pb.OLD)
        with self.assertRaises(ValueError):
            pb.validate_trial(dict(trial, cuda_events_completed=2), identity, pb.NEW)
        with self.assertRaises(ValueError):
            pb.validate_trial(dict(trial, offered_concurrency=2), identity, pb.NEW)

    def test_empty_or_unbound_gate_is_rejected(self):
        gate = dict(head=pb.C8, profile=pb.OLD, gpu_uuid="GPU-00000000-2222-3333-4444-555555555555",
                    reports={})
        with TemporaryDirectory() as tmp:
            repo = Path(tmp)
            with self.assertRaisesRegex(ValueError, "incomplete"):
                pb.validate_reports(gate, [pb.C8, "tree"], repo)
            path = repo.resolve()/"counterexample.json"
            pb.save(path, {"practical":True})
            gate["reports"][str(path)] = "0"*64
            with self.assertRaisesRegex(ValueError, "digest"):
                pb.validate_reports(gate, [pb.C8, "tree"], repo)

    def test_timing_summary_cannot_change_metrics_or_hide_partial_responses(self):
        row = dict(sample_id="a", status="finished", error=None, token_ids=[11,12], ttft=.2, tpot=.1)
        data = dict(mode="timing", arm="batch", git_provenance=["a","b"], warmups=[{},{}],
                    workload=dict(requests=[dict(id="a",max_new_tokens=2)]),
                    trial=dict(requests=[row], observed_work={}, ledger={}, resources={}, wall_seconds=.5))
        summary = dict(scope="SHARED", version=["a","b"], work={}, h2d={}, resources={},
                       ttft_median=.2, tpot_median=.1, throughput_median=4.)
        pb.validate_summary(data,summary)
        for key in ("ttft_median", "tpot_median", "throughput_median"):
            with self.assertRaisesRegex(ValueError, "summary"):
                pb.validate_summary(data,dict(summary,**{key:99}))
        row["token_ids"].pop()
        with self.assertRaisesRegex(ValueError, "summary"):
            pb.validate_summary(data,summary)
