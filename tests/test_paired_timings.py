"""Synthetic D3 evidence exercises only offline checks. No CUDA access."""
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from layer_streaming.execution_precision import contract
from tools import practical_bench as pb


UUID = "GPU-11111111-2222-3333-4444-555555555555"
V = "b"*40
SESSION = "c"*32


def burst(profile, at, token=5, *, pid=None):
    pre = "gather_sdpa_prefill"
    p = [profile,pre,"configured_prefill",False,"cuda_event",pre,pre,"prefill",1,None,None,None,None,1]
    if profile == pb.NEW:
        p[9:13] = ["requestwise_gather_sdpa","aten::scaled_dot_product_attention",1,1]
    d = [profile,profile,"native_decode",False,"cuda_event",profile,profile,"decode",1,
         "requestwise_gather_sdpa","aten::scaled_dot_product_attention",1,1,1]
    trial = dict(requests=[dict(sample_id="a",request_id=1,server_request_id=1,status="finished",
                               error=None,token_ids=[4,token],start=at,end=at+1,
                               token_delivered=[at+.25,at+.75],ttft=.25,tpot=.5)],
                wall_seconds=1, service_cleanup_errors=[],ticks=[],routes=[],
                route_counter=dict(work_items=2,phase_widths=[["prefill",1,1],["decode",1,1]],
                                   invalid=0,rows=[p,d]),
                work_owners=[dict(request_id=1,prefill=[2,3],decode=[4],prefill_chunks=1)],
                cuda_events_completed=2, completed=1,requested=1,offered_concurrency=1,
                ledger=dict(software_weight_h2d_bytes=9,software_transformer_payload_bytes=8,
                            software_vocab_payload_bytes={"head":1}),
                observed_work=dict(sdpa_calls=2,sdpa_physical_width=1,transformer_gemm_rows=21,head_calls=2),
                resources=dict(whole_card_sampling_errors=[],whole_card_samples=1,
                               whole_card_sampled_peak_bytes=2048<<20,
                               torch_process_allocated_peak_bytes=8,torch_process_reserved_peak_bytes=16))
    if profile == pb.NEW:
        # Mirror WorkerPolicy.window for this synthetic single-owner trajectory.
        policy = contract()
        worker = os.getpid() if pid is None else pid
        owner, = trial["work_owners"]
        trial["actual_workers"] = []
        start = 0
        for phase in ("prefill", "decode"):
            length = len(owner[phase])
            obs = dict(policy["required"], pid=worker, thread=worker, env=dict.fromkeys(policy["env"]),
                       cuda_autocast_dtype="torch.float16", cudnn_sdp=False)
            trial["actual_workers"].append(dict(thread=worker, precision=obs, fusions=[], phase=phase,
                                                owners=[owner["request_id"]], starts=[start], lengths=[length]))
            start += length
    return trial


def campaign(folder, old, repeat, n, *, foreign=False, drift=False, uid=UUID, session=SESSION,
             observed_minor="1", free=22000, minimum=3072, policy="d"*64, actor=None, peak=2048):
    profile = pb.OLD if old else pb.NEW
    version = [pb.C8 if old else V,"tree"]
    t = 100+n*10
    pid = str(100+n)
    binding = dict(mode="direct",session_id=session,uuid=uid,minor="1",pci="00000000:17:00.0",
                   name="synthetic card",sm="sm86",node="testnode",visible=uid,policy_sha256=policy,
                   limits={"min_free_mib":minimum},authorization={"basis":"fixture"})
    trial = folder/"trial"
    trial.mkdir(parents=True)
    gate = dict(head=version[0], profile=profile, gpu_uuid=uid, practical_pass=True, identity_pass=True,
                checkpoint_sha256="model")
    if not old:
        # Repeats of the same arm share the same pinned qualification report.
        report = folder.parent / (uid + ".json")
        if not report.exists():
            pb.save(report, dict(card=dict(contract()["required"], uuid=uid)))
        gate["reports"] = {str(report): pb.sha(report)}
    pb.save(trial/"gate.json",gate)
    entry = dict(profile=profile, checkpoint_sha256="model", native={"sm":"sm86"},configured_limits={},
                 effective_limits={}, writer={},weights_sha256="weights",model_config_sha256="config",
                 tokenizer_sha256="tok",logical_weight_layout_sha256="layout")
    entry.update(dtype="torch.bfloat16",device="cuda:0",phase_providers=dict(prefill="gather_sdpa_prefill",decode=profile))
    cfg = dict(profile=profile,checkpoint_sha256="model",native=entry["native"])
    pb.save(trial/"entry.json",cfg)
    digest = hashlib.sha256(json.dumps(cfg,sort_keys=True,separators=(",",":")).encode()).hexdigest()
    identity = dict(manifest_sha256=digest,entry_identity=entry, device_type="cuda",layer_count=1, torch="same",transformers="same",
                    cuda_build="12.1",placement="same",actual_scheduler_controls=[],host_machine_fingerprint="host",
                    thread_env={},torch_num_threads=1,torch_build_sha256="torch",config_sha256="config",
                    attention_geometry=[1,1,16],python="3.10",executor="dense",runtime="mixed",
                    card=dict(uuid=uid,name=binding["name"],sm=[8,6],physical_vram_bytes=24576<<20,nvidia_smi_mib=24576),
                    weights=dict(unique_weight_bytes=123,method="actual_loaded_cpu_tensors_sha256"))
    workload = dict(requests=[dict(id="a",input_ids=[2,3],max_new_tokens=2)])
    pb.save(trial/"workload.json",workload)
    warmups = [burst(profile,t+1, token=7 if drift else 5, pid=int(pid)), burst(profile,t+3, pid=int(pid))]
    sample = burst(profile,t+5, pid=int(pid))
    sample["resources"]["whole_card_sampled_peak_bytes"] = peak << 20
    for i,r in enumerate([*warmups,sample]):
        pb.save(trial/("burst-%02d.json" % i),r)
    data = dict(identity=identity, git_provenance=version, scope="SHARED", mode="timing",arm="batch",
                status="ok",workload=workload,warmups=warmups,trial=sample,repeat_id=repeat,
                session_id=session,allocation_sha256=pb.binding_digest(binding),
                worker_pid=int(pid), process_run_id="boot:"+pid+":10",
                started_ns=t*10**9,ended_ns=(t+7)*10**9,monotonic=[t,t+7],
                runner_sha256=pb.sha(Path(pb.__file__)), qualification_sha256=pb.sha(trial/"gate.json"))
    pb.save(trial/"raw.json",data)
    raw = pb.sha(trial/"raw.json")
    pb.save(trial/"summary.json",dict(raw_sha256=raw,scope="SHARED",version=version,
        work=sample["observed_work"],resources=sample["resources"],h2d=sample["ledger"],
        ttft_median=.25,tpot_median=.5,throughput_median=2))
    pb.save(folder/"run.json",dict(session_id=session,device_minor="1",allocation=binding,
                                  uuid=uid,head=V,scope="SHARED",
                                  action="bench",sm="sm86",repeat_id=repeat))
    with (folder/"monitor.jsonl").open("x") as f:
        for at in range(t-2,t+8):
            procs = [[uid,pid,"2000"]] if at >= t else []
            if foreign and at==t+4:
                procs.append([uid,"9999","200"])
            f.write(json.dumps(dict(time=at,gpu=[uid,observed_minor,str(free),"24576","22"],processes=procs))+"\n")
    pb.save(folder/"bench_complete.json",dict(trial_sha256=raw,monitor_sha256=pb.sha(folder/"monitor.jsonl"),
                                               run_sha256=pb.sha(folder/"run.json"),
                                               actors=dict(smoke=71,bench=int(pid) if actor is None else actor),
                                               repeat_id=repeat))
    return folder


class PairedTimings(unittest.TestCase):
    def panel(self, *, order=(0,3,4), repeat=("1","2","3"), **last):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        old = [campaign(root/("c%d"%i),True,repeat[i],n) for i,n in enumerate(order)]
        new = [campaign(root/("p%d"%i),False,repeat[i],n^1,**(last if i==2 else {}))
               for i,n in enumerate(order)]
        return old,new

    def test_alternation_and_no_single_pair_ratio(self):
        a,b = self.panel()
        result = pb.paired(a,[x/"trial" for x in b])
        self.assertEqual(result["scope"],"SHARED")
        self.assertEqual(result["session_id"],SESSION)
        self.assertFalse(result["hardware_speedup_claim"])
        self.assertEqual([p["first"] for p in result["pairs"]],["c8","practical","c8"])
        self.assertEqual(result["candidate_over_c8"]["throughput_median"],1.)
        self.assertEqual(pb.compare(a[0]/"trial",b[0]/"trial")["candidate_over_c8"],{})
        with self.assertRaisesRegex(ValueError,"three complete"):
            pb.paired(a[:2],b[:2])

    def test_common_authorization_and_device_limits(self):
        for kwargs,reason in ((dict(session="a"*32),"authorization"), (dict(policy="f"*64),"authorization"),
                              (dict(observed_minor="2"),"device change"), (dict(actor=4242),"process identity"),
                              (dict(free=3071),"resource pressure"), (dict(peak=21505),"memory pressure")):
            with self.subTest(kwargs=kwargs), self.assertRaisesRegex(ValueError,reason):
                pb.paired(*self.panel(**kwargs))
        self.assertEqual(pb.paired(*self.panel(free=3072,peak=21504))["status"],"PAIRED_OBSERVATIONS")

    def test_foreign_process_and_missing_resource_proof(self):
        with self.assertRaisesRegex(ValueError,"foreign process"):
            pb.paired(*self.panel(foreign=True))
        a,b = self.panel()
        with (a[1]/"monitor.jsonl").open("a") as f:
            f.write("\n")
        with self.assertRaisesRegex(ValueError,"campaign"):
            pb.paired(a,b)

    def test_reused_reordered_or_overlapping_runs(self):
        with self.assertRaisesRegex(ValueError,"duplicate repeat"):
            pb.paired(*self.panel(repeat=("1","1","2")))
        with self.assertRaisesRegex(ValueError,"alternate"):
            pb.paired(*self.panel(order=(0,2,4)))
        with self.assertRaisesRegex(ValueError,"overlapping"):
            pb.paired(*self.panel(order=(0,1,4)))

    def test_device_drift_and_unbound_burst(self):
        with self.assertRaisesRegex(ValueError,"environment"):
            pb.paired(*self.panel(uid=UUID[:-1]+"0"))
        a,b = self.panel()
        (a[0]/"trial"/"entry.json").write_text("{}")
        with self.assertRaisesRegex(ValueError,"manifest"):
            pb.paired(a,b)
        a,b = self.panel()
        (a[0]/"trial"/"burst-01.json").write_text("{}")
        with self.assertRaisesRegex(ValueError,"burst changed"):
            pb.paired(a,b)

        a, b = self.panel()
        trial = b[0]/"trial"
        data = pb.read(trial/"raw.json")
        minimum = pb.read(b[0]/"run.json")["allocation"]["limits"]["min_free_mib"]
        with self.assertRaisesRegex(ValueError, "wrong execution worker"):
            pb.check_bursts(trial, dict(data, worker_pid=data["worker_pid"]+1), minimum)
        data["trial"]["actual_workers"].pop()
        with self.assertRaisesRegex(ValueError, "incomplete timed worker evidence"):
            pb.validate_trial(data["trial"], dict(data["identity"], requests=data["workload"]["requests"]), pb.NEW)
        report = Path(next(iter(pb.read(trial/"gate.json")["reports"])))
        report.write_text("{}")
        with self.assertRaisesRegex(ValueError, "timing reference card changed"):
            pb.paired(a, b)

    def test_divergent_warmup_blocks_ratio(self):
        result = pb.paired(*self.panel(drift=True))
        self.assertEqual(result["status"],"OUTPUT_MISMATCH")
        self.assertEqual(result["candidate_over_c8"],{})
        self.assertFalse(result["hardware_speedup_claim"])
