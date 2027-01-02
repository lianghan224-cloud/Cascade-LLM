"""Offline checks for the D1 launch and the real pull-credit scheduler."""
from concurrent.futures import ThreadPoolExecutor, TimeoutError
import unittest

from layer_streaming.service import BatchDemandPolicy, StreamingBatchService
from tools import soak_dense_release as soak


class DeliveryRace(unittest.TestCase):
    def test_initial_and_refill_credits_must_arrive_before_work(self):
        # Same ragged token budget and chunk size as the dynamic launch.
        # Request bodies and consumers are separated deliberately to reproduce
        # delayed reads of the HTTP response headers, without opening sockets.
        from tests.test_release_d2 import ReleaseD2
        fixture = ReleaseD2()
        self.addCleanup(fixture.doCleanups)
        _, _, scheduler = fixture.model()
        service = StreamingBatchService(scheduler, pull_delivery=True,
                                        batch_demand_policy=BatchDemandPolicy(20))
        self.addCleanup(service.close)
        requests = [dict(id=str(i), input_ids=[i]*n, max_new_tokens=8)
                    for i,n in enumerate((16,5,9,17), 1)]
        spec = dict(schema="cascade.d3.workload.v1", requests=requests)
        waves = []

        class FirstWave(Exception):
            pass

        def record(row):
            if row["event"] == "wave":
                waves.append(row)
                # This test uses a tiny CPU tiered fixture only for the first
                # cancellation wave. It is ineligible for GPU resource grading.
                raise FirstWave()

        def submit(r):
            req,queue = service.submit_body(dict(prompt_tokens=r["input_ids"], eos_token_ids=[],
                sampling=dict(top_k=1, max_new_tokens=r["max_new_tokens"])),0.,_borrow_for_http=True)
            return r["id"],req.request_id,queue

        def consume(item):
            sample,rid,queue = item
            out = service.collect(rid,_borrowed_queue=queue)
            return dict(out,sample_id=sample,error=None)

        def send(rows, *, refill=False):
            items = [submit(r) for r in rows]
            if not refill:
                return [consume(v) for v in items]
            with ThreadPoolExecutor(max_workers=len(items)+1) as pool:
                try:
                    victim = pool.submit(consume,items[0])
                    with self.assertRaises(TimeoutError, msg="victim ran without any survivor credit"):
                        victim.result(timeout=.4)
                    peers = [pool.submit(consume,item) for item in items[1:]]
                    cancelled = victim.result(timeout=10)
                    self.assertEqual(cancelled["status"], "cancelled")
                    replacement = submit(rows[0])
                    with self.assertRaises(TimeoutError, msg="survivors ran before replacement credit"):
                        peers[0].result(timeout=.4)
                    last = pool.submit(consume,replacement)
                    return [cancelled, *(p.result(timeout=10) for p in peers), last.result(timeout=10)]
                except BaseException:
                    service.close()
                    raise

        with self.assertRaises(FirstWave):
            soak._exercise(None, service, spec, gpu=False, cycles=2, timeout=10,
                           record=record, send_many=send)
        proof = waves[0]["refill_evidence"]
        self.assertIn(proof["replacement"], proof["same_work_item"])
        self.assertTrue(proof["survivors_in_same_work_item"])
        self.assertFalse(service.cleanup_errors or scheduler.requests or service.streams)


class LaunchJoin(unittest.TestCase):
    def setUp(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.binding = dict(sm="sm86", session_id="test-session", uuid="test-device",
                            authorization=dict(expires_at=36000))

    def prepare(self, model):
        from tools.practical_bench import save,sha
        suite = self.root/"inputs"
        src = suite/model/"dynamic"
        src.mkdir(parents=True)
        lengths = [31,16,5,9,17,15,33,2]
        requests = [dict(id=str(i), prompt_ids=[i+1]*n, forced_ids=[3]*12)
                    for i,n in enumerate(lengths)]
        requests[0]["cancel_tick"] = 2
        requests[-1]["admit_tick"] = 3
        case = dict(requests=requests, limits=dict(max_active=6,max_batch_requests=4,max_batch_tokens=24,
                    max_context_tokens=160,page_count=64,page_size=16,prefill_chunk_tokens=15))
        cfg = dict(profile="native_practical_sdpa",checkpoint_sha256="a"*64,
                   native=dict(max_context=160,prefill_batch_tokens=24,sm="sm86",workspace_mib=128),
                   limits=dict(gpu_weight_budget_mib=4096,host_budget_mib=102400,max_active=6,max_batch_size=4,
                               max_queued=32,page_count=64,page_size=16,pinned_budget_mib=512,prefetch_depth=2,
                               prefill_chunk_tokens=15,safety_margin_mib=1024,slots=2,vocab_chunk_mib=4))
        save(src/"case.json", case)
        save(src/"entry.json", cfg)
        index = suite/"inputs.json"
        save(index, {f"{model}/dynamic/{name}":sha(src/name) for name in ("entry.json","case.json")})
        gate = dict(model=model, suite=str(suite), profile=cfg["profile"], checkpoint_sha256=cfg["checkpoint_sha256"],
                    suite_sha256=sha(index), gpu_uuid=self.binding["uuid"],head="h",controller="h",
                    practical_pass=True,identity_pass=True)
        return suite,cfg,gate

    def test_dynamic_inputs_and_plan_fit(self):
        from layer_streaming.attention_target import AttentionTarget
        from layer_streaming.attention.paged.native_varlen_research import NativeVarlenResearchPlan
        from tools.practical_launch import release_command
        from tools.soak_route_proof import release_input
        suite,cfg,gate = self.prepare("qwen")
        for phase in ("soak","d3"):
            cmd = release_command(phase,"qwen",suite,self.root/phase,self.binding,now=1)
            self.assertEqual(cmd[cmd.index("--manifest")+1],suite/"qwen"/"dynamic"/"entry.json")
            entry,spec = release_input(gate,cmd[cmd.index("--workload")+1])
            self.assertEqual(entry,cfg)
            self.assertEqual([len(r["input_ids"]) for r in spec["requests"]], [16,5,9,17])
            lengths = [len(r["input_ids"])+r["max_new_tokens"] for r in spec["requests"]]
            self.assertEqual(sum((n+15)//16 for n in lengths),7)
            self.assertLess(sum((n+15)//16 for n in lengths),cfg["limits"]["page_count"])
            self.assertGreater(max(lengths)-2,cfg["limits"]["page_size"])
        # Host plan only. This creates no tensors, driver queries or GPU capability.
        n = cfg["native"]
        p = NativeVarlenResearchPlan(AttentionTarget(n["sm"]),device_index=0,
            provider=cfg["profile"],geometry=(32,8,128),page_size=16,max_batch_requests=4,
            max_visible_length=n["max_context"],max_prefill_tokens=15,
            max_prefill_batch_tokens=n["prefill_batch_tokens"],workspace_bytes=n["workspace_mib"]<<20)
        self.assertEqual(p.execution.operator_shape("decode",4),(1,4))
        self.assertLessEqual(p.execution.decode_required_bytes,p.execution.decode_reserved_bytes)
        with self.assertRaisesRegex(ValueError, "workload"):
            release_input(gate,suite/"qwen"/"dynamic"/"case.json")
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            release_input(dict(gate,checkpoint_sha256="other"),self.root/"d3"/"workload.json")
        with (suite/"qwen"/"dynamic"/"entry.json").open("a") as f:
            f.write(" ")
        with self.assertRaisesRegex(ValueError,"changed release"):
            release_input(gate,self.root/"d3"/"workload.json")

    def test_drains_are_linked_to_source_workload_device_and_live_session(self):
        # Temporary diagnostic inputs only. No GPU verdict can be issued by
        # finalize_evidence, even when the serialized measurements are coherent.
        import json
        from layer_streaming.resource_accounting import OWNERS
        from tools.d3_observe import digest
        from tools.practical_launch import release_command
        from tools.soak_route_proof import finalize_evidence,release_input
        suite,cfg,gate = self.prepare("llama")
        release_command("soak","llama",suite,self.root/"soak",self.binding,now=1)
        workload = self.root/"soak"/"workload.json"
        _,spec = release_input(gate,workload)
        entry = dict(profile=cfg["profile"],native=cfg["native"],device="cuda:0",
                     configured_limits=cfg["limits"],checkpoint_sha256=cfg["checkpoint_sha256"])
        entry["plan_sha256"] = digest(entry)
        card = dict(uuid=self.binding["uuid"],physical_vram_bytes=800,cuda_visible_bytes=800)
        runtime = dict(device_type="cuda",card=card)
        source = dict(git=["h","tree"],dirty=[],source_sha256="test",driver_sha256="test")
        rows = [dict(event="identity",workload=spec,entry=entry,runtime=runtime,**source),
                dict(event="warmup_complete")]
        drains = []
        owners = 32
        for i in range(9):
            if i:
                for j in range(32):
                    cut = j%2 == 0
                    ids = ["1","2","3","4"] + (["1"] if cut else [])
                    requests = [[k,owners+j+1,"cancelled" if cut and j==0 else "finished",[4]]
                                for j,k in enumerate(ids)]
                    rows.append(dict(event="wave",cut=cut,requests=requests))
                    owners += len(ids)
            snap = dict(schema="cascade.d1.snapshot.v1",device="cuda:0",scheduler="open",time=i*3600,
                        ownership=dict.fromkeys(OWNERS,0),kv=dict(reserved_request_pages=0,live_bytes=0),
                        rss=2000,estimate=dict(gpu_total_bytes=200),card=dict(device_total=800,device_used=100),
                        allocator=dict(active=32,reserved=64,peak_active=48,peak_reserved=128),
                        persistent_allocations=dict(resident=2,transfers=2,workspace=2,kv=2),
                        run_identity=dict(entry=entry,hardware=card,source=source),
                        route_evidence=dict(owners=owners,setup=dict(session_id=self.binding["session_id"],
                                                                    runtime_digest=digest(runtime))))
            drains.append(snap)
            rows.append(dict(event="drain",snapshot=snap))
        rows.append(dict(event="finished",status="GPU_SOAK_PASS",drains=drains,
                         counters=dict(submitted=1152,finished=1024,cancelled=128,failed=0,
                                       replacements=128,cross_page=1,mixed_lengths=1)))
        path = self.root/"synthetic-only.jsonl"

        def check(data, binding=self.binding):
            path.write_text("".join(json.dumps(x)+"\n" for x in data))
            return finalize_evidence(path,gate=gate,binding=binding,workload=workload)

        self.assertIsNone(check(rows))
        for edited in (dict(session_id="other"),dict(uuid="other"),dict(sm="sm89")):
            with self.assertRaises(ValueError):
                check(rows,dict(self.binding,**edited))
        with self.assertRaises(ValueError):
            check(rows[:-2]+rows[-1:])
        with self.assertRaises(ValueError):
            check([dict(rows[0],workload={}),*rows[1:]])
        with self.assertRaises(ValueError):
            check([rows[-1]])
        with self.assertRaises(ValueError):
            check([*rows,dict(event="failure")])
