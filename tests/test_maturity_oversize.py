"""Synthetic receipts and actual CPU shard files. Never issues a device or model qualification."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
import json
import unittest
from unittest.mock import patch

from tools import practical_over_vram as smoke
from tools.entry_probe import compare_deliveries, save, verify_installed_monitor


class PayloadTests(unittest.TestCase):
    def test_actual_bf16_header_and_truncated_or_replaced_bytes(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root/"part.safetensors"
            save(root/"model.safetensors.index.json",dict(weight_map={"weight":path.name}))
            def pack(header):
                wire = json.dumps(header).encode()
                path.write_bytes(len(wire).to_bytes(8,"little")+wire+b"\0"*12)
                return dict(tensors=1,bytes=12,files=[dict(name=path.name,tensors=1,payload_bytes=12,
                            header_sha256=hashlib.sha256(wire).hexdigest())])
            row = dict(dtype="BF16",shape=[2,3],data_offsets=[0,12])
            inventory = pack({"weight":row})
            self.assertEqual(smoke.inventory(root,inventory),dict(bytes=12,tensors=1,shards=1))
            for change in (dict(dtype="F16"),dict(shape=[2,4]),dict(data_offsets=[1,13]),
                           dict(data_offsets=[False,12])):
                with self.subTest(change=change),self.assertRaises(ValueError):
                    smoke.inventory(root,pack({"weight":dict(row,**change)}))
            for size in (0,64*1024**2+1):
                path.write_bytes(size.to_bytes(8,"little"))
                with self.assertRaisesRegex(ValueError,"invalid header"):
                    smoke.inventory(root,inventory)
            pack({"weight":row})
            path.write_bytes(path.read_bytes()[:-1])
            with self.assertRaisesRegex(ValueError,"shard size"):
                smoke.inventory(root,inventory)
            with self.assertRaisesRegex(ValueError,"duplicate"):
                json.loads('{"weight":0,"weight":1}',object_pairs_hook=smoke.fields)
            with self.assertRaisesRegex(ValueError,"unbound"):
                smoke.inventory(root,dict(inventory,files=2*inventory["files"]))


class InstalledEvidence(unittest.TestCase):
    def setUp(self):
        directory=TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root=Path(directory.name)
        self.uid="GPU-11111111-2222-3333-4444-555555555555"
        self.binding=dict(mode="direct", node="synthetic", uuid=self.uid, visible=self.uid, minor="3",
                          policy_sha256="a"*64, session_id="b"*32, sm="sm86", name="test",
                          pci="0000:17:00.0",limits=dict(min_free_mib=2048),
                          authorization=dict(basis="test",host_memory_mib=32768))
        self.actors={k:dict(pid=i+1,start=3*i+1,end=3*i+3)
                     for i,k in enumerate(("binding","cli","http"))}
        save(self.root/"actors.json",self.actors)
        self.rows=[dict(time=3*i+2,gpu=[self.uid,"3","4096","8192","70"],
                        processes=[[self.uid,str(i+1),"4096"]]) for i in range(3)]
        self.rows.append(dict(time=10,gpu=[self.uid,"3","8192","8192","0"],processes=[]))
        self.monitor(self.rows)

    def monitor(self,rows):
        (self.root/"monitor.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))

    def test_both_service_processes_on_the_assigned_device(self):
        self.assertEqual(verify_installed_monitor(self.root,self.binding),8192<<20)
        for change in (lambda x:x[2].update(processes=[]),
                       lambda x:x[2]["processes"][0].__setitem__(0,"foreign"),
                       lambda x:x[2]["processes"][0].__setitem__(1,"2"),
                       lambda x:x[1]["gpu"].__setitem__(1,"7"),
                       lambda x:x[1]["gpu"].__setitem__(2,"1"),
                       lambda x:x[1]["gpu"].__setitem__(3,"9216"),
                       lambda x:x.pop(), lambda x:x.reverse()):
            data=deepcopy(self.rows)
            change(data)
            self.monitor(data)
            with self.assertRaises(RuntimeError):
                verify_installed_monitor(self.root,self.binding)

    def test_middle_sample_alone_cannot_cover_the_cli_and_http_windows(self):
        self.actors["cli"].update(start=10,end=130)
        self.actors["http"].update(start=140,end=260)
        (self.root/"actors.json").write_text(json.dumps(self.actors))
        samples = [dict(self.rows[i],time=s+j) for i,s in ((1,10),(2,140)) for j in range(120)]
        end = dict(self.rows[-1],time=261)
        self.monitor(samples+[end])
        self.assertEqual(verify_installed_monitor(self.root,self.binding),8192<<20)
        for cut in (samples[60::120],samples[26:],samples[:5]+samples[30:],samples[:-24]):
            self.monitor(cut+[end])
            with self.assertRaisesRegex(RuntimeError,"incomplete"):
                verify_installed_monitor(self.root,self.binding)

    def test_installed_oversize_smoke_is_separate_from_numerical_verdict(self):
        manifest=dict(profile="native_practical_sdpa",checkpoint_sha256="d"*64,
                      checkpoint=str(self.root),limits=dict(host_budget_mib=16384))
        req=[dict(prompt_tokens=[1,2],eos_token_ids=[],sampling=dict(max_new_tokens=3))]
        scope="SHARED_ENTRY_SMOKE_ONLY"
        run=dict(scope=scope,allocation=self.binding,uuid=self.uid,manifest=manifest,
                 checkpoint=str(self.root),requests=req)
        cli=dict(identity=dict(profile=manifest["profile"],device="cuda:0",dtype="torch.bfloat16",
                               production_admitted=False,checkpoint_sha256=manifest["checkpoint_sha256"]),
                 results=[dict(status="finished",token_ids=[1,2,3],finish_reason="length")],
                 observation=dict(actual_attention=dict(total_calls=3,fallback_calls=0,pending_calls=0,
                                                        failed_calls=0,unresolved_error_calls=0)))
        http=dict(identity=cli["identity"],rows=[[1,2,3]],finish_reasons=["length"])
        compare=compare_deliveries(req,cli["results"],http,None)
        for name,obj in (("run",run),("cli",cli),("http",http),("headers",{}),
                         ("comparison",dict(compare,scope=scope,qualification=False))):
            save(self.root/(name+".json"),obj)
        with patch("sys.argv",["smoke",str(self.root),str(self.root/"headers.json"),
                               "--checkpoint",str(self.root)]), \
             patch.object(smoke,"inventory",return_value=dict(bytes=9<<30)):
            self.monitor(self.rows[:2] + self.rows[-1:])
            with self.assertRaisesRegex(RuntimeError,"missing installed"):
                smoke.main()
            self.monitor(self.rows)
            target=self.root/"run.json"
            changed=deepcopy(run)
            changed["requests"][0]["sampling"]["max_new_tokens"]=4
            target.write_text(json.dumps(changed))
            with self.assertRaisesRegex(ValueError,"incomplete"):
                smoke.main()
            target.write_text(json.dumps(run))
            smoke.main()
        evidence=smoke.load(self.root/"oversize.json")
        self.assertTrue(evidence["exceeds_card"] and evidence["inference"])
        self.assertFalse(evidence["numerical_qualification"])

class GreedyQualification(unittest.TestCase):
    def test_per_phase_shared_history_and_independent_repetition(self):
        import torch
        from tools.practical_oversize import numerical
        logits = torch.arange(12,dtype=torch.bfloat16).repeat(3,1)
        ref = dict(prompt=[3,1],tokens=[11,11,11], logits=logits)
        candidate = logits.float()
        def score(a=candidate,b=candidate,tokens=ref["tokens"]):
            return numerical(ref,a,b,tokens)
        result = score()
        self.assertTrue(result["practical"] and result["strict_diagnostic"])
        self.assertEqual([m["rows"] for m in result["by_phase"].values()],[1,2])
        self.assertEqual([m["position"] for m in result["positions"]],[1,2,3])
        divergent = candidate.clone()
        divergent[1,2] = 54
        fork = score(divergent,divergent,[11,2,11])
        self.assertEqual(fork["first_divergent_generated_index"],1)
        self.assertEqual(fork["by_phase"]["decode"]["rows"],1)
        self.assertTrue(fork["by_phase"]["prefill"]["practical_pass"])
        self.assertFalse(fork["practical"])
        divergent[0,1] = 40
        early = score(divergent,divergent,[1,2,11])
        self.assertFalse(early["practical"])
        self.assertIsNone(early["by_phase"]["decode"])
        self.assertFalse(score(tokens=[1,2,3])["practical"])
        repeat = candidate.clone()
        repeat[2,0] = -0.
        self.assertFalse(score(b=repeat)["practical"])
        repeat[2,1] = torch.inf
        with self.assertRaisesRegex(ValueError,"nonfinite"):
            score(b=repeat)

    def test_frozen_owner_chunking_page_crossing_and_whole_device_monitor(self):
        from tools.practical_oversize import case_for, actor_evidence
        cfg = dict(limits=dict(max_active=1,max_batch_size=1,prefill_chunk_tokens=7,page_size=16),
                   native=dict(prefill_batch_tokens=7,max_context=21))
        case = case_for(cfg,dict(prompt=list(range(18)),tokens=[5,4,3]))
        self.assertEqual(case["requests"][0]["forced_ids"],[5,4])
        self.assertTrue(case["assertions"]["require_cross_page"] and case["assertions"]["require_chunked_prefill"])
        with self.assertRaisesRegex(ValueError,"context"):
            case_for(cfg,dict(prompt=list(range(19)),tokens=[5,4,3]))
        with self.assertRaisesRegex(ValueError,"explicit prefill"):
            case_for(dict(cfg,native=dict(max_context=21)),dict(prompt=[1,2],tokens=[5,4,3]))
        binding = dict(minor="5",uuid="synthetic",sm="sm86",limits=dict(min_free_mib=2048),
                       issued_at=1000,authorization=dict(expires_at=2000),session_id="isolated")
        card = dict(nvidia_smi_mib=8192)
        actors = [7,9,11]
        from tools.practical_bench import sha
        with TemporaryDirectory() as d:
            folder = Path(d)
            save(folder/"binding.json",binding)
            launches = []
            rows = []
            for label,pid,start in zip(("over-reference","over-ordinary","over-repeat"),actors,(1010,1140,1270)):
                log = folder/(label+".log")
                log.touch()
                save(folder/(label+"-launch.json"),dict(session_id=binding["session_id"],pid=pid,
                     label=label,completed=True,exit_code=0,start=start,end=start+120,log_sha256=sha(log)))
                launches.append(dict(pid=pid,started_ns=(start+1)*10**9,ended_ns=(start+118)*10**9))
                for i in range(120):
                    rows.append(dict(root=pid,at=start+i,sample_start=start+i,uuid="synthetic",minor="5",
                        reading=dict(sm="sm86",compute_mode="Default",util=15,free=4200,total=8192,pids=[pid])))
            def run(samples,proof=launches):
                (folder/"live.jsonl").write_text("".join(json.dumps(r)+"\n" for r in samples))
                return actor_evidence(folder,proof,binding,card)
            self.assertEqual([x["pid"] for x in run(rows)],actors)
            for changed in (rows[:120],list(reversed(rows)),[dict(rows[0],minor="6"),*rows[1:]],
                            rows[60::120],rows[:30]+rows[60:],rows[26:],rows[:-24]):
                with self.assertRaises(ValueError):
                    run(changed)
            for field,val in (("pid",7),("started_ns",0),("ended_ns",1950*10**9)):
                with self.subTest(field=field), self.assertRaises(ValueError):
                    run(rows,[launches[0],dict(launches[1],**{field:val}),launches[2]])
            rows[0]["reading"]["pids"].append(90)
            with self.assertRaisesRegex(ValueError,"conflict"):
                run(rows)

    def test_no_launch_without_grant_and_all_measurements_are_serial(self):
        from tools import practical_launch as launcher
        with TemporaryDirectory() as d:
            root = Path(d)
            source = root/"policy"
            allowance = dict(session_id="a",uuid="synthetic",authorization={})
            paths = dict(out=root, installed_python=root/"venv/python",wheel=root/"dist.whl",
                         over_entry=root/"entry.json",over_requests=root/"requests",over_headers=root/"headers")
            save(paths["over_entry"],dict(checkpoint=str(root),limits=dict(host_budget_mib=32)))
            def launch(binding):
                return launcher.oversize(paths,{},source,{},{},binding,root)
            def record(argv,*,check,env):
                self.assertTrue(check)
                self.assertEqual(env["CUDA_VISIBLE_DEVICES"],"-1")
                if "--report" in argv:
                    save(argv[argv.index("--report")+1],dict(capacity=dict(claim=True)))
            with patch.object(launcher,"supervise") as supervise,patch.object(launcher.subprocess,"run",side_effect=record):
                self.assertEqual(launch(allowance),"NOT_RUN")
                supervise.assert_not_called()
                binding = dict(allowance,session_id="b",authorization=dict(host_memory_mib=32))
                self.assertEqual(launch(binding),"PASS_SINGLE_GREEDY_ONLY")
                self.assertEqual([item.args[-1] for item in supervise.call_args_list],
                                 ["over-reference","over-ordinary","over-repeat","over-vram"])
