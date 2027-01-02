"""Pure CPU fixtures: no real device, scheduler, subprocess, or signal."""
from copy import deepcopy
import json
import os
from pathlib import Path
import signal
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from tools import practical_launch as launch
from tools import practical_device as device


A = "GPU-11111111-2222-3333-4444-555555555555"
B = A[:-1]+"6"
NAME = "GPU fixture"
CARDS = {"7":dict(minor="7",uuid=A,pci="00000000:01:00.0",name=NAME),
         "2":dict(minor="2",uuid=B,pci="00000000:02:00.0",name=NAME)}
IDLE = dict(free=24448,total=24576,util=0,compute_mode="Default",sm="sm86",pids=[])


def sample(left=None,right=None):
    return deepcopy(CARDS), {"7":dict(IDLE,**(left or {})), "2":dict(IDLE,**(right or {}))}


class LaunchTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.evidence = self.root/"permit"
        self.evidence.write_text("synthetic permission in a unit test only")
        self.auth = dict(basis="unit fixture",allow_direct=True,unmanaged_host=True,
                         uuids="unallocated",evidence="permit",evidence_sha256=launch.digest(self.evidence))
        self.site = dict(schema="cascade.native.site.v1",mode="direct",scheduler=dict(kind="none"),
                         node=device.node_name(),gpu_name=NAME,sm="sm86",authorization=self.auth)
        self.path = self.root/"site.json"
        launch.save(self.path,self.site)
        self.record = self.root/"samples.jsonl"
        search = patch.object(launch.shutil,"which",return_value=None)
        self.which = search.start()
        self.addCleanup(search.stop)

    def choose(self,samples,env=None):
        with patch.object(launch,"sample",side_effect=samples), patch.object(launch.time,"sleep"):
            return launch.select(self.site,self.root,env or {},self.record)

    def test_direct_continuous_idle_and_uuid_intersection(self):
        candidate = self.choose([sample(),sample(left={"pids":[5]}),sample()])
        self.assertEqual((candidate["uuid"],candidate["visible"],candidate["minor"]),(B,B,"2"))
        self.assertIsNone(candidate["scheduler"])
        self.assertNotIn("evidence",candidate["authorization"])
        self.assertEqual(len(self.record.read_text().splitlines()),3)
        with self.assertRaisesRegex(ValueError,"continuously idle"):
            self.choose([sample(),sample(left={"util":1}),sample()],dict(CUDA_VISIBLE_DEVICES=A))
        with self.assertRaisesRegex(ValueError,"continuously idle"):
            self.choose([sample()]*3,dict(CUDA_VISIBLE_DEVICES=A,NVIDIA_VISIBLE_DEVICES=B))

    def test_unallocated_means_no_scheduler_holds_and_no_stale_environment(self):
        self.site["scheduler"] = dict(kind="slurm")
        with patch("tools.practical_slurm.blocked_minors",return_value={"2"}):
            result = self.choose([sample()]*3)
            self.assertEqual(result["uuid"],A)
            self.auth["uuids"] = [B]
            with self.assertRaisesRegex(ValueError,"idle"):
                self.choose([sample()]*3)
        for key in ("SLURM_JOB_ID","SLURM_JOB_GPUS","SLURM_STEP_GPUS"):
            with self.assertRaisesRegex(ValueError,"scheduled"):
                self.choose([],{key:"1"})

    def test_rental_requires_unexpired_lease_and_scope(self):
        self.site["mode"] = "rental"
        with self.assertRaisesRegex(ValueError,"rental end"):
            launch.policy(self.site,self.root,{},10)
        self.auth.update(starts_at=10,expires_at=20,uuids=[A])
        auth = launch.policy(self.site,self.root,{},10)
        self.assertEqual(launch.permitted(self.site,auth,{},CARDS),{"7":(A,None)})
        for now in (9,20,100):
            with self.assertRaisesRegex(ValueError,"validity"):
                launch.policy(self.site,self.root,{},now)
        for value in ("",A[:12],[],[A[:12]],"any"):
            self.auth["uuids"] = value
            with self.assertRaisesRegex(ValueError,"scope"):
                launch.policy(self.site,self.root,{},11)

    def test_misconfiguration_cannot_default_to_direct(self):
        for changes in (dict(schema="bad"),dict(mode="auto"),dict(node="NOT.THIS.HOST"),
                        dict(mode="slurm"),dict(scheduler={"kind":"wrong"}),
                        dict(limits=dict(idle_samples=2)),dict(limits=dict(min_free_mib=0)),
                        dict(limits=dict(max_idle_used_mib=513)),dict(limits={"typo":0})):
            with self.assertRaises(ValueError):
                launch.policy(dict(self.site,**changes),self.root,{},1)
        for changes in (dict(basis=" "),dict(allow_direct=1),dict(unmanaged_host=False),
                        dict(evidence=None),dict(expires_at=True)):
            with self.assertRaises(ValueError):
                launch.policy(dict(self.site,authorization=dict(self.auth,**changes)),self.root,{},1)
        for env in (dict(CUDA_VISIBLE_DEVICES="-1"),dict(CUDA_VISIBLE_DEVICES=""),
                    dict(NVIDIA_VISIBLE_DEVICES="void")):
            with self.assertRaisesRegex(ValueError,"masked"):
                self.choose([],env)
        self.evidence.write_text("different")
        with self.assertRaisesRegex(ValueError,"evidence"):
            self.choose([])

    def test_scheduler_cannot_be_disclaimed_on_managed_host(self):
        self.which.return_value = "synthetic"
        for rc,err in ((0,""),(1,"unavailable")):
            with patch.object(subprocess,"run",return_value=SimpleNamespace(returncode=rc,stderr=err,stdout="")):
                with self.assertRaisesRegex(ValueError,"scheduler"):
                    self.choose([])

    def test_scheduled_mode_preserves_assigned_selector(self):
        self.site.update(mode="slurm",scheduler=dict(kind="slurm"),authorization=dict(basis="fixture"))
        env = dict(SLURM_JOB_ID="15",CUDA_VISIBLE_DEVICES="0")
        with patch("tools.practical_slurm.assigned",return_value=dict(minor="7",job="15")) as call:
            candidate = self.choose([sample()]*3,env)
            self.assertEqual((candidate["uuid"],candidate["visible"]),(A,"0"))
            self.assertEqual(call.call_count,3)
            with self.assertRaisesRegex(ValueError,"idle"):
                self.choose([sample(left=dict(free=19321))]*3,env)
            with self.assertRaisesRegex(ValueError,"container"):
                self.choose([sample()]*3,dict(env,NVIDIA_VISIBLE_DEVICES=B))
            self.site["authorization"]["uuids"]=[B]
            with self.assertRaisesRegex(ValueError,"outside authorization"):
                self.choose([sample()]*3,env)
        with self.assertRaisesRegex(ValueError,"Slurm"):
            self.choose([])

    def test_device_and_pressure_filters_all_samples(self):
        for reading in (dict(sm="sm89"),dict(pids=[8]),dict(util=1),dict(free=24000),
                        dict(free=25000),dict(compute_mode="Prohibited")):
            with self.assertRaisesRegex(ValueError,"idle"):
                self.choose([sample(),sample(reading,reading),sample()])
        swapped = sample()
        swapped[0]["2"]["uuid"] = A[:-1]+"7"
        swapped[0]["7"]["pci"] = "0000:09:00.0"
        with self.assertRaisesRegex(ValueError,"idle"):
            self.choose([sample(),swapped,sample()])

    def test_graphics_and_compute_processes_are_both_observed(self):
        xml = ("<root><gpu><uuid>"+A+"</uuid><minor_number>7</minor_number><product_name>GPU</product_name>"
               "<pci><pci_bus_id>0000:01:00.0</pci_bus_id></pci><processes><process_info><pid>41</pid>"
               "</process_info></processes></gpu></root>")
        with patch.object(subprocess,"check_output",side_effect=[xml,
                 A+", 8.6, 24448, 24576, 0, Default\n",A+", 42\n"+A+", 41\n"]):
            devices,readings = launch.sample(A)
        self.assertEqual(devices["7"]["uuid"],A)
        self.assertEqual(readings["7"]["pids"],[41,42])

    def test_live_record_owner_heartbeat_and_binding(self):
        binding = dict(self.choose([sample()]*3,dict(CUDA_VISIBLE_DEVICES=A)),
                       schema="cascade.native.device.v1",session_id="a"*32,policy_sha256=launch.digest(self.path),
                       uid=self.path.stat().st_uid,issued_at=1)
        path = self.root/"binding.json"
        launch.save(path,binding)
        path.chmod(0o600)
        env = dict(CASCADE_DEVICE_BINDING=str(path),CASCADE_DEVICE_SHA256=launch.digest(path),
                   CASCADE_GPU_AUTHORIZED="yes",ALLOCATED_GPU_UUID=A,CUDA_VISIBLE_DEVICES=A)
        pulse = path.with_suffix(".live")
        with patch.object(os,"getuid",return_value=binding["uid"],create=True):
            with patch.object(Path,"stat",autospec=True,side_effect=self._private_stat()):
                with self.assertRaisesRegex(ValueError,"heartbeat"):
                    device.active(env)
                pulse.touch()
                self.assertEqual(device.active(env),binding)
                for delta in (dict(CUDA_VISIBLE_DEVICES=B),dict(ALLOCATED_GPU_UUID=B),
                              dict(CASCADE_DEVICE_SHA256="b"*64),dict(NVIDIA_VISIBLE_DEVICES="void")):
                    with self.assertRaises(ValueError):
                        device.active(dict(env,**delta))
                os.utime(pulse,(1,1))
                with self.assertRaisesRegex(ValueError,"heartbeat"):
                    device.active(env)
                pulse.touch()
                path.write_text("{}")
                with self.assertRaisesRegex(ValueError,"changed"):
                    device.active(env)

    def _private_stat(self):
        # Windows chmod does not express Unix permission bits.
        stat = Path.stat
        def fn(p,*a,**kw):
            info = stat(p,*a,**kw)
            if os.name=="nt" and p.name=="binding.json":
                return SimpleNamespace(st_uid=info.st_uid,st_mode=info.st_mode & ~0o077)
            return info
        return fn

    def test_conflict_and_driver_change_stop_only_our_group(self):
        binding = dict(CARDS["7"],sm="sm86",limits=device.limits({}))
        for bad in (dict(free=2047),dict(sm="sm89"),dict(pids=[5001]),dict(compute_mode="Prohibited")):
            values = {"7":dict(IDLE,**bad)}
            with patch.object(launch,"sample",return_value=({"7":CARDS["7"]},values)), \
                    patch.object(launch,"owns_process",return_value=False), self.assertRaises(ValueError):
                launch.monitor(binding,self.record,9001)
        binding["session_id"] = "a"*32
        child = Mock(pid=9001, returncode=-signal.SIGTERM)
        child.poll.return_value = None
        with patch.object(launch,"active",return_value=binding),patch.object(launch,"recheck"), \
                patch.object(subprocess,"Popen",return_value=child) as start, \
                patch.object(launch,"monitor",side_effect=ValueError("foreign compute process")), \
                patch.object(os,"killpg",create=True) as kill, self.assertRaisesRegex(ValueError,"foreign"):
            launch.supervise(["fixture"],self.site,self.path,{},{},binding,self.root,"cancel")
        self.assertTrue(start.call_args.kwargs["start_new_session"])
        kill.assert_called_once_with(9001,signal.SIGTERM)
        child.wait.assert_called_once()
        self.assertFalse((self.root/"binding.live").exists())
        evidence = launch.load(self.root/"cancel-launch.json")
        self.assertFalse(evidence["completed"])
        self.assertEqual(evidence["exit_code"], -signal.SIGTERM)
        self.assertEqual(evidence["session_id"],binding["session_id"])

    def test_prelaunch_rechecks_allocation_and_policy(self):
        binding = dict(self.choose([sample()]*3,dict(CUDA_VISIBLE_DEVICES=A)),policy_sha256=launch.digest(self.path))
        with patch.object(launch,"sample",return_value=sample(left=dict(util=1))):
            with self.assertRaisesRegex(ValueError,"no longer idle"):
                launch.recheck(self.site,self.path,{},binding,before=True)
        self.path.write_text(json.dumps(dict(self.site,sm="sm89")))
        with self.assertRaisesRegex(ValueError,"policy changed"):
            launch.recheck(self.site,self.path,{},binding)

    def test_numeric_visibility_is_not_reinterpreted_as_an_index(self):
        env = dict(CUDA_VISIBLE_DEVICES="4")
        self.assertIsNone(launch.direct_visible(env,A,"unallocated"))
        self.assertIsNone(launch.direct_visible(env,A,[B]))
        self.assertEqual(launch.direct_visible(env,A,[A]),"4")
        self.assertIsNone(launch.direct_visible(dict(CUDA_VISIBLE_DEVICES="1,3"),A,[A]))
        self.assertEqual(launch.direct_visible(dict(CUDA_VISIBLE_DEVICES=B+","+A),A,[A]),A)

    def test_no_cuda_context_before_driver_identity(self):
        from tools import qualify_generic_decode as entry
        binding = dict(CARDS["7"])
        handle = Mock()
        handle.cuInit.return_value = 0
        def count(p):
            p._obj.value=1
            return 0
        handle.cuDeviceGetCount.side_effect = count
        proof = dict(gpu_uuid=A[4:].replace("-",""),pci="0000:01:00.0")
        with patch("ctypes.CDLL",return_value=handle), \
                patch.object(entry,"gpu_driver_id",return_value=proof):
            device.visible_identity(binding)
            for changes in (dict(uuid=B),dict(pci="0000:02:00.0")):
                with self.assertRaisesRegex(ValueError,"selector"):
                    device.visible_identity(dict(binding,**changes))
            handle.cuInit.return_value = 1
            with self.assertRaisesRegex(ValueError,"visible"):
                device.visible_identity(binding)

    def test_selector_adapter_cannot_modify_or_broaden_frozen_build(self):
        from tools import qualify_generic_decode as entry
        before = entry.gpu
        binding = dict(CARDS["7"],visible=A,sm="sm86")
        torch = SimpleNamespace(__version__="2.4.1+cu121",version=SimpleNamespace(cuda="12.1"),
                                cuda=Mock(),device=lambda s:s)
        torch.cuda.device_count.return_value=1
        torch.cuda.get_device_capability.return_value=(8,6)
        torch.cuda.get_device_name.return_value=NAME
        target = SimpleNamespace(sm="sm86",matches=lambda x: x==(8,6))
        proof = dict(gpu_uuid=A[4:].replace("-",""),pci="0000:01:00.0")
        root=Path(entry.__file__).resolve().parents[1]
        frozen="f277da2637e8ab55e582ae5691781c31ff32a25d"
        with patch.dict(os.environ,{"CUDA_VISIBLE_DEVICES":A}), \
                patch.object(device,"active",return_value=binding), \
                patch.object(subprocess,"check_output",side_effect=["bad",frozen,b"dirty",frozen,b""]), \
                patch.object(entry,"gpu_driver_id",return_value=proof):
            for _ in range(2):
                with self.assertRaisesRegex(ValueError,"pristine"):
                    with device.frozen_admission(True,root):
                        self.fail("accepted modified checkout")
            with device.frozen_admission(True,root):
                self.assertEqual(entry.gpu(torch,target),"cuda:0")
                self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"],A)
                with patch.dict(proof,{"pci":"0000:02:00.0"}),self.assertRaisesRegex(ValueError,"CUDA device"):
                    entry.gpu(torch,target)
                torch.__version__="wrong"
                with self.assertRaisesRegex(ValueError,"Torch"):
                    entry.gpu(torch,target)
            self.assertIs(entry.gpu,before)

    def test_retirement_requires_known_owner_and_fresh_clear_sample(self):
        binding = dict(CARDS["7"],sm="sm86",limits=device.limits({}))
        def reading(pids):
            return {"7":CARDS["7"]},{"7":dict(IDLE,pids=pids)}
        with patch.object(launch,"owns_process",return_value=False):
            for new,previous in (([],set()),([881],{881}),([882],{881})):
                with patch.object(launch,"sample",side_effect=[reading([881]),reading(new)]), \
                        patch.object(Path,"stat",side_effect=FileNotFoundError),self.assertRaisesRegex(ValueError,"foreign"):
                    launch.monitor(binding,self.record,22,previous)
            with patch.object(launch,"sample",side_effect=[reading([881]),reading([])]), \
                    patch.object(Path,"stat",side_effect=FileNotFoundError):
                self.assertEqual(launch.monitor(binding,self.record,22,{881}),set())
            with patch.object(launch,"sample",return_value=reading([881])), \
                    patch.object(Path,"stat",return_value=object()),self.assertRaisesRegex(ValueError,"foreign"):
                launch.monitor(binding,self.record,22,{881})

    def test_private_launch_collision(self):
        if os.name=="nt":
            # Windows is a development host. Exercise the guard via a file-lock transcript.
            import sys
            lock = SimpleNamespace(LOCK_EX=2,LOCK_NB=4,flock=Mock(side_effect=BlockingIOError))
            real = Path.stat
            def meta(p,*a,**kw):
                old = real(p,*a,**kw)
                return SimpleNamespace(st_uid=old.st_uid,st_mode=old.st_mode & ~0o077)
            with patch.dict(sys.modules,{"fcntl":lock}),patch.object(os,"getuid",return_value=0,create=True), \
                    patch.object(Path,"stat",new=meta), self.assertRaisesRegex(ValueError,"already"):
                with launch.exclusive_launch(A,self.root/"locks"):
                    self.fail("collision accepted")
        else:
            with launch.exclusive_launch(A,self.root/"locks"):
                with self.assertRaisesRegex(ValueError,"already"):
                    with launch.exclusive_launch(A,self.root/"locks"):
                        self.fail("collision accepted")
                with launch.exclusive_launch(B,self.root/"locks"):
                    pass
            with launch.exclusive_launch(A,self.root/"locks"):
                pass

    def test_wheel_source_sets_and_bytes_are_symmetric(self):
        import layer_streaming
        from tools.qualify_release_d2 import wheel_pin
        from zipfile import ZipFile
        expected = {"layer_streaming/__init__.py":b"", "tools/reference.py":b"version = 1\n"}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name,data in expected.items():
                (root/name).parent.mkdir()
                (root/name).write_bytes(data)
            with patch.object(layer_streaming,"__file__",str(root/"layer_streaming/__init__.py")):
                for i,payload in enumerate((expected,{"layer_streaming/__init__.py":b""},
                            dict(expected,**{"tools/reference.py":b"changed"}),
                            dict(expected,**{"stale.py":b""}))):
                    package = root/f"{i}.whl"
                    with ZipFile(package,"x") as z:
                        for name,data in payload.items():
                            z.writestr(name,data)
                    with self.subTest(version=i):
                        if not i:
                            self.assertEqual(wheel_pin(package)["checked_python_files"],len(expected))
                        else:
                            with self.assertRaisesRegex(ValueError,"wheel"):
                                wheel_pin(package)

    def test_server_is_reaped_if_client_times_out(self):
        from tools import entry_probe
        server,client = Mock(pid=1001), Mock(pid=2001)
        server.poll.return_value = client.poll.return_value = None
        client.wait.side_effect = [subprocess.TimeoutExpired("fixture",2),-9]
        with patch.object(os,"killpg",create=True) as kill:
            entry_probe.stop_owned(server,client)
        kill.assert_called_once_with(server.pid,signal.SIGTERM)
        server.wait.assert_called_once()
        client.kill.assert_called_once()
        self.assertEqual(client.wait.call_count,2)

    def test_installed_generation_keeps_duplicate_prompts_separate(self):
        from tools.entry_probe import expected_tokens
        specs = [dict(id=k,prompt_ids=[1,2],forced_ids=[9]) for k in ("a","b")]
        req = [dict(prompt_tokens=[1,2],sampling=dict(max_new_tokens=2)) for _ in specs]
        hf = {"a":dict(tokens=[5,5]),"b":dict(tokens=[6,7])}
        case = dict(requests=specs)
        self.assertEqual(expected_tokens(case,req,hf),[[5,5],[6,7]])
        req[1]["prompt_tokens"]=[1]
        with self.assertRaises(RuntimeError):
            expected_tokens(case,req,hf)

    def test_installed_smoke_is_bound_to_the_ordinary_output(self):
        panel,capture = self.root/"panel", self.root/"record"
        panel.mkdir()
        (capture/"score").mkdir(parents=True)
        launch.save(panel/"case.json",{"requests":[{"id":"a"}]})
        launch.save(panel/"entry.json",{"name":"fixture"})
        path = capture/"score"/"report.json"
        launch.save(path,dict(service_quality=dict(eligible=True),
                natural_by_role={"free-ordinary":{"a":dict(candidate_tokens=[1,2],hf_tokens=[1,3])}},
                entry_sha256=launch.digest(panel/"entry.json"),case_sha256=launch.digest(panel/"case.json")))
        launch.save(capture/"complete.json",dict(status="PASS",report_sha256=launch.digest(path)))
        for i in (2,4):
            out=self.root/str(i)
            out.mkdir()
            launch.save(out/"http.json",dict(rows=[[1,i]]))
            launch.save(out/"comparison.json",dict(cli_http_equal=True,hf_equal=False))
            if i==2:
                launch.check_installed(panel,capture,out)
            else:
                with self.assertRaisesRegex(ValueError,"ordinary"):
                    launch.check_installed(panel,capture,out)
            self.assertEqual(launch.load(out/"validated_outputs.json")["ordinary_equal"],i==2)
