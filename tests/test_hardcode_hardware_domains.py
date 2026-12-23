"""CPU decision and fault-injection tests; no CUDA calls."""
import json
from io import BytesIO, StringIO
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
from layer_streaming import device_domains as dom
from layer_streaming.hardware.detector import architecture_for_compute_capability
from layer_streaming.entry_manifest import command_main
from layer_streaming.providers.generic_cuda import nvrtc, module_cache
from layer_streaming.providers.cutlass.provider import CutlassW8A16Provider
from layer_streaming.providers.cutlass.artifact import ArtifactReceipt
from layer_streaming.providers.sm86.paged_attention import SM86PagedKVKernelBackend, SM86PagedAttentionBackend

class HardwareDomains(unittest.TestCase):
    def test_physical_entry_release_distinct(self):
        for sm,paged,dense in [('sm80',1,0),('sm86',1,1),('sm89',1,1),('sm90',1,0),('sm99',0,0)]:
            for scope,want in [('paged_operator',paged),('d2_probe',paged),('dense_research',dense),('release',0)]:
                self.assertEqual(dom.device_decision(sm,scope).allowed,want)
        with patch.dict(dom._DOMAINS,sm99=dom.DeviceDomain(True,False,False)):
            self.assertEqual(architecture_for_compute_capability(9,9),'sm99')
            self.assertTrue(dom.device_decision('sm99','d2_probe').allowed)
            self.assertFalse(dom.device_decision('sm99','dense_research').allowed)
            self.assertFalse(dom.device_decision('sm99','release').allowed)

    def test_three_entry_commands_deny_unqualified_release(self):
        spec={'schema':'cascade.entry.v1','intent':'production','checkpoint':'/no-weights'}
        with tempfile.TemporaryDirectory() as tmp, patch('layer_streaming.entry_manifest.capture',side_effect=AssertionError):
            f=Path(tmp)/'m.json'
            for profile in ('native_varlen_research','generic_cuda','cpu_dense_reference'):
                f.write_text(json.dumps(dict(spec,profile=profile)))
                for cmd in ('run','serve','benchmark'):
                    extra=[] if cmd=='serve' else ['--requests',str(f),'--output',str(f.parent/'out')]
                    with redirect_stderr(StringIO()) as err:
                        self.assertEqual(command_main(cmd,['--execution-manifest',str(f),*extra]),2)
                    self.assertIn('no approved production execution identity',err.getvalue())
        for cls in (SM86PagedAttentionBackend,SM86PagedKVKernelBackend):
            self.assertEqual(cls().capability().qualification_status,'compiled')

    def test_loaded_artifact_not_display_label(self):
        p=object.__new__(CutlassW8A16Provider);p._library=object();p._run=object()
        p._verified_fd=BytesIO();p.artifact=ArtifactReceipt('a'*64,80,2,'fixture',12)
        p.provider_version=2
        p._loaded=(p._library,p._run,p._verified_fd,p.artifact,2,p.name)
        p.provider_name='arbitrary display'
        self.assertEqual(p.loaded_provider_bindings(),(('cutlass_w8a16_sm80_abi2','fused_w8a16',2,'sm80'),))
        for k,v in (('_library',object()),('_run',object()),('_verified_fd',BytesIO()),
                ('artifact',ArtifactReceipt('b'*64,80,2,'fixture',12)),('provider_version',3),('name','wrong')):
            with patch.object(p,k,v),self.assertRaisesRegex(RuntimeError,'stale'):
                p.loaded_provider_bindings()
        p._verified_fd.close()
        with self.assertRaisesRegex(RuntimeError,'stale'):p.loaded_provider_bindings()

    def test_context_concurrency_device_recreate_close(self):
        owners={0:(11,0,1),1:(11,1,2)}; cache=nvrtc.ContextModules()
        factory=Mock(side_effect=lambda owner:Mock(owner=owner))
        with patch.object(module_cache,'context_identity',side_effect=owners.__getitem__):
            with ThreadPoolExecutor(max_workers=4) as pool:
                out=list(pool.map(lambda _:cache.get(0,('sm86',1),factory),range(20)))
            self.assertTrue(all(o is out[0] for o in out))
            b=cache.get(1,('sm86',1),factory)
            self.assertIsNot(b,out[0]);self.assertEqual(factory.call_count,2)
            owners[0]=(11,0,9)
            with self.assertRaisesRegex(nvrtc.NVRTCError,'changed'):cache.get(0,('sm86',1),factory)
            with self.assertRaisesRegex(nvrtc.NVRTCError,'foreign'):cache.close_current(0)
            owners[0]=(11,0,1)
            out[0].close.side_effect=[RuntimeError('quiesce'),None]
            with self.assertRaisesRegex(RuntimeError,'quiesce'):cache.close_current(0)
            self.assertIs(cache.get(0,('sm86',1),factory),out[0])
            cache.close_current(0);cache.close_current(0)
            self.assertEqual(out[0].close.call_count,2);b.close.assert_not_called()
            owners[0]=(11,0,9);self.assertIsNot(cache.get(0,('sm86',1),factory),out[0])
            cache.close_current(0);cache.close_current(1);self.assertFalse(cache._entries)

    def test_driver_ordinal_and_lifetime(self):
        import ctypes
        drv=Mock()
        def put(ptr,ctype,value):
            ctypes.cast(ptr,ctypes.POINTER(ctype))[0]=value;return 0
        drv.cuCtxGetCurrent.side_effect=lambda p:put(p,ctypes.c_void_p,1234)
        drv.cuCtxGetDevice.side_effect=lambda p:put(p,ctypes.c_int,1)
        drv.cuCtxGetId.side_effect=lambda c,p:put(p,ctypes.c_ulonglong,9001)
        with patch.object(module_cache,'_context_driver',return_value=drv):
            self.assertEqual(nvrtc.context_identity(1)[1:],(1,9001))
            with self.assertRaises(nvrtc.NVRTCError):nvrtc.context_identity(0)
            drv.cuCtxGetId.side_effect=None;drv.cuCtxGetId.return_value=7
            with self.assertRaises(nvrtc.NVRTCError):nvrtc.context_identity(1)

    def test_foreign_context_never_launches_or_unloads(self):
        import ctypes, threading
        m=object.__new__(nvrtc.CUDAKernelModule);m._owner=(11,0,1)
        m._lock=threading.RLock();m._cuda=Mock();m._module=ctypes.c_void_p(1)
        m._functions={'k':ctypes.c_void_p(2)}
        with patch.object(nvrtc,'context_identity',return_value=(11,0,9)):
            with self.assertRaises(nvrtc.NVRTCError):m._check_owner()
            with self.assertRaises(nvrtc.NVRTCError):m.close()
        m._cuda.cuLaunchKernel.assert_not_called();m._cuda.cuModuleUnload.assert_not_called()

    def test_both_wrappers_call_context_cache(self):
        # CPU guard forbids invoking the CUDA wrapper; verify the actual
        # wiring statically. Device/owner/cache behavior is tested above.
        import ast, inspect, textwrap
        from layer_streaming.providers.generic_cuda import lm_head,paged_attention
        for cls in (lm_head.DeterministicCUDALMHead,paged_attention.GenericCUDAPagedKVKernelBackend):
            self.assertIsInstance(cls._modules,nvrtc.ContextModules)
            body=ast.parse(textwrap.dedent(inspect.getsource(cls._module)))
            names=[ast.unparse(node.func) for node in ast.walk(body) if isinstance(node,ast.Call)]
            self.assertTrue(any(n.endswith('._modules.get') for n in names),names)
            self.assertIn('CUDAKernelModule',names)
            self.assertTrue(any(isinstance(n,ast.Lambda) and n.args.args[0].arg=='owner' and
                isinstance(n.body,ast.Call) and ast.unparse(n.body.args[-1])=='owner' for n in ast.walk(body)))

    def test_submission_and_close_are_serialized_and_failures_quarantine(self):
        import ctypes,threading
        from layer_streaming.providers.generic_cuda.module_cache import ModuleLifecycle
        m=object.__new__(nvrtc.CUDAKernelModule);m._owner=(11,0,1)
        m._lifecycle=ModuleLifecycle();m._module=ctypes.c_void_p(1);m._functions={'k':object()}
        m._cuda=Mock();order=[];inside=threading.Event();release=threading.Event();closing=threading.Event()
        def queued_submit():
            order.append('submit');inside.set()
            if not release.wait(5):raise AssertionError('missing release')
            order.append('submitted')
        def drain():
            order.append('sync');return 0
        def unload(handle):
            order.append('unload');return 0
        m._cuda.cuCtxSynchronize.side_effect=drain;m._cuda.cuModuleUnload.side_effect=unload
        def close():
            closing.set();m.close()
        with patch.object(nvrtc,'context_identity',return_value=m._owner), ThreadPoolExecutor(max_workers=2) as pool:
            f=pool.submit(m._lifecycle.submit,queued_submit)
            self.assertTrue(inside.wait(3));c=pool.submit(close);self.assertTrue(closing.wait(3))
            release.set();f.result(5);c.result(5);m.close()
            self.assertEqual(order,['submit','submitted','sync','unload'])
            with self.assertRaises(nvrtc.NVRTCError):m._lifecycle.submit(lambda:self.fail('late submit'))
        q=ModuleLifecycle()
        with self.assertRaisesRegex(RuntimeError,'unproven'):q.close(Mock(side_effect=RuntimeError('unproven')))
        with self.assertRaises(nvrtc.NVRTCError):q.submit(lambda:self.fail('failed close reused'))
        fin=Mock();q.close(fin);q.close(fin);fin.assert_called_once()

    def test_missing_context_id_refuses_without_fallback(self):
        from types import SimpleNamespace
        fake=SimpleNamespace(cuCtxGetCurrent=Mock(),cuCtxGetDevice=Mock())
        module_cache._context_driver.cache_clear()
        with patch.object(module_cache.ctypes,'CDLL',return_value=fake):
            with self.assertRaisesRegex(nvrtc.NVRTCError,'cuCtxGetId'):
                module_cache.context_identity(0)
        module_cache._context_driver.cache_clear()

    def test_pinned_fa2_and_explicit_legacy_soak_domains(self):
        # Physical NVRTC SM89 support must not broaden the pinned third-party FA2 path.
        from layer_streaming.attention.paged.flash2_physical import DIRECT_FA2_TARGET
        from layer_streaming.attention.paged.flash2_bf16 import Flash2PagedBF16
        from layer_streaming.attention.paged.dispatcher import default_paged_registry,legacy_named_paged_backends
        from layer_streaming.device_domains import device_decision
        from tools.soak_kv_v1 import parse_args
        import contextlib,io,sys
        self.assertTrue(device_decision("sm89","paged_operator").allowed)
        self.assertTrue(DIRECT_FA2_TARGET.matches((8,6)))
        self.assertFalse(DIRECT_FA2_TARGET.matches((8,9)))
        self.assertEqual(Flash2PagedBF16().capability().architectures,(DIRECT_FA2_TARGET.sm,))
        rows=legacy_named_paged_backends(); reg=default_paged_registry()
        for attn,kv in rows:
            receipt=reg.get(attn.name)
            self.assertIs(type(receipt.attention_backend),attn)
            self.assertIs(type(receipt.kv_kernel_backend),kv)
            self.assertNotIn(attn().capability().qualification_status,('production','verified'))
        args=['soak','--checkpoint','fake','--output','unused','--provider']
        with patch.object(sys,'argv',args+[rows[0][0].name]):
            self.assertEqual(parse_args().provider,rows[0][0].name)
        with patch.object(sys,'argv',args+['sm75']),contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):
            parse_args()

    def test_synthetic_sm100_can_be_declared_without_provider_or_release(self):
        from layer_streaming.hardware import fake_hardware_profile,architecture_for_compute_capability,default_provider_registry
        from layer_streaming import device_domains as d
        hw=fake_hardware_profile('sm100')
        self.assertEqual((hw.compute_capability_major,hw.compute_capability_minor),(10,0))
        self.assertEqual(architecture_for_compute_capability(10,0),'unknown')
        for bad in ('sm010','sm1','sm+10','sm10x','sm1-0'):
            with self.assertRaises(ValueError):fake_hardware_profile(bad)
        with patch.dict(d._DOMAINS,sm100=d.DeviceDomain(True,False,False)):
            self.assertEqual(architecture_for_compute_capability(10,0),'sm100')
            self.assertTrue(d.device_decision('sm100','paged_operator').allowed)
            self.assertFalse(d.device_decision('sm100','dense_research').allowed)
            self.assertFalse(d.device_decision('sm100','release').allowed)
            self.assertFalse(any('sm100' in c.supported_architectures for c in default_provider_registry().candidates('fused_w8a16')))

    def test_new_or_replaced_package_descriptor_cannot_self_qualify(self):
        from dataclasses import replace
        from layer_streaming.hardware import default_provider_registry
        cap=default_provider_registry().get("cutlass_w8a16_sm86_abi2")
        self.assertEqual(cap.qualification_status,"declared")
        self.assertEqual(cap.historical_qualification_status,"performance_qualified")
        for label in ("numerically_qualified","performance_qualified","production"):
            new=replace(cap,provider_name="new_archive",provider_version="changed",qualification_status=label,
                        historical_qualification_status=None)
            self.assertEqual(new.as_dict()["qualification_status"],"declared")
            self.assertEqual(new.as_dict()["historical_qualification_status"],label)
        with self.assertRaises(ValueError):replace(cap,qualification_status="production")

    def test_report_targets_follow_actual_registry_and_offline_evidence(self):
        from types import SimpleNamespace
        from tools.qualification_targets import targets, observed_execution, matrix_status
        from tools import qualify_kv_v2,qualify_paged_hardware
        import inspect
        # Actual harnesses both call the common enumerator. An architecture key
        # newly present in the input is accounted for, not silently absent.
        for mod in (qualify_kv_v2,qualify_paged_hardware):self.assertIn('in targets(',inspect.getsource(mod.main))
        c=SimpleNamespace(architecture='sm86',provider_name='sm86')
        row=dict(provider='sm86',physical_hardware_available=True,bundle_load_path_present=True,executed=True)
        h=dict(hardware=dict(architecture='sm86'),providers={'sm86':row,'sm100':dict(status='production')})
        self.assertIn('sm100',targets(h['providers']))
        self.assertIn('sm108',targets({},'sm108'))
        self.assertNotIn('generic_cuda',targets({'generic_cuda':{}}))
        self.assertTrue(observed_execution(h,'sm86','sm86'))
        self.assertEqual(matrix_status(h,'sm86',c,'smoke_passed'),(True,'smoke_passed'))
        self.assertEqual(matrix_status(h,'sm100',c,'smoke_passed'),(False,'declared'))
        row['executed']=False
        self.assertEqual(matrix_status(h,'sm86',c,'smoke_passed'),(False,'declared'))

    def test_hardware_report_actual_main_simulated_new_device_no_implicit_run(self):
        from tools import qualify_paged_hardware as op
        from types import SimpleNamespace
        from unittest.mock import patch
        from contextlib import ExitStack, redirect_stdout
        from tempfile import TemporaryDirectory
        import json,io,sys
        from pathlib import Path
        with TemporaryDirectory() as d, ExitStack() as stack:
            output=Path(d)/"report.json"
            for name,val in (("is_available",True),("set_device",None),("get_device_capability",(10,0)),
                             ("get_device_name","simulation"),("get_device_properties",SimpleNamespace(total_memory=2000))):
                stack.enter_context(patch.object(op.torch.cuda,name,return_value=val))
            stack.enter_context(patch.object(sys,"argv",["qualify","--output",str(output)]))
            no=stack.enter_context(patch.object(op,"run_case",side_effect=AssertionError("undeclared execution")))
            with redirect_stdout(io.StringIO()):op.main()
            no.assert_not_called()
            rows=json.loads(output.read_text())["providers"]
            self.assertEqual(rows["sm100"]["status"],"unsupported")
            self.assertTrue(rows["sm100"]["physical_hardware_available"])
            self.assertFalse(rows["sm100"]["bundle_load_path_present"] or rows["sm100"]["executed"])
            self.assertFalse(any(x["executed"] for x in rows.values()))
