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
