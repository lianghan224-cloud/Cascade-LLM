"""CPU-only static planning and loader checks. No CUDA initialization."""
from dataclasses import replace
import importlib.util
from pathlib import Path
import sys
from types import ModuleType
import unittest
from unittest.mock import patch

from tools import l40s_device as device


@unittest.skipUnless(importlib.util.find_spec("torch") is not None, "requires the CPU test wheel")
class RuntimeContracts(unittest.TestCase):
    def test_private_sm89_plan_writer_and_budget(self):
        from layer_streaming.attention_target import AttentionTarget
        from layer_streaming.attention.paged.native_varlen_research import PREFILL, SDPA
        from layer_streaming.kv.cuda_writer import NativeCUDAKVWriter, writer_identity
        from layer_streaming.providers.generic_cuda.nvrtc import compile_options
        plan = device._plan()
        registry = plan.registry()
        plan.verify_registry(registry, SDPA, PREFILL)
        self.assertEqual(AttentionTarget().sm, "sm86")
        self.assertEqual(plan.target.sm, "sm89")
        writer = registry.get(SDPA).kv_kernel_backend
        self.assertIs(type(writer), NativeCUDAKVWriter)
        self.assertEqual(writer.architecture, plan.target.sm)
        self.assertFalse(writer._loaded)
        self.assertEqual(compile_options(writer.architecture)[0], b"--gpu-architecture=compute_89")
        self.assertNotEqual(writer_identity("sm86")["options_sha256"], writer_identity("sm89")["options_sha256"])
        self.assertEqual(plan.execution.total_reserved_bytes,
                         device.WORKSPACE + plan.execution.prefill_required_bytes)
        with self.assertRaisesRegex(ValueError, "workspace"):
            replace(plan, workspace_bytes=plan.execution.decode_required_bytes-1)
        writer.architecture = "sm86"
        with self.assertRaisesRegex(ValueError, "writer"):
            plan.verify_registry(registry, SDPA, PREFILL)

    def test_namespace_wheel_without_init_uses_package_search_locations(self):
        from layer_streaming.providers.generic_cuda import nvrtc
        package = ModuleType("nvidia")
        wheel = package.cuda_nvrtc = ModuleType("nvidia.cuda_nvrtc")
        wheel.__file__ = None
        wheel.__path__ = ["wheel-folder"]
        with patch.dict(sys.modules, {"nvidia": package, "nvidia.cuda_nvrtc": wheel}), \
                patch.object(nvrtc.ctypes, "CDLL", side_effect=OSError("offline")) as load:
            with self.assertRaisesRegex(nvrtc.NVRTCError, "could not be loaded"):
                nvrtc._load_nvrtc()
        self.assertEqual([call.args[0] for call in load.call_args_list],
                         [str(Path("wheel-folder/lib/libnvrtc.so.12")), "libnvrtc.so.12", "libnvrtc.so"])
