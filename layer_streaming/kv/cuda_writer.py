"""Context-owned Native KV writer. Importing and planning are CPU-only."""

import ctypes
from hashlib import sha256

import torch

from ..attention_target import PAGED_SMS
from ..providers.generic_cuda.nvrtc import CUDAKernelModule, ContextModules, compile_options
from .cuda_source import APPEND_CUDA_SOURCE
from .errors import KVProviderError
from .kernel_backend import (
    PAGED_KV_KERNEL_ABI_VERSION, PagedKVKernelBackend, PagedKVKernelCapability,
)
from .slot_mapping import verify_append_call


WRITER_ABI = "append_kv_u16:int32:hnd:v1"
_SYMBOLS = ("append_kv_u16",)


def writer_identity(architecture=None):
    """With no target hash the option template. Use the bound SM for execution."""
    options = compile_options(architecture if architecture is not None else "sm{target}")
    return dict(name=NativeCUDAKVWriter.name, abi=WRITER_ABI,
                source_sha256=sha256(APPEND_CUDA_SOURCE.encode()).hexdigest(),
                options_sha256=sha256(b"\0".join(options)).hexdigest())


def _compile_writer(owner, architecture, loader):
    return loader(APPEND_CUDA_SOURCE, architecture, _SYMBOLS, owner)


def validate_cuda_layout(request):
    """Validate the raw-pointer ABI without querying a device."""
    mapping = request.slot_mapping
    if any(t.dtype != torch.int32 or not t.is_contiguous()
           for t in (mapping.page_ids, mapping.offsets)):
        raise ValueError("append_kv_u16 requires contiguous int32 page and offset vectors")
    request.validate()
    if (request.key.dtype not in (torch.bfloat16, torch.float16)
            or request.page_size not in (16, 32)
            or request.num_kv_heads > 65535 or request.head_dim > 256):
        raise ValueError("unsupported append_kv_u16 geometry or dtype")


def launch_append(writer, request):
    """Same stream and kernel arguments for Native, Generic and SM wrappers."""
    validate_cuda_layout(request)
    if not request.key.is_cuda:
        raise KVProviderError("CUDA append requires CUDA tensors")
    verify_append_call(request, writer)
    threads = writer._threads(request.head_dim)
    if not request.head_dim <= threads <= 1024:
        raise KVProviderError("CUDA append launch cannot cover head_dim")
    key, value = request.key.contiguous(), request.value.contiguous()
    stream = torch.cuda.current_stream(key.device)
    module = writer._module(key.device)
    tensors = (key, value, request.key_pool_view, request.value_pool_view,
               request.slot_mapping.page_ids, request.slot_mapping.offsets)
    # Raw driver launches bypass the allocator. Protect even borrowed inputs
    # produced on another stream through the last actual consumer.
    for tensor in tensors:
        tensor.record_stream(stream)
    module.launch(
        _SYMBOLS[0], (int(key.shape[0]), request.num_kv_heads, 1), (threads, 1, 1),
        stream.cuda_stream,
        tuple((ctypes.c_void_p, t.data_ptr()) for t in tensors) + (
            (ctypes.c_int, int(key.shape[0])),
            (ctypes.c_int, request.num_kv_heads),
            (ctypes.c_int, request.page_size),
            (ctypes.c_int, request.head_dim),
        ),
    )


class NativeCUDAKVWriter(PagedKVKernelBackend):
    """One plan, one writer, one private cache. No Torch fallback."""

    name = "native_cuda_kv"
    abi = WRITER_ABI

    def __init__(self, device_index, architecture):
        if type(device_index) is not int or device_index < 0 or architecture not in PAGED_SMS:
            raise ValueError("invalid device or architecture for KV writer")
        self.device_index = device_index
        self.architecture = architecture
        self._modules = ContextModules()
        self._loaded = False

    def capability(self):
        return PagedKVKernelCapability(
            backend_name=self.name, backend_version="1",
            backend_abi=PAGED_KV_KERNEL_ABI_VERSION, architectures=(self.architecture,),
            dtypes=("bf16", "fp16"), page_sizes=(16, 32), head_dims=tuple(range(1, 257)),
            supports_append=True, supports_copy=True, qualification_status="experimental",
        )

    @staticmethod
    def _threads(head_dim):
        width = 1 << (head_dim - 1).bit_length()
        return max(32, min(256, width * (2 if head_dim >= 128 else 1)))

    def _check_device(self, device):
        device = torch.device(device)
        if device.type != "cuda" or device.index != self.device_index:
            raise KVProviderError("KV writer device differs from bound ordinal")

    def _module(self, device):
        self._check_device(device)
        architecture = "sm{}{}".format(*torch.cuda.get_device_capability(device))
        return self._resolve_module(architecture, CUDAKernelModule)

    def _resolve_module(self, architecture, loader):
        if architecture != self.architecture:
            raise KVProviderError("KV writer architecture differs from bound target")
        module = self._modules.get(
            self.device_index, (self.name, self.abi, architecture),
            lambda owner: _compile_writer(owner, architecture, loader),
        )
        self._loaded = True
        return module

    def close_current_modules(self, device):
        self._check_device(device)
        if self._loaded:
            # CUDAKernelModule.close checks context lifetime, serializes with
            # submission and drains before unload. Failure keeps a retry handle.
            self._modules.close_current(self.device_index)
            self._loaded = False

    def append_kv(self, append_input):
        launch_append(self, append_input)

    def _rope_module(self, device):
        from .rope_kv_source import ROPE_KV_SOURCE, ROPE_KV_SYMBOLS, rope_kv_identity
        self._check_device(device)
        if self.architecture != "sm89" or torch.cuda.get_device_capability(device) != (8, 9):
            raise KVProviderError("RoPE KV requires a bound SM89 device")
        identity = rope_kv_identity(self.architecture)
        key = (self.name, identity["abi"], self.architecture,
               identity["source_sha256"], identity["options_sha256"])
        module = self._modules.get(
            self.device_index, key,
            lambda owner: CUDAKernelModule(ROPE_KV_SOURCE, self.architecture, ROPE_KV_SYMBOLS, owner))
        self._loaded = True
        if (module.source != ROPE_KV_SOURCE or module.architecture != self.architecture
                or module.function_names != ROPE_KV_SYMBOLS):
            raise KVProviderError("RoPE KV module identity changed")
        return module

    def append_rotary_kv(self, append_input, rotary, stream):
        from .rope_kv import launch
        launch(self, append_input, rotary, stream)


_WRITER_METHODS = tuple((name, getattr(NativeCUDAKVWriter, name)) for name in (
    "capability", "append_kv", "copy_pages", "_module", "_resolve_module", "_threads", "_check_device",
    "close_current_modules", "_rope_module", "append_rotary_kv",
))


def verify_writer(writer, stamp, device_index, architecture):
    original, cache, identity = stamp
    if (type(writer) is not NativeCUDAKVWriter or writer is not original
            or writer._modules is not cache or writer.name != identity["name"]
            or writer.abi != identity["abi"] or writer_identity(architecture) != identity
            or writer.device_index != device_index or writer.architecture != architecture
            or writer.provider_abi != PAGED_KV_KERNEL_ABI_VERSION
            or any(name in vars(writer) or getattr(type(writer), name) is not func
                   for name, func in _WRITER_METHODS)):
        raise ValueError("Native KV writer instance, ABI or target changed")
