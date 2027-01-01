"""Opt-in BF16 Decode projections on the pinned cuBLASLt diagnostic ABI.

Query the library's single-token heuristic for each *logical* projection
without submitting any rows. Admit that algorithm only if it supports the
full packed matrix as one strided batch of output columns. No token slices,
scratch tensors, transformed weights, fallback algorithm or device probe at
module import / static planning time.
"""
from contextlib import ExitStack
import ctypes as ct
from importlib.metadata import PackageNotFoundError, distribution
import platform
import sys
from threading import RLock

import torch

from .dense_compute import _check_tiles, _tile_receipt
from .providers.generic_cuda.module_cache import context_identity


LIBRARY_VERSION = "12.1.3.1"
CAPABILITY = (8, 9)


def groups(g, fusions):
    q = g.num_attention_heads * g.head_dim
    kv = g.num_key_value_heads * g.head_dim
    up = g.intermediate_size
    return ({"qkv": (q, kv, kv)} if "qkv" in fusions else
            {"q_proj": (q,), "k_proj": (kv,), "v_proj": (kv,)}) | (
            {"gate_up": (up, up)} if "gate_up" in fusions else
            {"gate_proj": (up,), "up_proj": (up,)})


def projection_geometry(k, projections):
    """Validate signed-int geometry before enumerating any scheduled width."""
    if (type(k) is not int or not 0 < k < 2**31 or not projections
            or any(not members or any(type(n) is not int or n <= 0 for n in members)
                   or sum(members) >= 2**31 for members in projections.values())):
        raise ValueError("out-of-range BF16 projection geometry")


def head_layout(plan, *, phase="decode"):
    """Use the actual staged width and, only when nonempty, its final remainder."""
    from .mixed_vocab import head_tile_rows
    if phase not in ("prefill", "decode"):
        raise ValueError("invalid Head phase")
    g = plan.geometry
    vocab, k = g.vocab_size, g.hidden_size
    if (type(vocab) is not int or vocab <= 0 or type(k) is not int or not 0 < k < 2**31
            or type(plan.vocab.stream_lm_head) is not bool):
        raise ValueError("invalid BF16 Decode head geometry")
    if not plan.vocab.stream_lm_head:
        return vocab, "resident"
    if type(plan.vocab.chunk_rows) is not int or plan.vocab.chunk_rows <= 0:
        raise ValueError("invalid Decode head staging chunk")
    tile = min(vocab, head_tile_rows(k, 2, plan.slot_bytes, plan.vocab.chunk_rows, phase=phase))
    return tile, "streamed"


def validate_result(status, state, workspace):
    if any(type(value) is not int or value != 0 for value in (status, state, workspace)):
        raise RuntimeError(f"unsupported cuBLASLt input projection: {status=}, {state=}, {workspace=}")


def _aligned_strides(alignments, strides):
    # Capabilities are signed C int byte alignments. Zero stride broadcasts.
    return (len(alignments) == len(strides) == 4
            and all(type(a) is int and 0 < a < 2**31 and not a & (a-1)
                    and type(s) is int and 0 <= s < 2**63 and not s % a
                    for a, s in zip(alignments, strides)))


def validate_alignment(alignments, strides, pointers):
    if (not _aligned_strides(alignments, strides) or len(pointers) != 4
            or any(type(p) is not int or not 0 < p < 2**64 or p % a
                   for a, p in zip(alignments, pointers))):
        raise RuntimeError("cuBLASLt input projection address or batch stride is misaligned")
    return [p % a for p, a in zip(pointers, alignments)]


# Types / attribute numbers from nvidia-cublas-cu12 12.1.3.1 cublasLt.h,
# cublas_api.h and CUDA library_types.h. Do not accept another ABI.
_P, _I, _Z = ct.c_void_p, ct.c_int, ct.c_size_t
_BF16, _FP32, _COMPUTE_32F = 14, 0, 68
_TRANSA, _OP_T = 3, 1
_ORDER, _ROW_MAJOR, _BATCH_COUNT, _STRIDED_BATCH_OFFSET = 1, 1, 5, 6
_ALGO_ID, _CUSTOM_OPTION = 0, 5
_MIN_ALIGNMENT_BYTES = (16, 17, 18, 19)


class _Algo(ct.Structure):
    _fields_ = [("data", ct.c_uint64 * 8)]


class _Result(ct.Structure):
    _fields_ = [("algo", _Algo), ("workspace", _Z), ("state", _I),
                ("waves", ct.c_float), ("reserved", _I * 4)]


class UnsupportedLtABI(RuntimeError):
    """An explicit pre-selection mismatch, distinct from a broken library."""


def pinned_distribution():
    if (sys.platform != "linux" or platform.machine() != "x86_64"
            or ct.sizeof(_P) != 8 or ct.sizeof(_Algo) != 64
            or ct.sizeof(_Result) != 96 or str(torch.__version__) != "2.4.1+cu121"
            or torch.version.cuda != "12.1"):
        raise UnsupportedLtABI("Decode input BMM requires Linux x64 and pinned PyTorch cu121")
    try:
        release = distribution("nvidia-cublas-cu12")
    except PackageNotFoundError as exc:
        raise UnsupportedLtABI("missing nvidia-cublas-cu12 distribution") from exc
    if release.version != LIBRARY_VERSION:
        raise UnsupportedLtABI("Decode input BMM requires nvidia-cublas-cu12 " + LIBRARY_VERSION)
    return release


class _Library:
    def __init__(self):
        release = pinned_distribution()
        try:
            self._bind(release)
        except (OSError, AttributeError) as exc:
            raise RuntimeError("pinned cuBLASLt ABI could not be loaded or bound") from exc

    def _bind(self, release):
        lib = self._lib = ct.CDLL(str(release.locate_file("nvidia/cublas/lib/libcublasLt.so.12")))
        lib.cublasLtGetVersion.argtypes = []
        lib.cublasLtGetVersion.restype = _Z
        if lib.cublasLtGetVersion() != 120103:
            raise RuntimeError("unexpected loaded cuBLASLt version")
        signatures = {
            "Create": [_P], "Destroy": [_P],
            "MatmulPreferenceCreate": [_P], "MatmulPreferenceDestroy": [_P],
            "MatmulDescCreate": [_P, _I, _I], "MatmulDescDestroy": [_P],
            "MatmulDescSetAttribute": [_P, _I, _P, _Z],
            "MatrixLayoutCreate": [_P, _I, ct.c_uint64, ct.c_uint64, ct.c_int64],
            "MatrixLayoutDestroy": [_P], "MatrixLayoutSetAttribute": [_P, _I, _P, _Z],
            "MatmulAlgoGetHeuristic": [_P]*7 + [_I, _P, _P],
            "MatmulAlgoCheck": [_P]*8,
            "MatmulAlgoConfigGetAttribute": [_P, _I, _P, _Z, _P],
            "MatmulAlgoCapGetAttribute": [_P, _I, _P, _Z, _P],
            "Matmul": [_P]*14 + [_Z, _P],
        }
        for name, types in signatures.items():
            fn = getattr(lib, "cublasLt" + name)
            fn.argtypes, fn.restype = types, _I

    def call(self, name, *args):
        status = getattr(self._lib, "cublasLt" + name)(*args)
        if status:
            raise RuntimeError(f"cuBLASLt {name} failed with status {status}")
        return status

    def support_status(self, *args):
        """An optional shape inquiry can return NOT_SUPPORTED without a result."""
        status = self._lib.cublasLtMatmulAlgoCheck(*args)
        if status not in (0, 15):
            raise RuntimeError(f"cuBLASLt MatmulAlgoCheck failed with status {status}")
        return status

    def create(self, stack, kind, *args):
        ptr = _P()
        self.call(kind+"Create", ct.byref(ptr), *args)
        if not ptr.value:
            raise RuntimeError(f"null cuBLASLt {kind} handle")
        stack.callback(self.call, kind+"Destroy", ptr)
        return ptr

    def set(self, kind, ptr, key, value):
        self.call(kind+"SetAttribute", ptr, key, ct.byref(value), ct.sizeof(value))

    def get(self, kind, algo, key):
        value, size = _I(), _Z()
        self.call("MatmulAlgo"+kind+"GetAttribute", ct.byref(algo), key,
                  ct.byref(value), ct.sizeof(value), ct.byref(size))
        if size.value != ct.sizeof(value) or value.value < 0:
            raise RuntimeError("invalid cuBLASLt algorithm attribute")
        return value.value

    def layout(self, stack, rows, columns, ld, *, batch=1, stride=0, row_major=False):
        ptr = self.create(stack, "MatrixLayout", _BF16, rows, columns, ld)
        if row_major:
            self.set("MatrixLayout", ptr, _ORDER, _I(_ROW_MAJOR))
        if batch > 1:
            self.set("MatrixLayout", ptr, _BATCH_COUNT, _I(batch))
            self.set("MatrixLayout", ptr, _STRIDED_BATCH_OFFSET, ct.c_int64(stride))
        return ptr


class InputBMM:
    """One live rank's checked host descriptors. Never retain CUDA tensor views."""

    def __init__(self, device, geometry, fusions, widths):
        self._setup(device, geometry, fusions, widths)

    def _setup(self, device, geometry, fusions, widths, *, single_widths=None, input_size=None):
        if (device.type != "cuda" or device.index is None or type(widths) is not range
                or widths.start != 1 or widths.step != 1 or not 1 < widths.stop <= 2**31):
            raise ValueError("expected a local CUDA device and contiguous Decode capabilities")
        self.device, self._lock = device, RLock()
        self._k = geometry.hidden_size if input_size is None else input_size
        self._plans = {}
        self._closed = False
        api = self._api = _Library()
        with torch.cuda.device(device), ExitStack() as stack:
            # Release Python descriptor references on partial setup as well
            # as normal close, after the registered native destructors run.
            stack.callback(self._plans.clear)
            if torch.cuda.get_device_capability(device) != CAPABILITY:
                raise RuntimeError("Decode input BMM requires sm89")
            self._owner = context_identity(device.index)
            self._handle = api.create(stack, "")
            self._op = api.create(stack, "MatmulDesc", _COMPUTE_32F, _FP32)
            api.set("MatmulDesc", self._op, _TRANSA, _I(_OP_T))
            # Use only the scheduler's contiguous Decode widths (never the
            # context length or aggregate token count). M=1 stays on Linear.
            widths = widths[1:]
            by_width = {}
            projections = (groups(geometry, fusions) if single_widths is None else
                           {n: (n,) for n in single_widths})
            projection_geometry(self._k, projections)
            for operation, members in projections.items():
                for width in members:
                    if width not in by_width:
                        by_width[width] = self._select(width)
                selections = tuple(by_width[n] for n in members)
                if any(bytes(a) != bytes(selections[0]) for a in selections[1:]):
                    raise RuntimeError("fused projection members require different cuBLASLt algorithms")
                for m in widths:
                    self._plans[operation, m] = self._admit(stack, m, members, selections)
            self._stack = stack.pop_all()

    def _select(self, width):
        # Metadata only. Model a single unjoined BF16 Linear [1,K] x [N,K]^T.
        api, k = self._api, self._k
        with ExitStack() as stack:
            w = api.layout(stack, k, width, k)
            x = api.layout(stack, k, 1, k)
            y = api.layout(stack, width, 1, width)
            pref = api.create(stack, "MatmulPreference")
            result, count = _Result(), _I()
            status = api.call("MatmulAlgoGetHeuristic", self._handle, self._op, w, x, y, y,
                              pref, 1, ct.byref(result), ct.byref(count))
            if count.value != 1:
                raise RuntimeError("no single-token cuBLASLt input algorithm")
            validate_result(status, result.state, result.workspace)
            return result.algo

    def _admit(self, stack, m, members, selections):
        api, k, n = self._api, self._k, sum(members)
        algo = selections[0]
        configs = tuple((api.get("Config", a, _ALGO_ID), api.get("Config", a, _CUSTOM_OPTION))
                        for a in selections)
        # X shared by N columns, W contiguous. Y is an interleaved batch of
        # row-major M x 1 matrices with ld=N, written directly to [1,M,N].
        x = api.layout(stack, k, m, k, batch=n)
        w = api.layout(stack, k, 1, k, batch=n, stride=k)
        y = api.layout(stack, m, 1, n, batch=n, stride=1, row_major=True)
        result = _Result()
        status = api.call("MatmulAlgoCheck", self._handle, self._op, x, w, y, y,
                          ct.byref(algo), ct.byref(result))
        validate_result(status, result.state, result.workspace)
        alignment = tuple(api.get("Cap", algo, key) for key in _MIN_ALIGNMENT_BYTES)
        strides = (0, 2*k, 2, 2)
        if not _aligned_strides(alignment, strides):
            raise RuntimeError("unsupported input BMM alignment")
        return (x, w, y, algo, members, configs, alignment, strides, result.state, result.workspace)

    def _verify(self):
        if self._closed or self._owner != context_identity(self.device.index):
            raise RuntimeError("cuBLASLt input projection closed or CUDA context changed")

    def project(self, operation, x, matrix):
        _check_tiles(x, matrix)
        m, n, k = x.size(1), matrix.size(0), x.size(2)
        if (x.device != self.device or k != self._k or (operation, m) not in self._plans
                or any(t.is_neg() or t.requires_grad or t.layout != torch.strided for t in (x, matrix))):
            raise ValueError("input projection differs from the admitted packed BF16 operands")
        with self._lock, torch.cuda.device(self.device):
            self._verify()
            a, b, c, algo, members, configs, align, strides, state, workspace = self._plans[operation, m]
            if sum(members) != n:
                raise ValueError("input projection has the wrong output width")
            left = x.as_strided((n, m, k), (0, k, 1))
            right = matrix.view(n, k, 1)
            output = x.new_empty((1, m, n))
            target = output.view(m, n, 1).transpose(0, 1)
            xp, wp, yp = left.data_ptr(), right.data_ptr(), target.data_ptr()
            modulo = validate_alignment(align, strides, (xp, wp, yp, yp))
            stream = torch.cuda.current_stream(self.device)
            status = self._api.call("Matmul", self._handle, self._op, ct.byref(ct.c_float(1)),
                                    xp, a, wp, b, ct.byref(ct.c_float(0)), yp, c, yp, c,
                                    ct.byref(algo), None, 0, stream.cuda_stream)
            detail = _tile_receipt("input_bmm", left, right, target)
            detail["input_bmm"].update(
                member_widths=list(members), member_algorithms=[list(v) for v in configs],
                algorithm_id=configs[0][0], custom_option=configs[0][1], status=status,
                state=state, workspace_bytes=workspace, library_version=LIBRARY_VERSION,
                capability=list(CAPABILITY), alignment_bytes=list(align), address_modulo=modulo,
                batch_stride_bytes=list(strides), weight_offset=matrix.storage_offset())
            return output, detail

    def close(self):
        with self._lock:
            if not self._closed:
                with torch.cuda.device(self.device):
                    self._verify()
                    self._closed = True
                    self._stack.close()


class HeadBMM(InputBMM):
    """Separate lifetime and algorithm domain for non-cooperative Decode logits."""

    def __init__(self, device, plan, widths):
        g = plan.geometry
        vocab = g.vocab_size
        tile, self._storage = head_layout(plan)
        self._vocab, self._tile = vocab, tile
        # There can be at most one full-tile width and one *actual* tail
        # width. Never query a padded chunk or enumerate the vocabulary.
        self._setup(device, g, (), widths, single_widths=tuple(n for n in (tile, vocab % tile) if n))

    def project(self, x, matrix, *, storage, start):
        if (storage != self._storage or type(start) is not int or not 0 <= start < self._vocab
                or start % self._tile or x.ndim != 2 or x.size(0) <= 1 or matrix.ndim != 2
                or matrix.size(0) != min(self._tile, self._vocab - start)):
            raise ValueError("Decode head projection differs from the admitted live tile")
        y, detail = super().project(matrix.size(0), x.unsqueeze(0), matrix)
        return y[0], {"implementation": "head_bmm", "head_bmm": detail["input_bmm"]}


class OutputBMM(InputBMM):
    """Independent descriptor domain for the attention output projection only."""

    def __init__(self, device, geometry, widths):
        n, heads, dim = geometry.hidden_size, geometry.num_attention_heads, geometry.head_dim
        if (any(type(v) is not int or not 0 < v < 2**31 for v in (n, heads, dim))
                or heads * dim >= 2**31):
            raise ValueError("invalid attention output projection geometry")
        self._n = n
        self._setup(device, geometry, (), widths, single_widths=(n,), input_size=heads * dim)

    def project(self, x, matrix):
        y, receipt = super().project(self._n, x, matrix)
        return y, {"implementation": "output_lt", "output_lt": receipt["input_bmm"]}
