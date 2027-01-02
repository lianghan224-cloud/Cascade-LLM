"""Parallel BF16 projections preserving the logical row geometry at admission.

Each private stream records one branch, never executes a separate live
request. One driver graph dispatch on the caller's stream consumes all rows,
so weight ready/last-use events bracket the whole operation. Temporary storage
is disjoint, allocated and released on that same stream. A sole dense fragment
uses one checked Lt call on the caller stream. No cached tensors.
"""
from contextlib import ExitStack
import ctypes as ct
from hashlib import sha256
import os
from threading import RLock

import torch

from .input_bmm import (CAPABILITY, LIBRARY_VERSION, UnsupportedLtABI, _Library, _Result,
    _COMPUTE_32F, _FP32, _TRANSA, _OP_T, _I, _P, _Z)
from .providers.generic_cuda.module_cache import context_identity
from .projection_budget import VECTOR_BYTES, down_origins, valid_projection_grid, vector_pitch


# Default PyTorch 2.4.1 cu121 workspace preference, bytes. Lt selects only
# among algorithms allowed by this bound, not by inspecting their output.
WORKSPACE_PER_STREAM = (4096 * 2 + 16 * 8) * 1024
_ALIGN = 256
_SM_COUNT, _WORKSPACE, _ALIGNMENT_A = 15, 1, 5
_STREAM_NON_BLOCKING, _EVENT_DISABLE_TIMING, _THREAD_LOCAL = 1, 2, 1
# cublasLt.h, CUBLASLT_ALGO_CAP_NUMERICAL_IMPL_FLAGS. Match the complete
# flags word on the pinned ABI. Unknown bits do not imply compatibility.
_NUMERICAL_IMPL_FLAGS = 15
_INPUT_BF16, _ACCUMULATOR_F32, _FMA, _HMMA = 2 << 16, 2 << 8, 1, 2


def endpoint_relation(lengths):
    """Relation of ordinary endpoints to a complete, packed Prefill.

    When the sets coincide there is only one actual projection shape.
    When every owner's selection is a strict subset we retain the two
    descriptor comparison. Mixed selections need a separate shape check.
    """
    if (type(lengths) is not tuple or len(lengths) < 2
            or any(type(q) is not int or q < 1 for q in lengths)):
        raise ValueError("invalid logical Head owner geometry")
    if sum(lengths) == len(lengths):
        return "equal"
    return "subset" if min(lengths) > 1 else "mixed"


def head_partition(prompts, lengths, k, n):
    """Bind either all prompt rows or exactly the genuine endpoint of each owner."""
    relation = endpoint_relation(prompts)
    if (type(lengths) is not tuple or any(type(q) is not int for q in lengths)
            or (lengths != prompts and (relation != "mixed" or lengths != (1,)*len(prompts)))
            or (relation == "mixed" and not vector_pitch(n, k))):
        raise ValueError("invalid Head selection, pitch or owner geometry")
    return relation


# cuBLASLt 12.1.3.1, cublasLtMatmulStages_t. The first component in
# CUBLASLT_MATMUL_STAGES_<size>x<depth> describes the shared-memory
# stage size, not the number of stages. Zero and unassigned IDs have no
# usable length. AUTO stage counts (32..36) carry no fixed-stage
# evidence here. These are ABI indices, never heuristic algorithm IDs.
_STAGE_SIZE = ((0,) + (16,)*6 + (32,)*6 + (64,)*6 + (128,)*6
               + (32, 8, 16, 8, 0, 0, 8))


def _stage_length(algorithm):
    slot = algorithm[6]
    if type(slot) is not int or not 0 < slot < len(_STAGE_SIZE):
        return 0
    return _STAGE_SIZE[slot]


def complete_stages(k, algorithm):
    """A necessary shape check only. It is not evidence of an actual launch."""
    size = _stage_length(algorithm)
    return type(k) is int and k > 0 and size > 0 and k % size == 0


def common_stage_order(k, queries):
    """No mid-contraction fragment crossing the leading K boundary.

    Permit all whole stages, or at most one stage in *every* query.
    With a single stage there is no earlier or later stage to exchange
    with a short one. A common nonzero remainder alone is insufficient.
    This shape guard does not replace the live algorithm checks.
    """
    lengths = [_stage_length(q["algorithm"]) for q in queries]
    if type(k) is not int or k <= 0 or not lengths or not all(lengths):
        return False
    return k <= min(lengths) or all(k % n == 0 for n in lengths)


def _contraction(plan):
    # cuBLASLt Config fields 0..6 are ID, tile, split, reduction, CTA
    # swizzle, custom option and stages. The selected object supplies
    # the actual tile and stages. Neither is reconstructed or changed.
    family, _, split, reduction, swizzle, custom, _ = plan["algorithm"]
    return family, split, reduction, swizzle, custom, plan["alignment"]


def _mixed_reason(branches, selected, k=None):
    """A proper selection must retain one common reduction on both real row counts."""
    tensor = _INPUT_BF16 | _ACCUMULATOR_F32 | _HMMA
    scalar = _INPUT_BF16 | _ACCUMULATOR_F32 | _FMA
    if any(b["algorithm"][2:4] != [1, 0] for b in branches):
        return "branch_split_k"
    if selected["algorithm"][2:4] != [1, 0]:
        return "selected_split_k"
    if selected["workspace_bytes"] or any(b["workspace_bytes"] for b in branches):
        return "workspace"
    if selected["numerical_flags"] != tensor or any(
            b["numerical_flags"] not in ((tensor, scalar) if b["count"] == 1 else (tensor,))
            for b in branches):
        return "different_math"
    proper = [b for b in branches if b["count"] > 1]
    if all(_contraction(b) == _contraction(selected) for b in proper):
        return "compatible"
    # In a mixed selection a true singleton keeps its own recipe. Only
    # substitute across families if every participating HMMA descriptor
    # has compatible K ordering and the same leading-dimension promises.
    # _share_selection must still check the actual object on every size.
    if (all(b["alignment"] == selected["alignment"]
            and b["algorithm"][5] == selected["algorithm"][5] for b in proper)
            and common_stage_order(k, (*proper, selected))):
        return "compatible"
    return "different_recipe"


def _reduction_reason(n, actual, original):
    """Match two checked column-major Lt layouts without changing either.

    A common unpartitioned recipe uses the same K, tile and stage.
    For two-pass split K, the first pass stores results as either FP32
    or BF16. Require the same relative raw scratch size in full planes.
    This is a necessary consistency check, not a count of kernel launches.
    """
    if (actual["algorithm"] != original["algorithm"]
            or actual["shape_ids"] != original["shape_ids"]):
        return "config"
    if any(b["numerical_flags"] != _INPUT_BF16 | _ACCUMULATOR_F32 | _HMMA
           for b in (actual,original)):
        return "math"
    _, _, split, reduction, _, _, _ = actual["algorithm"]
    if (split,reduction) == (1,0):
        return "workspace" if actual["workspace_bytes"] or original["workspace_bytes"] else None
    # cublasLtReductionScheme_t, COMPUTE_TYPE=2, OUTPUT_TYPE=4.
    # INPLACE uses counters, not full partial-result matrices.
    if split <= 1 or reduction not in (2,4):
        return "split_k"
    support,mask = actual["reduction_caps"]
    if (actual["reduction_caps"] != original["reduction_caps"]
            or not support or not (mask & reduction)):
        return "capability"
    pitch = n*(4 if reduction == 2 else 2)
    units,remainder = divmod(actual["workspace_bytes"], pitch*actual["count"])
    if (remainder or not 1 < units <= split
            or original["workspace_bytes"] != units*pitch*original["count"]):
        return "workspace"
    return None


def cut_reason(lengths, prompts, k, live, prompt_queries, *, output_width=None):
    """Use one real multi-branch graph only with agreeing cuts.

    A complete owner has just one target. For each cut owner, require
    independent real and original layout checks. Equal public config
    alone does not rule out reductions that depend on the row count.
    """
    from .vector_layout import stage_reason
    if (len(lengths) != len(live) or len(prompts) != len(lengths)
            or not 0 < len(prompt_queries) < len(lengths)):
        raise ValueError("incomplete Down queries")
    originals = iter(prompt_queries)
    reason = None
    for size, prompt, actual in zip(lengths, prompts, live, strict=True):
        if actual["count"] != size or size > prompt:
            raise ValueError("wrong Down owner geometry")
        if prompt == size:
            continue
        full = next(originals, None)
        if full is None or full["count"] != prompt or full["start"] != actual["start"]:
            raise ValueError("wrong original Down descriptor")
        if reason is None and output_width is not None:
            reason = _reduction_reason(output_width, actual, full)
        elif reason is None:
            reason = stage_reason(k, full) or stage_reason(k, actual)
        if reason is None and full["algorithm"] != actual["algorithm"]:
            reason = "config"
        if any(b["alignment"] != [VECTOR_BYTES]*4 for b in (actual, full)):
            raise ValueError("changing Down alignment")
    if next(originals, None) is not None:
        raise ValueError("excess original Down descriptor")
    return reason or "compatible"


def _head_reason(branches, selected):
    """Classify the ordinary endpoint and every complete owner before dispatch."""
    if any(b["algorithm"][2:4] != [1, 0] for b in branches):
        return "branch_split_k"
    if selected is not None and selected["algorithm"][2:4] != [1, 0]:
        return "selected_split_k"
    flags = (selected if selected is not None else branches[0])["numerical_flags"]
    base = _INPUT_BF16 | _ACCUMULATOR_F32
    if flags not in (base | _FMA, base | _HMMA):
        return "unsupported_math"
    if any(b["numerical_flags"] != flags for b in branches):
        return "different_math"
    return "compatible"


def _check_shape(lib, group, result, checked, *, partial, optional=False):
    """Reject unsupported live layouts without reading a failed API output."""
    args = (*group, ct.byref(result.algo), ct.byref(checked))
    status = lib.support_status(*args) if optional else lib.call("MatmulAlgoCheck", *args)
    if optional and status == 15:
        # NOT_SUPPORTED is the result of a capability inquiry. No valid
        # output state/workspace exists and no Matmul has been submitted.
        return status, None, None
    if (status or checked.state or checked.workspace > WORKSPACE_PER_STREAM
            or not partial and checked.workspace != result.workspace):
        raise RuntimeError("unsupported cuBLASLt projection workspace or state")
    return status, checked.state, checked.workspace


def validate_environment():
    if (os.environ.get("CUBLAS_WORKSPACE_CONFIG") is not None
            or os.environ.get("CUDA_LAUNCH_BLOCKING") not in (None, "0")
            or os.environ.get("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE") not in (None, "0")):
        raise ValueError("parallel projection requires the pinned default CUDA environment")


def _matrix_addressable(t):
    # The Lt descriptors consume a matrix view only. An outer singleton
    # has no second address, even if its unused stride exceeds INT_MAX.
    if t.ndim != 2 and (t.ndim != 3 or t.shape[0] != 1):
        return False
    rows, cols = t.shape[-2:]
    ld = t.stride(-2)
    return (0 < rows < 2**31 and 0 < cols <= ld < 2**31 and t.stride(-1) == 1
            and 0 <= t.storage_offset()
            and (t.storage_offset() + (rows-1)*ld + cols)*2 < 2**63)


def _groups(lengths, rows, capacity, *, direct=False):
    if (type(lengths) not in (tuple, list) or not (1 if direct else 2) <= len(lengths) <= capacity
            or any(type(m) is not int or m <= 0 for m in lengths) or sum(lengths) != rows):
        raise ValueError("expected a complete nonempty partition of the live packed matrix")
    return tuple(lengths)


def _topology(kinds, edges, width):
    # CUDA 12.1 kernel=0, memset=2. A split reduction can have several nodes.
    # Verify independent components and at least one compute node per branch.
    if (type(width) is not int or width < 2 or any(type(k) is not int for k in kinds)
            or any(len(edge) != 2 or any(type(i) is not int or i < 0 or i >= len(kinds)
                                          for i in edge) for edge in edges)):
        raise RuntimeError("invalid CUDA graph index")
    parent = list(range(len(kinds)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for src, dst in edges:
        if find(dst) == find(src):
            raise RuntimeError("expected independent single-stream chains")
        parent[find(dst)] = find(src)
    roots = len(kinds) - len({dst for _, dst in edges})
    if (roots != width or len({src for src, _ in edges}) != len(edges)
            or len({dst for _, dst in edges}) != len(edges) or any(k not in (0, 2) for k in kinds)
            or len({find(i) for i in range(len(kinds))}) != width
            or len({find(i) for i, k in enumerate(kinds) if k == 0}) != width):
        raise RuntimeError("CUDA projection lost a parallel branch")
    return dict(nodes=kinds, edges=edges, roots=roots, kernels=kinds.count(0))


class _Driver:
    """CUDA driver calls only on the pinned 64-bit deployment ABI."""
    def __init__(self):
        self._api = ct.CDLL("libcuda.so.1")
        for name, sig in {
            "StreamCreate": [_P, _I], "StreamDestroy_v2": [_P],
            "EventCreate": [_P, _I], "EventDestroy_v2": [_P],
            "StreamBeginCapture_v2": [_P, _I], "StreamEndCapture": [_P, _P],
            "EventRecord": [_P, _P], "StreamWaitEvent": [_P, _P, _I],
            "GraphGetNodes": [_P]*3, "GraphGetEdges": [_P]*4, "GraphNodeGetType": [_P, _P],
            "GraphInstantiateWithFlags": [_P, _P, ct.c_uint64], "GraphLaunch": [_P, _P],
            "GraphDestroy": [_P], "GraphExecDestroy": [_P],
        }.items():
            fn = getattr(self._api, "cu" + name)
            fn.argtypes, fn.restype = sig, _I

    def call(self, name, *args):
        status = getattr(self._api, "cu" + name)(*args)
        if status:
            raise RuntimeError(f"CUDA {name} failed with status {status}")

    def resource(self, stack, kind, flags):
        ptr = _P()
        self.call(kind+"Create", ct.byref(ptr), flags)
        stack.callback(self.call, kind+"Destroy_v2", ptr)
        return ptr

    def capture_tail(self, lane):
        """Identify this lane's last dependency while capture is active."""
        fn = self._api.cuStreamGetCaptureInfo_v2
        fn.argtypes = [_P, ct.POINTER(_I), ct.POINTER(ct.c_uint64), ct.POINTER(_P),
                       ct.POINTER(ct.POINTER(_P)), ct.POINTER(_Z)]
        fn.restype = _I
        state, serial, graph, count = _I(), ct.c_uint64(), _P(), _Z()
        deps = ct.POINTER(_P)()
        self.call("StreamGetCaptureInfo_v2", lane, ct.byref(state), ct.byref(serial),
                  ct.byref(graph), ct.byref(deps), ct.byref(count))
        # CU_STREAM_CAPTURE_STATUS_ACTIVE. The returned array belongs to
        # the stream and can cease to be valid at the next API call.
        if state.value != 1 or not graph.value or count.value != 1 or not deps or not deps[0]:
            raise RuntimeError("missing captured reduction tail")
        return (serial.value, graph.value), deps[0]

    def _reductions(self, nodes, ids, topology, witnesses):
        from .vector_layout import _Params
        from .projection_budget import _VECTOR_PARAMS_BYTES
        if ct.sizeof(_Params) != _VECTOR_PARAMS_BYTES:
            raise RuntimeError("invalid reduction capture ABI")
        fn = self._api.cuGraphKernelNodeGetParams_v2
        fn.argtypes, fn.restype = [_P, ct.POINTER(_Params)], _I
        params = _Params()
        incoming = {end:start for start,end in topology["edges"]}
        outgoing = {start for start,_ in topology["edges"]}
        occupied = set()
        for tail, branch, units in witnesses:
            end = ids.get(tail)
            first = incoming.get(end)
            if (first is None or first in incoming or end in outgoing or {first,end} & occupied
                    or any(topology["nodes"][i] != 0 for i in (first,end))):
                raise RuntimeError("missing independent two-pass reduction")
            occupied.update((first,end))
            grids = []
            for i in (first,end):
                self.call("GraphKernelNodeGetParams_v2", _P(nodes[i]), ct.byref(params))
                grids.append(list(params.grid))
            if ([g[2] for g in grids] != [units,1]
                    or not all(valid_projection_grid(g) for g in grids)):
                raise RuntimeError("captured reduction disagrees with partial storage")
            # Indices are local to this capture. No pointer is persisted.
            branch["reduction_chain"] = dict(nodes=[first,end], grids=grids)

    def validate(self, graph, width, witnesses=()):
        n, e = _Z(), _Z()
        self.call("GraphGetNodes", graph, None, ct.byref(n))
        self.call("GraphGetEdges", graph, None, None, ct.byref(e))
        nodes, a, b = (_P*n.value)(), (_P*e.value)(), (_P*e.value)()
        if not n.value:
            raise RuntimeError("empty CUDA projection graph")
        self.call("GraphGetNodes", graph, nodes, ct.byref(n))
        if e.value:
            self.call("GraphGetEdges", graph, a, b, ct.byref(e))
        ids = {v: i for i, v in enumerate(nodes)}
        kinds = []
        for node in nodes:
            t = _I()
            self.call("GraphNodeGetType", node, ct.byref(t))
            kinds.append(t.value)
        topology = _topology(kinds, [[ids[i], ids[j]] for i, j in zip(a, b, strict=True)], width)
        if witnesses:
            self._reductions(nodes, ids, topology, witnesses)
        return topology


class GroupedProjection:
    def __init__(self, device, capacity):
        self._setup(device, capacity, graph=True)

    @classmethod
    def _prompt(cls, device):
        # Rank-only vector inspections still need capture even with one lane.
        # Only a singleton service projection is guaranteed caller-stream only.
        engine = cls.__new__(cls)
        engine._setup(device, 1, graph=False)
        return engine

    def _setup(self, device, capacity, *, graph):
        validate_environment()
        if (device.type != "cuda" or device.index is None or type(capacity) is not int
                or not 1 <= capacity < 2**31):
            raise ValueError("expected a local CUDA device with a bounded owner plan")
        self.device, self.capacity = device, capacity
        self._lock, self._closed, self._poisoned = RLock(), False, False
        self._lib = lib = _Library()
        with torch.cuda.device(device), ExitStack() as stack:
            if torch.cuda.get_device_capability(device) != CAPABILITY:
                raise RuntimeError("grouped projection requires sm89")
            self._owner = context_identity(device.index)
            self._driver = _Driver() if graph else None
            self._handle = lib.create(stack, "")
            self._op = lib.create(stack, "MatmulDesc", _COMPUTE_32F, _FP32)
            lib.set("MatmulDesc", self._op, _TRANSA, _I(_OP_T))
            sm = torch.cuda.get_device_properties(device).multi_processor_count
            lib.set("MatmulDesc", self._op, _SM_COUNT, _I(sm))
            if graph:
                self._capture = self._driver.resource(stack, "Stream", _STREAM_NON_BLOCKING)
                self._ready = self._driver.resource(stack, "Event", _EVENT_DISABLE_TIMING)
            self._lanes = []
            self._stack = stack.pop_all()

    def _check(self):
        if self._closed or self._owner != context_identity(self.device.index):
            raise RuntimeError("closed projection or mismatched CUDA context")

    def _down_caps(self, algo):
        # Config 7 and 8 do not have the same width as Config 0..6.
        shape = []
        for key in (7,8):
            value, written = ct.c_uint16(), _Z()
            self._lib.call("MatmulAlgoConfigGetAttribute",ct.byref(algo),key,
                           ct.byref(value),ct.sizeof(value),ct.byref(written))
            if written.value != ct.sizeof(value):
                raise RuntimeError("invalid Down shape attribute")
            shape.append(value.value)
        return dict(shape_ids=shape,
                    reduction_caps=[self._lib.get("Cap",algo,key) for key in (0,1)])

    def _prompt_check(self, a, pref, row, count, k, n, alignment):
        # No input/output pointers or scratch allocation. The nominal
        # layouts can be longer than live storage. Their sole use here
        # is an independent capability check with identical preferences.
        lib = self._lib
        with ExitStack() as stack:
            x = lib.layout(stack, k, count, k)
            y = lib.layout(stack, n, count, n)
            query = (self._handle, self._op, a, x, y, y)
            r, total = _Result(), _I()
            status = lib.call("MatmulAlgoGetHeuristic", *query, pref, 1, ct.byref(r), ct.byref(total))
            if status or total.value != 1 or r.state:
                raise RuntimeError("missing original Down algorithm")
            checked, state, needed = _check_shape(lib, query, r, _Result(), partial=False)
            minimum = [lib.get("Cap", r.algo, 16+i) for i in range(4)]
            if any(v <= 0 or v & (v-1) or p % v for v,p in zip(minimum, alignment, strict=True)):
                raise RuntimeError("unsupported original Down alignment")
            return dict(start=row, count=count, alignment=list(alignment), workspace_bytes=needed,
                        heuristic_status=status, heuristic_count=total.value, heuristic_state=r.state,
                        check_status=checked, check_state=state, numerical_flags=self._math_flags(r.algo),
                        algorithm=[lib.get("Config", r.algo, i) for i in range(7)], **self._down_caps(r.algo))

    def _heuristic(self, group, pref):
        result, count = _Result(), _I()
        status = self._lib.call("MatmulAlgoGetHeuristic", *group, pref, 1,
                                ct.byref(result), ct.byref(count))
        if status or count.value != 1 or result.state or result.workspace > WORKSPACE_PER_STREAM:
            raise RuntimeError("no admissible cuBLASLt projection")
        return result, dict(heuristic_status=status, heuristic_count=count.value, heuristic_state=result.state)

    def _prepare(self, stack, x, w, y, lengths, *, receipts=None, logical_lengths=None,
                 alignment_floor=None, paired=(), cuts=None):
        lib = self._lib
        # Only a second, unsubmitted one-row observation may ask what the
        # heuristic would choose with scalar alignment guarantees.
        if alignment_floor is not None and (
                type(alignment_floor) is not int or alignment_floor != x.element_size()
                or x.dtype != torch.bfloat16 or lengths != (1,) or x.size(0) != 1 or y.size(0) != 1
                or receipts is None or logical_lengths is not None):
            raise ValueError("invalid scalar-alignment inquiry")
        if paired and (receipts is None or logical_lengths is not None or alignment_floor is not None
                       or len(paired) != len(lengths)):
            raise ValueError("incompatible paired layouts")
        if cuts is not None and (receipts is None or logical_lengths is not None or paired
                                 or alignment_floor is not None or len(cuts[0]) != len(lengths)):
            raise ValueError("incompatible cut queries")
        k, n = x.size(1), len(w)
        a = lib.layout(stack, k, n, w.stride(0))
        plans, branches = [], []
        start = workspace = owner_start = 0
        for index, size in enumerate(lengths):
            direct = logical_lengths is not None and len(lengths) == 1 and self._driver is None
            if direct:
                # _project binds the actual caller stream before submission.
                stream, event = _P(), None
            else:
                if index == len(self._lanes):
                    driver = self._driver
                    if driver is None:
                        raise RuntimeError("projection has no graph resources")
                    self._lanes.append((driver.resource(self._stack, "Stream", _STREAM_NON_BLOCKING),
                                        driver.resource(self._stack, "Event", _EVENT_DISABLE_TIMING)))
                stream, event = self._lanes[index]
            b = lib.layout(stack, k, size, x.stride(0))
            c = lib.layout(stack, n, size, n)
            wp, xp, yp = w.data_ptr(), x[start].data_ptr(), y[start].data_ptr()
            alignment = [min(VECTOR_BYTES, p & -p) for p in (wp, xp, yp, yp)]
            promised = alignment if alignment_floor is None else [alignment_floor]*4
            pref = lib.create(stack, "MatmulPreference")
            lib.set("MatmulPreference", pref, _WORKSPACE, ct.c_uint64(WORKSPACE_PER_STREAM))
            for i, value in enumerate(promised):
                lib.set("MatmulPreference", pref, _ALIGNMENT_A+i, _I(value))
            group = (self._handle, self._op, a, b, c, c)
            nominal = size if logical_lengths is None else logical_lengths[index]
            # For a mixed Head both roles first validate the full prompt.
            # An eligible plan must also validate a shared selection on
            # every distinct live shape before any graph can be submitted.
            if paired:
                nominal = paired[index]
            with ExitStack() as lookup:
                query = group
                if nominal != size:
                    bx = lib.layout(lookup, k, nominal, x.stride(0))
                    cy = lib.layout(lookup, n, nominal, n)
                    query = (self._handle, self._op, a, bx, cy, cy)
                r, plan = self._heuristic(query, pref)
                nominal_workspace = r.workspace
                checked, state, needed = _check_shape(
                    lib, query if paired else group, r, _Result(), partial=not paired and nominal != size,
                    optional=direct and nominal != size)
                if checked:
                    # A complete-prompt recipe can be unavailable for a legal
                    # fragment. Ask for the live descriptor's first choice
                    # before any launch. T08 graph and capture contracts stay
                    # strict. Never retry a failed execution or a broken ABI.
                    flags = self._math_flags(r.algo)
                    rejected = dict(**plan, check_status=checked, numerical_flags=flags,
                                    algorithm=[lib.get("Config", r.algo, i) for i in range(7)])
                    r, plan = self._heuristic(group, pref)
                    checked, state, needed = _check_shape(lib, group, r, _Result(), partial=False)
                    if self._math_flags(r.algo) != flags:
                        raise RuntimeError("live projection would change the numerical implementation")
                    plan.update(selection="live_after_unsupported", rejected_logical=rejected,
                                numerical_flags=flags, selection_rows=size)
            minimum = [lib.get("Cap", r.algo, 16+i) for i in range(4)]
            if any(v <= 0 or v & (v-1) or p % v for p,v in zip((wp,xp,yp,yp),minimum,strict=True)):
                raise RuntimeError("unsupported cuBLASLt projection alignment")
            if (paired or cuts is not None) and any(v > p for v, p in zip(minimum, promised, strict=True)):
                raise RuntimeError("shared algorithm exceeds the promised alignment")
            algo = [lib.get("Config", r.algo, i) for i in range(7)]
            plan.update(check_status=checked, check_state=state)
            extra = {}
            if alignment_floor is not None:
                if any(v > alignment_floor for v in minimum):
                    raise RuntimeError("counterfactual alignment promise is insufficient")
                plan.update(preference_alignment=promised, minimum_alignment=minimum)
            if logical_lengths is not None:
                plan.update(logical=nominal, logical_workspace_bytes=nominal_workspace)
                extra = plan
            r.workspace = needed
            plans.append((stream, event, a, b, c, wp, xp, yp, r, workspace))
            workspace += (needed + _ALIGN-1) // _ALIGN * _ALIGN
            branches.append(dict(start=start, count=size, stream=stream.value, algorithm=algo,
                                 workspace_bytes=needed, alignment=alignment, **extra))
            if receipts is not None:
                # Descriptor selection alone is not evidence of a kernel dispatch.
                if cuts is not None:
                    plan.update(self._down_caps(r.algo))
                    if size != cuts[0][index]:
                        cuts[1].append(self._prompt_check(a, pref, start, cuts[0][index], k, n, alignment))
                if paired or cuts is not None:
                    # This is a local submission witness. Opaque bytes
                    # from separate queries need not be equal and never
                    # participate in the preflight decision.
                    plan.update(recipe_sha256=sha256(bytes(r.algo)).hexdigest())
                receipts.append(dict(start=owner_start if paired else start, count=nominal if paired else size,
                                     algorithm=list(algo), alignment=list(alignment),
                                     workspace_bytes=needed, numerical_flags=self._math_flags(r.algo),
                                     **plan))
            start += size
            owner_start += nominal
        return plans, branches, workspace

    def _submit(self, stack, plans, scratch, caller, *, reductions=None):
        d, stream = self._driver.call, self._capture
        identity, witnesses = None, []
        graph, instance = _P(), _P()
        alpha, beta = ct.c_float(1), ct.c_float(0)
        d("StreamBeginCapture_v2", stream, _THREAD_LOCAL)
        try:
            d("EventRecord", self._ready, stream)
            for index, (lane, done, a, b, c, wp, xp, yp, r, offset) in enumerate(plans):
                d("StreamWaitEvent", lane, self._ready, 0)
                addr = scratch.data_ptr()+offset if r.workspace else None
                self._lib.call("Matmul", self._handle, self._op, ct.byref(alpha), wp, a, xp, b,
                               ct.byref(beta), yp, c, yp, c, ct.byref(r.algo), addr, r.workspace, lane)
                if reductions and index in reductions:
                    token, tail = self._driver.capture_tail(lane)
                    if identity is not None and identity != token:
                        raise RuntimeError("unrelated lane capture")
                    identity = token
                    witnesses.append((tail, *reductions[index]))
                d("EventRecord", done, lane)
            for _, done, *_ in plans:
                d("StreamWaitEvent", stream, done, 0)
        finally:
            try:
                d("StreamEndCapture", stream, ct.byref(graph))
            finally:
                if graph.value:
                    stack.callback(d, "GraphDestroy", graph)
        if not graph.value:
            raise RuntimeError("null parallel projection graph")
        if reductions:
            if identity is None or identity[1] != graph.value or len(witnesses) != len(reductions):
                raise RuntimeError("incomplete split Down capture")
            topology = self._driver.validate(graph, len(plans), witnesses)
        else:
            topology = self._driver.validate(graph, len(plans))
        try:
            d("GraphInstantiateWithFlags", ct.byref(instance), graph, 0)
        finally:
            if instance.value:
                stack.callback(d, "GraphExecDestroy", instance)
        if not instance.value:
            raise RuntimeError("null parallel projection executable")
        d("GraphLaunch", instance, caller)
        return topology

    def _math_flags(self, algo):
        bits, written = ct.c_uint64(), _Z()
        self._lib.call("MatmulAlgoCapGetAttribute", ct.byref(algo), _NUMERICAL_IMPL_FLAGS,
                       ct.byref(bits), ct.sizeof(bits), ct.byref(written))
        if written.value != ct.sizeof(bits):
            raise RuntimeError("invalid cuBLASLt numerical implementation flags")
        return bits.value

    def _check_shared(self, weight, result, rows, k, n):
        """Check the same selected object on one real matrix layout, without executing it."""
        checked = _Result()
        with ExitStack() as temporary:
            x = self._lib.layout(temporary, k, rows, k)
            y = self._lib.layout(temporary, n, rows, n)
            status = self._lib.support_status(self._handle, self._op, weight, x, y, y,
                                              ct.byref(result.algo), ct.byref(checked))
        if status == 15:
            return dict(count=rows, check_status=status, check_state=None, workspace_bytes=None)
        if status or checked.state or checked.workspace > WORKSPACE_PER_STREAM:
            raise RuntimeError("invalid shared Head compatibility result")
        return dict(count=rows, check_status=0, check_state=checked.state, workspace_bytes=checked.workspace)

    def _share_selection(self, plans, result, queries, selected, k, n):
        """Use one Lt algorithm object on every proper selection and its complete rows.

        The heuristic for a genuine one-row prompt remains its own. Pointer
        promises and leading dimensions are common to all proper branches.
        Recheck each distinct M, including the physical single-row selection,
        before substituting a single object into any of the dispatch plans.
        """
        reason = _mixed_reason(queries, selected, k)
        checks = []
        if reason == "compatible":
            sizes = dict.fromkeys(b["count"] for b in queries if b["count"] > 1)
            sizes[1] = None
            for rows in sizes:
                check = self._check_shared(plans[0][2], result, rows, k, n)
                checks.append(check)
                if check["check_status"]:
                    return "shape_unsupported", checks
                if check["workspace_bytes"]:
                    return "shared_workspace", checks
            for i, b in enumerate(queries):
                if b["count"] > 1:
                    lane, event, a, bx, cy, wp, xp, yp, _, offset = plans[i]
                    plans[i] = (lane, event, a, bx, cy, wp, xp, yp, result, offset)
        return reason, checks

    def _head_plan(self, x, weight, y, measured_branches, size, *, plans=None):
        if x.data_ptr() % 16 or y.data_ptr() % 16:
            raise RuntimeError("unaligned packed vocabulary activation")
        relation = endpoint_relation(tuple(b["count"] for b in measured_branches))
        if relation == "mixed" and (plans is None or len(plans) != len(measured_branches)
                                    or not vector_pitch(len(weight), x.size(1))):
            raise ValueError("unbound or unaligned mixed Head plan")
        selected, extra = None, {}
        if relation != "equal":
            with ExitStack() as temp:
                probe = []
                shape = (len(measured_branches),)
                paired = {"paired": shape} if relation == "mixed" else {}
                queries, _, _ = self._prepare(temp, x, weight, y, shape, receipts=probe, **paired)
                selected, = probe
        if relation == "mixed":
            reason, extra["shared_checks"] = self._share_selection(
                plans, queries[0][-2], measured_branches, selected, x.size(1), len(weight))
        else:
            reason = _head_reason(measured_branches, selected)
        return dict(input_shape=list(x.shape), input_stride=list(x.stride()),
                    input_offset=x.storage_offset(), weight_shape=list(weight.shape),
                    weight_stride=list(weight.stride()), weight_offset=weight.storage_offset(),
                    output_shape=list(y.shape), output_stride=list(y.stride()),
                    library_version=LIBRARY_VERSION, capability=list(CAPABILITY),
                    selected=selected, branches=measured_branches, planned_workspace_bytes=size,
                    eligible=reason == "compatible", reason=reason, **extra)

    def project_head(self, x, weight, lengths):
        """One complete vocabulary tile, never recompute an endpoint."""
        if (x.ndim != 2 or weight.ndim != 2 or x.storage_offset() != 0
                or any(t.stride() != (t.size(1), 1) for t in (x, weight))):
            raise ValueError("expected dense multi-owner full vocabulary projection")
        if type(lengths) not in (tuple, list) or any(type(n) is not int for n in lengths):
            raise ValueError("invalid Head owner partition")
        prompts = _groups(lengths, sum(lengths), self.capacity)
        if sum(prompts) >= 2**31:
            raise ValueError("out-of-range full Head geometry")
        actual = (1,)*len(prompts) if len(x) == len(prompts) else prompts
        if sum(actual) != len(x):
            raise ValueError("incomplete physical Head partition")
        relation = head_partition(prompts, actual, x.size(1), len(weight))
        if relation == "mixed":
            return self._project(x, weight, actual, head=True, paired=prompts)
        return self._project(x, weight, actual, head=True)

    def input_slice(self, x, weight, lengths, logical_lengths):
        """Use each prompt for the heuristic, then check and write only its live rows."""
        if (type(logical_lengths) is not tuple or type(lengths) is not tuple
                or len(logical_lengths) != len(lengths) or logical_lengths == lengths or x.ndim != 3
                or any(type(n) is not int or type(m) is not int or not 0 < m <= n < 2**31
                       for n, m in zip(logical_lengths, lengths, strict=True))):
            raise ValueError("invalid logical projection geometry")
        return self._project(x, weight, lengths, head=False, logical_lengths=logical_lengths)

    def input_group(self, x, weight, lengths):
        """Rank-only complete input. Bind real RMS output and dense BF16 weight placement.

        The standalone project() also supports offset/strided operator
        controls. Never assume that an arbitrary W view can reproduce an
        independently loaded dense weight. X/Y branch alignment is measured
        separately at each true row start by _prepare.
        """
        from .plan import ALIGNMENT_BYTES
        if (x.ndim != 3 or x.size(0) != 1 or x.storage_offset() or x.data_ptr() % VECTOR_BYTES
                or x.stride() != (x.size(1)*x.size(2), x.size(2), 1) or weight.ndim != 2
                or weight.stride() != (weight.size(1), 1) or weight.data_ptr() % ALIGNMENT_BYTES
                or weight.storage_offset()*weight.element_size() % ALIGNMENT_BYTES):
            raise ValueError("invalid complete input layout or dense weight alignment")
        return self._project(x, weight, lengths, head=False)

    def down_slice(self, x, weight, lengths, prompts):
        """Real Prefill Down, with one input and one destination per live row."""
        from .plan import ALIGNMENT_BYTES
        if (type(lengths) is not tuple or type(prompts) is not tuple
                or len(prompts) != len(lengths) or lengths == prompts
                or not any(q == p for q,p in zip(lengths,prompts,strict=True))
                or any(type(q) is not int or type(p) is not int or not 0 < q <= p < 2**31
                       for q,p in zip(lengths,prompts,strict=True))
                or x.ndim != 3 or x.size(0) != 1 or x.storage_offset() or x.data_ptr() % VECTOR_BYTES
                or x.stride() != (x.size(1)*x.size(2),x.size(2),1) or weight.ndim != 2
                or not down_origins(len(weight), x.size(-1), lengths)
                or weight.stride() != (weight.size(1),1) or weight.data_ptr() % ALIGNMENT_BYTES
                or weight.storage_offset()*weight.element_size() % ALIGNMENT_BYTES):
            raise ValueError("invalid partial Down matrix")
        return self._project(x, weight, lengths, head=False, down=prompts)

    def project(self, x, weight, lengths):
        return self._project(x, weight, lengths, head=False)

    def _project(self, x, weight, lengths, *, head, logical_lengths=None, paired=(), down=()):
        if (x.ndim not in (2, 3) or x.ndim == 3 and x.size(0) != 1 or weight.ndim != 2
                or x.size(-1) != weight.size(1) or x.size(-2)*weight.size(0)*2 >= 2**63
                or any(t.device != self.device or t.dtype != torch.bfloat16 or t.layout != torch.strided
                       or t.requires_grad or t.is_neg() or not _matrix_addressable(t) for t in (x, weight))):
            raise ValueError("expected row-dense BF16 CUDA projections")
        qkv = logical_lengths is not None
        sizes = _groups(lengths, x.size(-2), self.capacity, direct=qkv)
        direct = qkv and len(sizes) == 1
        with self._lock, torch.cuda.device(self.device), ExitStack() as stack:
            self._check()
            validate_environment()
            if (self._poisoned or torch.are_deterministic_algorithms_enabled()
                    or not torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
                    or torch.cuda.is_current_stream_capturing() or torch.is_autocast_enabled("cuda")):
                raise RuntimeError("invalid parallel projection precision or enclosing capture")
            caller = torch.cuda.current_stream(self.device).cuda_stream
            flat = x[0] if x.ndim == 3 else x
            y = x.new_empty((len(flat), len(weight)))
            extra, reductions = {}, {}
            if down:
                live, originals = [], []
                with ExitStack() as views:
                    plans, branches, size = self._prepare(
                        views, flat, weight, y, sizes, receipts=live, cuts=(down, originals))
                    reason = cut_reason(sizes, down, x.size(-1), live, originals, output_width=len(weight))
                    extra["down_plan"] = dict(actual=live, prompt_queries=originals, reason=reason,
                                              planned_workspace_bytes=size, weight_offset=weight.storage_offset(),
                                              eligible=reason == "compatible")
                    if reason == "compatible":
                        stack.enter_context(views.pop_all())
                if reason != "compatible":
                    del y
                    return torch.nn.functional.linear(x, weight), dict(implementation="linear", **extra)
                for i,(branch, plan, selected) in enumerate(zip(branches, plans, live, strict=True)):
                    # Regenerate from the actual arguments. Query and launch
                    # must not share mutable lists, even before serialization.
                    result = plan[-2]
                    stamp = sha256(bytes(result.algo)).hexdigest()
                    config = [self._lib.get("Config", result.algo, j) for j in range(7)]
                    if (any(selected[key] != value for key,value in self._down_caps(result.algo).items())
                            or stamp != selected["recipe_sha256"]
                            or config != selected["algorithm"] or config != branch["algorithm"]
                            or result.workspace != selected["workspace_bytes"]
                            or result.workspace != branch["workspace_bytes"]
                            or self._math_flags(result.algo) != selected["numerical_flags"]):
                        raise RuntimeError("Down algorithm changed before submission")
                    branch.update(algorithm=config, recipe_sha256=stamp)
                    if sizes[i]!=down[i] and config[3] in (2,4):
                        width = 4 if config[3] == 2 else 2
                        units = result.workspace//(sizes[i]*len(weight)*width)
                        reductions[i] = (branch,units)
            elif head:
                lead = []
                plans, branches, size = self._prepare(stack, flat, weight, y, sizes, receipts=lead, paired=paired)
                decision = self._head_plan(flat, weight, y, lead, size, plans=plans)
                extra["head_plan"] = decision
                if not decision["eligible"]:
                    # Only the pre-dispatch decision can reach this path.
                    # Drop the provisional output before ordinary F.linear.
                    del y
                    value = torch.nn.functional.linear(flat, weight)
                    if (list(value.shape) != decision["output_shape"]
                            or list(value.stride()) != decision["output_stride"]):
                        raise RuntimeError("unexpected full vocabulary projection layout")
                    return value, dict(implementation="linear", **extra)
                if paired:
                    for count, branch, plan in zip(paired, branches, plans, strict=True):
                        # Query and dispatch can have different output tiles.
                        # Bind to the actual argument retained for submission.
                        actual = plan[-2].algo
                        branch.update(recipe_source="selected" if count > 1 else "owner",
                                      algorithm=[self._lib.get("Config", actual, j) for j in range(7)],
                                      recipe_sha256=sha256(bytes(actual)).hexdigest())
            else:
                plans, branches, size = self._prepare(stack, flat, weight, y, sizes,
                                                       logical_lengths=logical_lengths)
            if len(plans) != len(sizes):
                raise RuntimeError("incomplete parallel projection plan")
            scratch = x.new_empty(size, dtype=torch.uint8) if size else None
            if scratch is not None and scratch.data_ptr() % _ALIGN:
                raise RuntimeError("unaligned cuBLASLt temporary workspace")
            try:
                if direct:
                    (_, _, a, b, c, wp, xp, yp, r, offset), = plans
                    branches[0]["stream"] = caller
                    alpha, beta = ct.c_float(1), ct.c_float(0)
                    addr = scratch.data_ptr()+offset if r.workspace else None
                    status = self._lib.call("Matmul", self._handle, self._op, ct.byref(alpha), wp, a, xp, b,
                                            ct.byref(beta), yp, c, yp, c, ct.byref(r.algo), addr, r.workspace, caller)
                    if status:
                        raise RuntimeError("single logical matmul failed")
                    topology = dict(matmul_status=status)
                else:
                    if reductions:
                        topology = self._submit(stack, plans, scratch, caller, reductions=reductions)
                    else:
                        topology = self._submit(stack, plans, scratch, caller)
            except BaseException:
                # Never reuse a branch after an interrupted or invalidated capture.
                self._poisoned = True
                raise
            value = y[None] if x.ndim == 3 else y
            detail = dict(input_shape=list(x.shape), input_stride=list(x.stride()),
                          input_offset=x.storage_offset(),
                          weight_shape=list(weight.shape), weight_stride=list(weight.stride()),
                          output_shape=list(value.shape), output_stride=list(value.stride()),
                          weight_offset=weight.storage_offset(), launches=1, workspace_bytes=size,
                          library_version=LIBRARY_VERSION, capability=list(CAPABILITY),
                          launch_stream=caller, branches=branches, **topology)
            if direct:
                return value, dict(implementation="logical_lt", logical_lt=detail)
            detail["capture_stream"] = self._capture.value
            return value, dict(implementation="logical_graph", logical_graph=detail, **extra)

    def close(self):
        with self._lock:
            if not self._closed:
                with torch.cuda.device(self.device):
                    self._check()
                    self._closed = True
                    self._stack.close()


def prompt_fragment(meta, lengths, live_shape, capacity):
    """Derive a singleton prompt layout from scheduler-owned data, never token values."""
    from .batch_schedule import WorkItemMeta
    if (type(meta) is not WorkItemMeta or type(meta.phase) is not str
            or any(type(field) is not tuple or len(field) != 1 for field in (
                meta.request_ids, meta.starts, meta.query_lengths, meta.generations))
            or type(meta.generations[0]) is not tuple or len(meta.generations[0]) != 2
            or type(capacity) is not int or not 0 < capacity < 2**31):
        raise ValueError("invalid single-owner work item")
    start, = meta.starts
    count, = meta.query_lengths
    if (type(start) is not int or type(count) is not int or start < 0 or count <= 0
            or start + count > capacity or not isinstance(live_shape, (tuple, list)) or len(live_shape) != 3
            or any(type(v) is not int or not 0 < v < 2**31 for v in live_shape)
            or tuple(live_shape[:2]) != (1, count)):
        raise ValueError("projection input differs from scheduled rows")
    if meta.phase == "decode":
        if start == 0 or count != 1 or lengths is not None:
            raise ValueError("invalid Decode continuation")
        return None
    if (meta.phase != "prefill" or type(lengths) is not tuple or len(lengths) != 1
            or type(lengths[0]) is not int or not start + count <= lengths[0] <= capacity):
        raise ValueError("inconsistent full prompt layout")
    return lengths if count < lengths[0] else None


def prompt_projection_support(device):
    """Report an unsupported environment before selecting any call, never retry a failed launch."""
    if torch.cuda.get_device_capability(device) != CAPABILITY:
        return "no pinned projection recipe for this architecture"
    if torch.are_deterministic_algorithms_enabled() or not torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction:
        return "framework precision settings differ from the pinned Lt contract"
    try:
        validate_environment()
    except ValueError as exc:
        return str(exc)
    try:
        # A matching package label does not prove the soname and symbols.
        # Probe before advertising the route, and bind the actual handle again
        # on construction. No failed query or launch may retry on Linear.
        _Library()
    except UnsupportedLtABI as exc:
        return str(exc)
    return None


class PromptProjection:
    """Single-request Prefill only. Full descriptor for selection, live descriptor for launch."""

    def __init__(self, device, capacity):
        if type(capacity) is not int or not 0 < capacity < 2**31:
            raise ValueError("invalid prompt reservation")
        self.capacity = capacity
        self.calls = 0
        self.live_reselections = 0
        self.peak = 0
        self.engine = GroupedProjection._prompt(device)

    def project(self, cache, value, weight):
        if self.engine._closed:
            raise RuntimeError("prompt projection has been closed")
        meta = getattr(cache, "work_item_meta", None)
        lengths = prompt_fragment(meta, getattr(cache, "prompt_lengths", None), value.shape, self.capacity)
        if lengths is None:
            return None
        y, receipt = self.engine.input_slice(value, weight, meta.query_lengths, lengths)
        observed = receipt["logical_lt"]
        if (observed["matmul_status"] != 0 or observed["launches"] != 1
                or observed["workspace_bytes"] > WORKSPACE_PER_STREAM
                or observed["branches"][0]["logical"] != lengths[0]
                or observed["branches"][0]["count"] != value.size(1)):
            raise RuntimeError("unbound prompt projection")
        self.calls += 1
        self.live_reselections += int("rejected_logical" in observed["branches"][0])
        self.peak = max(self.peak, observed["workspace_bytes"])
        return y, receipt

    def close(self):
        self.engine.close()
