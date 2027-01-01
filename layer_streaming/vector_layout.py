"""Observe cuBLASLt launch geometry before a cooperative Head.

Capture records descriptors on a private stream. No graph is instantiated
or launched and no input value participates in this choice. The caller owns
the real BF16 output storage. This diagnostic never allocates a trial matrix.
"""
from contextlib import ExitStack
import ctypes as ct
from dataclasses import dataclass, replace

import torch

from .grouped_projection import (GroupedProjection, _ACCUMULATOR_F32, _FMA, _HMMA, _INPUT_BF16,
                                 _THREAD_LOCAL, complete_stages, validate_environment)
from .input_bmm import CAPABILITY, LIBRARY_VERSION
from .projection_budget import VECTOR_BYTES, stage_pitch, valid_projection_grid, vector_pitch


class _Params(ct.Structure):
    """CUDA_KERNEL_NODE_PARAMS_v2 from the pinned CUDA 12.1 driver ABI."""
    _fields_ = [("fn", ct.c_void_p), ("grid", ct.c_uint*3), ("block", ct.c_uint*3),
                ("shared", ct.c_uint), ("params", ct.c_void_p), ("extra", ct.c_void_p),
                ("kernel", ct.c_void_p), ("context", ct.c_void_p)]


def _observe(handle, plan):
    stream, _, a, b, c, wp, xp, yp, r, offset = plan
    if r.workspace or offset or ct.sizeof(_Params) != 72:
        raise RuntimeError("unusable single-vector descriptor or driver ABI")
    graph = ct.c_void_p()
    driver = handle._driver
    getter = driver._api.cuGraphKernelNodeGetParams_v2
    getter.argtypes, getter.restype = [ct.c_void_p, ct.POINTER(_Params)], ct.c_int
    d = driver.call
    alpha, beta = ct.c_float(1), ct.c_float(0)
    with ExitStack() as resources:
        d("StreamBeginCapture_v2", stream, _THREAD_LOCAL)
        try:
            status = handle._lib.call("Matmul", handle._handle, handle._op, ct.byref(alpha),
                                      wp, a, xp, b, ct.byref(beta), yp, c, yp, c,
                                      ct.byref(r.algo), None, 0, stream)
        finally:
            # Never pass a partially captured graph to a live computation.
            try:
                d("StreamEndCapture", stream, ct.byref(graph))
            finally:
                if graph.value:
                    resources.callback(d, "GraphDestroy", graph)
        if not graph.value or status:
            raise RuntimeError("missing or failed single-vector capture")
        n, e = ct.c_size_t(), ct.c_size_t()
        d("GraphGetNodes", graph, None, ct.byref(n))
        d("GraphGetEdges", graph, None, None, ct.byref(e))
        if not n.value:
            raise RuntimeError("empty single-vector capture")
        seen = dict(nodes=n.value, edges=e.value, status=status, kind=None, grid=None, block=None, shared=None)
        if n.value == 1 and e.value == 0:
            node, kind = ct.c_void_p(), ct.c_int()
            d("GraphGetNodes", graph, ct.byref(node), ct.byref(n))
            if n.value != 1 or not node.value:
                raise RuntimeError("single-vector capture changed")
            d("GraphNodeGetType", node, ct.byref(kind))
            seen["kind"] = kind.value
            if kind.value == 0:
                params = _Params()
                d("GraphKernelNodeGetParams_v2", node, ct.byref(params))
                seen.update(grid=list(params.grid), block=list(params.block), shared=params.shared)
                if not valid_projection_grid(seen["grid"]):
                    raise RuntimeError("invalid vector kernel grid")
                if uses_static(seen):
                    # CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES belongs to this
                    # captured function, not the cooperative replacement.
                    attr, amount = driver._api.cuFuncGetAttribute, ct.c_int()
                    attr.argtypes, attr.restype = [ct.POINTER(ct.c_int), ct.c_int, ct.c_void_p], ct.c_int
                    if not params.fn:
                        raise RuntimeError("missing vector kernel function")
                    d("FuncGetAttribute", ct.byref(amount), 1, ct.c_void_p(params.fn))
                    if amount.value < 0:
                        raise RuntimeError("invalid static shared storage")
                    seen["static_shared"] = amount.value
        return seen


def uses_static(seen):
    return seen["kind"] == 0 and not seen["shared"] and seen["block"][1:] == [1,1]


def _geometry(seen, vocab, warp):
    """Single-warp logical groups from the first version of the descriptor."""
    if seen["kind"] != 0:
        return 0
    x, y, z = seen["block"]
    return x if (x > 1 and y > 1 and z == 1 and x*y == warp
                 and seen["grid"] == [(vocab + y-1)//y, 1, 1]) else 0


def layout(seen, vocab, hidden, warp, alignment):
    """Classify a prelaunch observation on the pinned BF16/FMA stack.

    The shared layout distinguishes space for the vector plus padded
    FP32 partials from partials alone. A warp-wide, unstaged CTA needs
    an extra check even on fully aligned rows. Unknown cases retain the
    original dot, with an explicit reason. No kernel ID is used.
    """
    width = _geometry(seen, vocab, warp)
    if width:
        return "warp_local", width
    if seen["kind"] == 0:
        x, y, z = seen["block"]
        if uses_static(seen) and x == 4*warp:
            # Four warps, two ordered dot groups per warp. On this pinned
            # producer only the two- and four-vector staging layouts have
            # been validated. Static storage includes one partial per thread.
            words = 2*x//warp
            tile = seen["static_shared"]//4 - x
            if (seen["static_shared"] % 4 == 0 and tile in (2*x,4*x)
                    and seen["grid"] == [(vocab+words-1)//words,1,1]):
                return "ordered_tiles", x//words
        if (1 < x <= warp and warp % x == 0 and y > 1 and z == 1 and warp < x*y <= 1024
                and seen["grid"] == [(vocab+y-1)//y, 1, 1]):
            partials = 4*(x+1)*y
            staged = 2*x*((hidden+x-1)//x)
            if seen["shared"] == partials + staged:
                return "staged_vector", x
            if seen["shared"] == partials:
                if x < warp:
                    return "cyclic_subgroup", x
                if vector_pitch(vocab, hidden) and alignment == [VECTOR_BYTES]*4:
                    return "check_alignment", warp
                return "scalar_pitch", 0
    return "other_layout", 0


def traversal(reason, width, observed):
    if not width:
        return {}
    stride = width if reason in ("cyclic_subgroup", "ordered_tiles") else 1
    tile = observed["static_shared"]//4 - observed["block"][0] if reason == "ordered_tiles" else 0
    return dict(k_stride=stride, k_tile=tile)


def sensitive(first, scalar):
    """Only the custom configuration may differ. Never test its value."""
    if any(first[k] != scalar[k] for k in ("numerical_flags", "workspace_bytes", "alignment")):
        return False
    # CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION is field 5 in cuBLASLt 12.1.
    delta = [i for i,(a,b) in enumerate(zip(first["algorithm"],scalar["algorithm"],strict=True))
             if a != b]
    return delta == [5]


def _decision(handle, norm, weight, scores, caller):
    lead = []
    extra = {}
    with ExitStack() as stack:
        plans, _, size = handle._prepare(stack, norm[0, :1], weight, scores[:1], (1,), receipts=lead)
        selected, = lead
        plan, = plans
        lane = plan[0].value
        attr, size_of_warp = handle._driver._api.cuDeviceGetAttribute, ct.c_int()
        attr.argtypes, attr.restype = [ct.POINTER(ct.c_int), ct.c_int, ct.c_int], ct.c_int
        # CU_DEVICE_ATTRIBUTE_WARP_SIZE from cuda.h, not a guessed model width.
        handle._driver.call("DeviceGetAttribute", ct.byref(size_of_warp), 10, handle._owner[1])
        warp = size_of_warp.value
        if not lane or lane == caller or warp != 32:
            raise RuntimeError("invalid vector query stream or warp")
        seen, width = None, 0
        if selected["algorithm"][2:4] != [1, 0]:
            reason = "split_k"
        elif size:
            reason = "workspace"
        elif selected["numerical_flags"] != _INPUT_BF16 | _ACCUMULATOR_F32 | _FMA:
            reason = "math"
        else:
            seen = _observe(handle, plan)
            reason, width = layout(seen, len(weight), weight.size(1), warp, selected["alignment"])
        del plans, plan
    if reason == "check_alignment":
        # Close the first descriptor stack before the second. Keep all
        # real addresses and leading dimensions. This inquiry uses only
        # GetHeuristic/AlgoCheck, with no capture, scratch or submission.
        contrast = []
        with ExitStack() as stack:
            alternate, _, _ = handle._prepare(
                stack, norm[0, :1], weight, scores[:1], (1,), receipts=contrast,
                alignment_floor=norm.element_size())
            if len(alternate) != 1 or alternate[0][0].value != lane:
                raise RuntimeError("scalar-alignment inquiry changed stream")
            scalar, = contrast
        extra["alignment_query"] = scalar
        if sensitive(selected, scalar):
            reason = "alignment_sensitive"
        else:
            reason, width = "no_alignment_evidence", 0
    extra.update(traversal(reason, width, seen))
    return dict(library_version=LIBRARY_VERSION, capability=list(CAPABILITY), warp=warp, lanes=width,
                reason=reason, selected=selected, observed=seen, query_stream=lane,
                instantiated=False, submitted=False, weight_offset=weight.storage_offset(),
                weight_stride=list(weight.stride()), rows=scores.size(0), k=weight.size(1), n=len(weight), **extra)


@dataclass(frozen=True)
class StageScope:
    """Physical bounds and logical matrices of one validated Prefill ticket."""
    lengths: tuple
    prompts: tuple
    endpoints: int
    limit: int
    interior: object = None
    starts: tuple | None = None

    def for_output(self, rows, order, *, starts=None):
        """Leave the compact result unchanged. Only widen a real full Head.

        An endpoint-only disagreement still allows every other row to use
        its matched owner and prompt order. No descriptor can refer past the
        actual storage. Both roles retain the old terminal arithmetic.
        """
        from .rms_layout import Order, interior_order, layout
        if self.interior is not None or self.starts is not None:
            raise ValueError("Prefill scope already partitioned")
        if rows != sum(self.lengths) or not 0 < self.endpoints < rows:
            return self
        if type(order) is not Order or order.rows != rows:
            raise ValueError("invalid full-row RMS order")
        if starts is not None:
            if (type(starts) is not tuple or len(starts) != len(self.lengths)
                    or any(type(s) is not int or s < 0 or s+q > p
                           for s,q,p in zip(starts,self.lengths,self.prompts,strict=True))
                    or sum(s+q == p for s,q,p in zip(starts,self.lengths,self.prompts,strict=True)) != self.endpoints):
                raise ValueError("unbound terminal rows")
            full = interior_order(self.lengths, starts, self.prompts, order.cols)
            if full is None:
                return self
            if replace(order, reason=full.reason) != full:
                raise ValueError("unbound interior reduction")
            return replace(self, interior=full, starts=starts)
        # Generation 15 also required agreement on terminal-only owners.
        if max(self.prompts) > rows or order.reason not in ("compatible", "endpoint_order"):
            return self
        full = layout(rows, order.cols)
        if not full.eligible or replace(order, reason=full.reason) != full:
            raise ValueError("unbound interior reduction")
        return replace(self, interior=full)

    def partition_fields(self, ordered):
        if self.interior is None:
            return {}
        extra = {}
        if self.starts is not None:
            from .rms_layout import interior_intervals
            count = sum(1 for _ in interior_intervals(self.lengths, self.starts, self.prompts))
            if count != len(self.lengths):
                extra["interior_owners"] = count
        return dict(partition=dict(source="valid_rows", count=self.endpoints,
                                   selection_bytes=self.endpoints*8, separate=not ordered,
                                   interior_rms=self.interior.fields(), **extra))

    def shapes(self, rows):
        total = sum(self.lengths)
        if (any(type(n) is not int or n <= 0 for n in (rows, self.limit))
                or type(self.endpoints) is not int or not 0 <= self.endpoints <= len(self.lengths)
                or not self.lengths or len(self.lengths) != len(self.prompts)
                or rows not in (total, self.endpoints)
                or any(type(q) is not int or type(p) is not int or not 0 < q <= p
                       for q,p in zip(self.lengths,self.prompts,strict=True))):
            raise ValueError("unbound Prefill projection scope")
        split = self.interior is not None
        lengths, prompts = self.lengths, self.prompts
        if self.starts is not None:
            from .rms_layout import interior_intervals
            if not split:
                raise ValueError("unbound interior owners")
            args = (lengths, self.starts, prompts)
            lengths = (q for _,q,_,_ in interior_intervals(*args))
            prompts = (p for _,_,_,p in interior_intervals(*args))
        ends = (self.endpoints, 1) if self.endpoints and not split else ()
        counts = tuple(dict.fromkeys((total, *lengths, *prompts, *ends)))
        if split and (rows != total or not 0 < self.endpoints < rows or self.interior.rows != rows
                      or not self.interior.eligible or max(counts) > rows):
            raise ValueError("invalid interior Prefill projection")
        if not split and max(counts) > (self.endpoints or total):
            return ()
        if len(counts) > self.limit:
            raise ValueError("exceeded cooperative projection budget")
        return counts


def stage_reason(k, selected):
    """The single accumulator traverses complete, unsplit BF16 K stages only."""
    if selected["algorithm"][2:4] != [1, 0]:
        return "split_k"
    if selected["workspace_bytes"]:
        return "workspace"
    if selected["numerical_flags"] != _INPUT_BF16 | _ACCUMULATOR_F32 | _HMMA:
        return "math"
    if not complete_stages(k, selected["algorithm"]):
        return "incomplete_stage"
    return None


def _prefill(handle, norm, weight, scores, caller, scope, ordered):
    n, k = weight.shape
    if (type(scope) is not StageScope or len(scope.lengths) > handle.capacity or type(ordered) is not bool
            or not stage_pitch(n, k) or weight.storage_offset() * weight.element_size() % 256
            or weight.data_ptr() % 256 or any(t.data_ptr() % VECTOR_BYTES for t in (norm, scores))):
        raise ValueError("incompatible cooperative Prefill storage")
    counts = scope.shapes(len(scores))
    queries, lane = [], None
    reason = "capacity" if not counts else None if ordered or scope.interior is not None else "rms_order"
    if reason is None:
        for m in counts:
            # Same base pointers on each inquiry. Whole-matrix pitches guarantee
            # the same 16-byte preference anywhere along the row dimension.
            with ExitStack() as stack:
                lead = []
                plans, _, _ = handle._prepare(stack, norm[0,:m], weight, scores[:m], (m,), receipts=lead)
                selected, = lead
                plan, = plans
                stream = plan[0].value
                if not stream or stream == caller or (lane is not None and lane != stream):
                    raise RuntimeError("unexpected cooperative Prefill observation stream")
                lane = stream
                reason = stage_reason(k, selected)
                observed = None
                if reason is None:
                    observed = _observe(handle, plan)
                    if observed["kind"] != 0 or observed["nodes"] != 1 or observed["edges"]:
                        reason = "topology"
                    elif not observed["shared"]:
                        reason = "shared"
                queries.append(dict(selected=selected, observed=observed))
                del plans, plan
            if reason is not None:
                break
    return dict(library_version=LIBRARY_VERSION, capability=list(CAPABILITY), rows=len(scores),
                k=k, n=n, weight_offset=weight.storage_offset(), weight_stride=list(weight.stride()),
                query_stream=lane, instantiated=False, submitted=False, queries=queries,
                reason=reason or "compatible", eligible=reason is None, **scope.partition_fields(ordered))


def measure(handle, norm, weight, scores, caller, *, scope=None, ordered=None):
    """Call after the weight wait, before the one live cooperative launch."""
    if (type(handle) is not GroupedProjection or norm.ndim != 3 or norm.size(0) != 1
            or weight.ndim != 2 or scores.shape != (norm.size(1), weight.size(0))
            or norm.size(2) != weight.size(1) or (scope is None and norm.size(1) > handle.capacity)
            or (scope is None) != (ordered is None)
            or norm.storage_offset() or scores.storage_offset()
            or any(t.device != handle.device or t.dtype != torch.bfloat16 or t.requires_grad or t.is_neg()
                   or t.layout != torch.strided or not t.is_contiguous() or not t.numel()
                   for t in (norm,weight,scores))):
        raise ValueError("expected live contiguous cooperative Head buffers")
    with handle._lock, torch.cuda.device(handle.device):
        validate_environment()
        handle._check()
        if (handle._poisoned or torch.are_deterministic_algorithms_enabled()
                or not torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
                or torch.cuda.is_current_stream_capturing() or torch.is_autocast_enabled("cuda")
                or torch.cuda.current_stream(handle.device).cuda_stream != caller):
            raise RuntimeError("invalid vector query precision or execution context")
        try:
            if scope is not None:
                return _prefill(handle, norm, weight, scores, caller, scope, ordered)
            return _decision(handle, norm, weight, scores, caller)
        except BaseException:
            handle._poisoned = True
            raise
