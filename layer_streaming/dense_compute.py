"""Optional compact Dense computation and host-only observations of projections.

Packed projections share existing contiguous token rows. Attention, KV
ownership and sampling are unchanged. Different M values may select different
reduction algorithms. This is an experimental numerical mode.
"""

from contextlib import contextmanager
from contextvars import ContextVar


PACKED_LIVE_ROWS = "packed_live_rows"
_gemm_receiver = ContextVar("dense_gemm_receiver", default=None)


def packed_mode(mode, requestwise):
    if mode is None:
        return False
    if type(mode) is not str or mode != PACKED_LIVE_ROWS or requestwise is not False:
        raise ValueError("packed_live_rows requires requestwise_linear=False")
    return True


@contextmanager
def capture_gemm_shapes(callback):
    """Observe submitted projections, including explicitly marked cooperative heads.

    Receipts contain host metadata only. They describe operator submissions,
    not CUDA completions or the implementation chosen inside a BLAS library.
    """
    if not callable(callback):
        raise TypeError("GEMM shape receiver must be callable")
    token = _gemm_receiver.set(callback)
    try:
        yield
    finally:
        _gemm_receiver.reset(token)


def gemm_receiver():
    return _gemm_receiver.get()


def row_tile_height(m):
    """Largest complete multirow tile, without padding, tails or per-owner cuts."""
    if m > 128:
        return next((h for h in range(128, 15, -1) if m % h == 0), None)
    return None


def column_tile_count(m, n):
    """An odd factor puts the Gate/Up join inside the middle tile."""
    if m > 128 and row_tile_height(m) is None:
        return next((b for b in range(3, n//16 + 1, 2) if n % b == 0), None)
    return None


def gate_tiles(executor, operation, x, n):
    spec = getattr(getattr(executor, "_pipeline_binding", None), "spec", None)
    if (getattr(spec, "gate_row_tiles", False) is not True
            or operation not in ("gate_proj", "up_proj", "gate_up")
            or executor.dense_compute_mode != PACKED_LIVE_ROWS
            or executor.kv_cache.work_item_meta.phase != "prefill" or not x.is_cuda):
        return None
    import torch
    if x.dtype != torch.bfloat16:
        return None
    m = x.shape[1]
    h = row_tile_height(m)
    if h is not None:
        return "row", h
    b = column_tile_count(m, n)
    return ("column", b) if b is not None else None


def _check_tiles(x, matrix):
    import torch
    if (x.ndim != 3 or x.size(0) != 1 or not x.is_contiguous()
            or matrix.ndim != 2 or matrix.size(1) != x.size(2) or not matrix.is_contiguous()
            or matrix.device != x.device or matrix.dtype != x.dtype or x.dtype != torch.bfloat16):
        raise ValueError("invalid packed BF16 operands")


def _tile_receipt(implementation, left, right, output):
    receipt = {}
    for name, operand in (("input", left), ("weight", right), ("output", output)):
        receipt[name + "_shape"] = list(operand.shape)
        receipt[name + "_stride"] = list(operand.stride())
    return {"implementation": implementation, implementation: receipt}


def input_projection(executor, operation):
    """Return the admitted projection only for a full, multi-owner Decode."""
    binding = getattr(executor, "_pipeline_binding", None)
    if (getattr(getattr(binding, "spec", None), "decode_input_bmm", False) is not True
            or operation not in ("q_proj", "k_proj", "v_proj", "qkv", "gate_proj", "up_proj", "gate_up")):
        return None
    meta = executor.kv_cache.work_item_meta
    if meta.phase != "decode" or meta.width == 1:
        return None
    if (executor.dense_compute_mode != PACKED_LIVE_ROWS or meta.width < 2
            or getattr(binding, "input_bmm", None) is None):
        raise ValueError("missing live Decode input BMM binding")
    return binding.input_bmm


def _owner_binding(executor, spec, ticket, meta, *, inputs=False):
    from .grouped_projection import GroupedProjection
    from .pipeline_window import Ticket
    from tools.t08_controls import MATH_POLICY

    handle = getattr(executor._pipeline_binding, "grouped_projection", None)
    if (type(ticket) is not Ticket or ticket.phase != meta.phase or ticket.ids != meta.request_ids
            or ticket.starts != meta.starts or ticket.lengths != meta.query_lengths):
        raise ValueError("unbound owner projection")
    if (executor.dense_compute_mode != PACKED_LIVE_ROWS or type(handle) is not GroupedProjection
            or getattr(spec, "math_policy", None) != MATH_POLICY
            or (spec.decode_input_bmm if inputs else spec.decode_output_bmm) is not True
            or spec.preparation is None or spec.preparation.streams != handle.capacity
            or handle.capacity < meta.width):
        raise ValueError("missing live packed projection binding")
    if meta.phase == "decode":
        if (meta.width > spec.preparation.max_decode or ticket.valid_rows != tuple(range(meta.width))
                or ticket.head_rows != ticket.valid_rows or ticket.input_end_rows != ticket.valid_rows
                or any(n != 1 for n in ticket.lengths)):
            raise ValueError("invalid live Decode projection")
    return handle


def rms_order(executor, *, head=False):
    """Use the explicit logical reduction policy, never infer it from a fusion."""
    spec = getattr(getattr(executor, "_pipeline_binding", None), "spec", None)
    if getattr(spec, "decode_down_warp", False) is not True:
        return None
    from tools.t08_controls import MATH_POLICY
    from .pipeline_window import Ticket
    from .rms_layout import plan
    meta = executor.kv_cache.work_item_meta
    ticket = getattr(executor.kv_cache, "_pipeline_ticket", None)
    name = "final_head" if head else "residual_rms"
    if (spec.math_policy != MATH_POLICY or not spec.decode_output_bmm or name not in spec.fusions
            or executor.dense_compute_mode != PACKED_LIVE_ROWS or spec.device.type != "cuda"
            or type(ticket) is not Ticket or ticket.phase != meta.phase or ticket.ids != meta.request_ids
            or ticket.starts != meta.starts or ticket.lengths != meta.query_lengths
            or meta.width != len(ticket.lengths)):
        raise ValueError("unbound logical RMS execution")
    return plan(meta.phase, spec.plan.geometry.hidden_size, ticket.lengths, ticket.starts,
                executor.kv_cache._pipeline_prompts, ticket.valid_rows,
                head_rows=ticket.head_rows if head else None)


def prefill_head(executor, counts, order):
    """Bind the shared layout inquiry to the same owners as the RMS operation."""
    spec = getattr(getattr(executor, "_pipeline_binding", None), "spec", None)
    if getattr(spec, "decode_down_warp", False) is not True:
        return None
    meta = executor.kv_cache.work_item_meta
    if meta.phase != "prefill":
        return None
    from .input_bmm import head_layout
    from .projection_budget import stage_pitch
    from .vector_layout import StageScope
    g = spec.plan.geometry
    if not stage_pitch(g.vocab_size, g.hidden_size) or head_layout(spec.plan, phase="prefill")[0] != g.vocab_size:
        return None
    ticket = getattr(executor.kv_cache, "_pipeline_ticket", None)
    handle = _owner_binding(executor, spec, ticket, meta)
    selected = ticket.head_rows == ticket.valid_rows
    if ("final_head" not in spec.fusions or spec.decode_head_bmm or not spec.preparation.stage_lookups
            or counts != ((1,)*len(ticket.valid_rows) if selected else ticket.lengths)):
        raise ValueError("unbound cooperative Prefill geometry")
    scope = StageScope(ticket.lengths, executor.kv_cache._pipeline_prompts, len(ticket.valid_rows),
                       spec.preparation.stage_lookups)
    return handle, scope.for_output(sum(counts), order, starts=ticket.starts)


def vector_head(executor, counts):
    """Only the explicitly bound whole-vocabulary cooperative Decode may query one row."""
    spec = getattr(getattr(executor, "_pipeline_binding", None), "spec", None)
    if getattr(spec, "decode_down_warp", False) is not True:
        return None
    meta = executor.kv_cache.work_item_meta
    if meta.phase != "decode":
        return None
    from .input_bmm import head_layout
    if head_layout(spec.plan, phase="decode")[0] != spec.plan.geometry.vocab_size:
        return None
    if (not spec.preparation.vector_head or "final_head" not in spec.fusions or spec.decode_head_bmm
            or type(meta.width) is not int or meta.width <= 0 or counts != meta.query_lengths
            or len(counts) != meta.width or any(type(n) is not int or n != 1 for n in counts)):
        raise ValueError("unbound cooperative Decode geometry")
    return _owner_binding(executor, spec, getattr(executor.kv_cache, "_pipeline_ticket", None), meta)


def grouped_projection(executor, operation, *, head_counts=None):
    """Resolve the ordered owner partition and (for cut inputs) the full prompt geometry."""
    binding = getattr(executor, "_pipeline_binding", None)
    spec = getattr(binding, "spec", None)
    head = operation == "lm_head"
    qkv = operation in ("q_proj", "k_proj", "v_proj")
    inputs = qkv or operation in ("gate_proj", "up_proj")
    if inputs:
        if getattr(spec, "decode_input_bmm", False) is not True or spec.fusions:
            return None
    elif getattr(spec, "decode_down_warp", False) is not True or (not head and operation != "down_proj"):
        return None
    if head and (not spec.decode_head_bmm or head_counts is None or "final_head" in spec.fusions):
        return None
    meta = executor.kv_cache.work_item_meta
    if (inputs or head) and meta.phase == "decode":
        return None
    lengths = tuple(meta.query_lengths)
    if (meta.phase not in ("prefill", "decode") or type(meta.width) is not int
            or meta.width != len(lengths) or not lengths or any(type(n) is not int or n <= 0 for n in lengths)):
        raise ValueError("invalid packed projection partition")
    if not inputs and meta.width == 1:
        return None
    ticket = getattr(executor.kv_cache, "_pipeline_ticket", None)
    if meta.phase == "decode":
        return _owner_binding(executor, spec, ticket, meta), lengths
    from .pipeline_window import Ticket
    if (type(ticket) is not Ticket or ticket.phase != meta.phase or ticket.ids != meta.request_ids
            or ticket.starts != meta.starts or ticket.lengths != lengths):
        raise ValueError("unbound logical Prefill projection")
    complete = not any(ticket.starts) and ticket.valid_rows == ticket.input_end_rows
    if inputs:
        prompts = getattr(executor.kv_cache, "_pipeline_prompts", None)
        if complete:
            if meta.width == 1:
                return None
            if (type(prompts) is not tuple or prompts != lengths or any(type(v) is not int for v in prompts)
                    or len(lengths) > getattr(spec.preparation, "input_owners", 0)):
                raise ValueError("unbound complete input projection")
            return _owner_binding(executor, spec, ticket, meta, inputs=True), lengths
        if not qkv:
            return None
    if not complete:
        if head:
            return None
        if inputs:
            if not getattr(spec.preparation, "logical_qkv", False):
                raise ValueError("unbound original prompt geometry")
        else:
            from .projection_budget import down_origins
            g = spec.plan.geometry
            if not down_origins(g.hidden_size, g.intermediate_size, lengths):
                return None
        prompts = getattr(executor.kv_cache, "_pipeline_prompts", None)
        if (type(prompts) is not tuple or len(prompts) != meta.width or prompts == lengths
                or any(type(p) is not int or type(start) is not int or start < 0 or not start + m <= p < 2**31
                       or (p == start + m) != (end in ticket.valid_rows)
                       for p, start, m, end in zip(prompts, ticket.starts, lengths,
                                                   ticket.input_end_rows, strict=True))):
            raise ValueError("unbound original prompt geometry")
        if not inputs:
            # Keep the existing packed implementation if no complete
            # owner would lose its original projection inside this ticket.
            cuts = sum(p != q for p,q in zip(prompts,lengths,strict=True))
            if cuts == len(lengths):
                return None
            queries = len(lengths) + cuts
            from .projection_budget import DOWN_CAP_BYTES
            if (queries > getattr(spec.preparation, "down_queries", 0)
                    or getattr(spec.preparation,"down_cap_bytes",0) != DOWN_CAP_BYTES*spec.preparation.down_queries):
                raise ValueError("missing partial Down budget")
        return _owner_binding(executor, spec, ticket, meta, inputs=inputs), lengths, prompts
    if not head:
        return _owner_binding(executor, spec, ticket, meta), lengths
    from .grouped_projection import endpoint_relation, head_partition
    from .projection_budget import vector_pitch
    relation = endpoint_relation(lengths)
    if (type(head_counts) is not tuple or any(type(v) is not int or v <= 0 for v in head_counts)
            or any(type(v) is not int for v in ticket.head_rows)):
        raise ValueError("invalid logical Head selection")
    if ticket.head_rows == ticket.valid_rows:
        if head_counts != (1,) * len(ticket.valid_rows):
            raise ValueError("invalid ordinary projection selection")
        if relation == "subset":
            return None
    elif (head_counts != lengths or len(ticket.head_rows) != sum(lengths)
          or any(i != row for i, row in enumerate(ticket.head_rows))):
        raise ValueError("unbound full-row Head projection")
    g = spec.plan.geometry
    if relation == "mixed" and not vector_pitch(g.vocab_size, g.hidden_size):
        return None
    head_partition(lengths, head_counts, g.hidden_size, g.vocab_size)
    from .input_bmm import head_layout
    if head_layout(spec.plan, phase="prefill")[0] != spec.plan.geometry.vocab_size:
        return None
    if not getattr(spec.preparation, "logical_head", False):
        raise ValueError("missing full-row Head projection budget")
    if relation == "mixed" and (len(lengths) > spec.preparation.mixed_owners
                                or len(set(lengths)) > spec.preparation.mixed_checks):
        raise ValueError("missing mixed Head workspace")
    return _owner_binding(executor, spec, ticket, meta), lengths


def output_projection(executor, operation):
    """Explicit per-operation bindings on the packed residual path only."""
    binding = getattr(executor, "_pipeline_binding", None)
    spec = getattr(binding, "spec", None)
    if operation == "o_proj" and getattr(spec, "decode_o_lt", False) is True:
        from .input_bmm import OutputBMM
        expected, projection = OutputBMM, getattr(binding, "output_lt", None)
    elif operation == "down_proj" and getattr(spec, "decode_down_warp", False) is True:
        from .down_warp import DownWarp
        expected, projection = DownWarp, getattr(binding, "down_warp", None)
    else:
        return None
    meta = executor.kv_cache.work_item_meta
    if meta.phase != "decode":
        return None
    lengths = meta.query_lengths
    if (type(meta.width) is not int or meta.width < 1 or len(lengths) != meta.width
            or any(type(n) is not int or n != 1 for n in lengths)):
        raise ValueError("expected one Decode row per live owner")
    if meta.width == 1:
        return None
    if (getattr(spec, "decode_output_bmm", False) is not True
            or executor.dense_compute_mode != PACKED_LIVE_ROWS or type(projection) is not expected):
        raise ValueError("missing live Decode output projection binding")
    return projection


def use_output_bmm(executor, operation):
    """Opt in only the two projections that feed Decode residual additions."""
    spec = getattr(getattr(executor, "_pipeline_binding", None), "spec", None)
    if (getattr(spec, "decode_output_bmm", False) is not True
            or operation not in ("o_proj", "down_proj")):
        return False
    meta = executor.kv_cache.work_item_meta
    return meta.phase == "decode" and meta.width > 1


def output_bmm(x, matrix):
    """One strided batch of output columns, each consuming all packed rows.

    The left operand is shared. The right is the original transfer-slot view.
    Write directly into a single contiguous [1,M,N] activation.
    """
    import torch
    _check_tiles(x, matrix)
    m, n, k = x.size(1), matrix.size(0), x.size(2)
    if m <= 1 or n < 1 or k < 1:
        raise ValueError("expected multiple packed Decode rows and nonempty output geometry")
    left = x.as_strided((n, m, k), (0, k, 1))
    right = matrix.view(n, k, 1)
    output = x.new_empty((1, m, n))
    target = output.view(m, n, 1).transpose(0, 1)
    actual = torch.bmm(left, right, out=target)
    if (actual.data_ptr() != output.data_ptr() or actual.shape != (n, m, 1)
            or actual.stride() != (1, n, 1)):
        raise RuntimeError("incorrect packed Decode output geometry")
    return output, _tile_receipt("output_bmm", left, right, actual)


def _row_bmm(x, matrix, height):
    """One strided batched product on all live rows and one shared weight.

    In the fused case N still spans Gate and Up together. Return only host
    metadata about the submitted views, never a reference to the live slot.
    """
    import torch
    _check_tiles(x, matrix)
    if type(height) is not int or row_tile_height(x.size(1)) != height:
        raise ValueError("invalid packed BF16 row tiles")
    batch = x.size(1) // height
    left = x.view(batch, height, x.size(2))
    right = matrix.t().expand(batch, -1, -1)
    output = torch.bmm(left, right)
    if (output.dtype != x.dtype or output.device != x.device or not output.is_contiguous()
            or output.shape != (batch, height, matrix.size(0))):
        raise RuntimeError("incorrect packed BF16 row product")
    return output.view(1, x.size(1), matrix.size(0)), _tile_receipt("row_bmm", left, right, output)


def _column_bmm(x, matrix, batch):
    """Write disjoint column tiles directly into one contiguous output."""
    import torch
    _check_tiles(x, matrix)
    m, n, k = x.size(1), matrix.size(0), x.size(2)
    if type(batch) is not int or column_tile_count(m, n) != batch:
        raise ValueError("invalid packed BF16 column tiles")
    width = n // batch
    left = x.expand(batch, -1, -1)
    right = matrix.view(batch, width, k).transpose(1, 2)
    output = x.new_empty((1, m, n))
    target = output.view(m, batch, width).transpose(0, 1)
    actual = torch.bmm(left, right, out=target)
    if (actual.data_ptr() != output.data_ptr() or actual.shape != (batch, m, width)
            or actual.stride() != (width, n, 1)):
        raise RuntimeError("incorrect packed BF16 column product")
    return output, _tile_receipt("column_bmm", left, right, actual)


def tiled_gate(x, matrix, tiles):
    axis, size = tiles
    if axis == "row":
        return _row_bmm(x, matrix, size)
    if axis == "column":
        return _column_bmm(x, matrix, size)
    raise ValueError("unknown packed projection tiles")


def linear_shape(x, weight, y, *, meta, owners, lengths, layer, operation, mode,
                 storage=None, vocab_start=None):
    """Read real operands. A rank-two LM head has no physical B or T axis."""
    if x.ndim == 3:
        b, t, k = x.shape
        m = b * t
    elif x.ndim == 2:
        b = t = None
        m, k = x.shape
    else:
        raise ValueError("expected [B,T,K] or [M,K] for a Dense projection")
    n, columns = weight.shape
    if (columns != k or tuple(y.shape) != (*x.shape[:-1], n)
            or len(owners) != len(lengths) or sum(lengths) != m):
        raise ValueError("Linear operands disagree with the live owner rows")
    return dict(phase=meta.phase, layer=layer, operation=operation, mode=mode,
                logical_width=meta.width, owner_ids=tuple(owners), rows_per_owner=tuple(lengths),
                b=b, t=t, m=m, n=n, k=k, input_shape=tuple(x.shape),
                weight_shape=tuple(weight.shape), output_shape=tuple(y.shape),
                dtype=str(x.dtype), device=str(x.device), storage=storage, vocab_start=vocab_start)
