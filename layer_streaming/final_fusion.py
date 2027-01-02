"""Cooperative selected-row RMS plus the first vocabulary projection.

CUDA produces normalized BF16 rows and first-tile logits together. Every
subsequent tile consumes those same rows. CPU keeps the explicit two-stage
reference. Copy events and FP32 score buffers belong to the vocabulary runtime.
"""
from dataclasses import dataclass
import torch
from torch.nn import functional as F

from . import dense_fusion


def _cooperative_device(device):
    """Use the two-stage reference only on CPU."""
    if device.type not in ("cpu", "cuda"):
        raise ValueError("unsupported final projection device")
    return device.type == "cuda"


class EndpointRows:
    """Own the existing delivery index from preparation through last use.

    The Head producer event also publishes this index to streamed projection.
    Claim only after the layout inquiry. A rejected inquiry retains the same
    index for delivery, without exposing it as a cooperative kernel operand.
    """

    def __init__(self, ticket, prompts, width, budget, device):
        from .pipeline_window import Ticket
        from .rms_layout import interior_order, plan
        if (type(ticket) is not Ticket or ticket.phase != "prefill"
                or not 0 < len(ticket.valid_rows) < len(ticket.head_rows) == sum(ticket.lengths)
                or type(budget) is not int or budget < 8*len(ticket.valid_rows)
                or device.type != "cuda" or device.index != 0):
            raise ValueError("invalid partitioned result ownership or budget")
        self.order = plan(ticket.phase, width, ticket.lengths, ticket.starts, prompts,
                          ticket.valid_rows, head_rows=ticket.head_rows)
        if interior_order(ticket.lengths, ticket.starts, prompts, width) is None:
            raise ValueError("interior rows have no common reduction")
        self.ticket, self.prompts, self.device = ticket, prompts, device
        self._state = "created"
        with torch.inference_mode(False):
            self.indices = torch.tensor(ticket.valid_rows, device=device, dtype=torch.long)
        self._identity = (id(self.indices), self.indices.data_ptr(), self.indices._version)

    def _check(self, device, expected):
        take = self.indices
        if (device != self.device or self._state != expected or take is None
                or take.device != device or take.dtype != torch.long or take.layout != torch.strided
                or take.shape != (len(self.ticket.valid_rows),) or take.stride() != (1,)
                or take.storage_offset() or take.is_neg() or take.is_inference()
                or (id(take), take.data_ptr(), take._version) != self._identity):
            raise ValueError("changed or reused result index")

    def bind(self, scope, order, device):
        from .rms_layout import layout
        self._check(device, "created")
        if (scope.lengths != self.ticket.lengths or scope.prompts != self.prompts
                or scope.starts != self.ticket.starts
                or scope.endpoints != len(self.ticket.valid_rows) or order != self.order
                or scope.interior != layout(order.rows, order.cols)):
            raise ValueError("wrong row domains for result index")
        self._state = "inquiry"

    def claim(self, stream, operands):
        self._check(stream.device, "inquiry")
        storage = self.indices.untyped_storage().data_ptr()
        if any(t is not None and t.untyped_storage().data_ptr() == storage for t in operands):
            raise ValueError("result index storage overlaps a cooperative operand")
        self.indices.record_stream(stream)
        self._state = "claimed"
        return self.indices

    def finish(self, device, submitted):
        self._check(device, "claimed" if submitted else "inquiry")
        self._state = "ready"

    def consume(self, ticket, device):
        self._check(device, "ready")
        if ticket is not self.ticket:
            raise ValueError("result index belongs to another ticket")
        take, self.indices = self.indices, None
        take.record_stream(torch.cuda.current_stream(device))
        self._state = "delivered"
        return take


@dataclass
class FirstTile:
    hidden: torch.Tensor
    positions: torch.Tensor | None
    norm_weight: torch.Tensor
    epsilon: float
    normalized: torch.Tensor
    vocab_size: int
    scope: object
    storage: str | None = None
    cursor: int = 0
    vector_handle: object = None
    vector_plan: dict | None = None
    rms_order: object = None
    prefill: tuple | None = None
    selection: EndpointRows | None = None

    def claim(self, rows, w, storage, start):
        if (self.scope is not dense_fusion.current() or start != self.cursor or start+len(w) > self.vocab_size
                or (self.storage is not None and self.storage != storage)
                or (storage == "resident" and len(w) != self.vocab_size)
                or rows.shape != self.normalized.shape[1:] or rows.data_ptr() != self.normalized.data_ptr()
                or rows.device != self.normalized.device or rows.stride() != self.normalized.stride()[1:]
                or rows.dtype != self.normalized.dtype):
            raise ValueError("wrong final-head buffer, order or tile range")
        self.storage = storage
        self.cursor = -1  # An interrupted launch or observer cannot be retried.

    def verify(self):
        if self.scope is not dense_fusion.current() or self.cursor != self.vocab_size:
            raise RuntimeError("incomplete cooperative vocabulary projection")


def selected_input(hidden, positions, weight, epsilon, lengths, endpoints, vocab_size):
    """The scheduler checks the row IDs in begin(), before copying them to the device."""
    if (not dense_fusion.enabled("final_head") or not lengths or any(type(n) is not int or n < 1 for n in lengths)
            or hidden.ndim != 3 or hidden.shape[:2] != (1, sum(lengths)) or hidden.dtype != torch.bfloat16
            or weight.shape != (hidden.size(-1),) or weight.device != hidden.device or weight.dtype != hidden.dtype
            or type(vocab_size) is not int or vocab_size < 1):
        raise ValueError("invalid final normalization geometry")
    if positions is not None:
        if (positions.ndim != 1 or positions.dtype != torch.long or positions.device != hidden.device
                or not positions.is_contiguous() or positions.numel() != len(endpoints)):
            raise ValueError("invalid final projection ownership")
        if not endpoints:
            return None, (), None
        if not hidden.is_cuda and tuple(positions.tolist()) != endpoints:
            raise ValueError("selected positions changed before final projection")
    counts = lengths if positions is None or len(endpoints) == sum(lengths) else (1,)*len(endpoints)
    if _cooperative_device(hidden.device):
        # The first projected tile is the sole producer. Until its submission
        # only shape, dtype and storage metadata may be inspected.
        rows = hidden.new_empty((1, sum(counts), hidden.size(-1)))
        return rows, counts, FirstTile(hidden, positions, weight, epsilon, rows,
                                       vocab_size, dense_fusion.current())
    from .fusion_math import selected_rms
    rows = selected_rms(hidden, positions, weight, epsilon, layer=None)
    if rows.shape != (1, sum(counts), hidden.size(2)) or rows.dtype != hidden.dtype or rows.device != hidden.device:
        raise RuntimeError("selected RMS returned invalid projection input")
    return rows, counts, None


def project_head(x, w, *, storage, start, work=None):
    """Project every live row once against exactly this valid vocabulary range."""
    if (not dense_fusion.enabled("final_head") or storage not in ("resident", "streamed")
            or type(start) is not int or start < 0 or (storage == "resident" and start)
            or x.ndim != 2 or w.ndim != 2 or min(x.shape) < 1 or not len(w) or x.size(1) != w.size(1)
            or x.dtype != torch.bfloat16 or w.dtype != x.dtype or x.device != w.device
            or x.is_neg() or w.is_neg() or not x.is_contiguous() or not w.is_contiguous()):
        raise ValueError("expected live BF16 rows and a contiguous vocabulary tile")
    if _cooperative_device(x.device) != (work is not None):
        raise ValueError("CUDA final projection requires a bound cooperative first tile")
    if work is not None:
        work.claim(x, w, storage, start)
    cooperative = work is not None and start == 0
    if cooperative:
        from .fused_head_kernel import identity, launch
        binding = {}
        rms_detail = {}
        if work.rms_order is not None:
            binding.update(order=work.rms_order, rms_detail=rms_detail)
        if work.prefill is not None:
            if len(w) != work.vocab_size or work.rms_order is None or work.vector_handle is not None:
                raise ValueError("invalid cooperative Prefill projection")
            binding.update(prefill=work.prefill)
        if work.selection is not None:
            binding.update(selection=work.selection)
        if work.vector_handle is not None:
            if len(w) != work.vocab_size or work.vector_plan is not None:
                raise ValueError("invalid full-table cooperative projection")
            work.vector_plan = {}
            binding.update(query=work.vector_handle, detail=work.vector_plan)
        with dense_fusion.region("final_head", None):
            y = launch(work.hidden, work.positions, work.norm_weight, work.epsilon, work.normalized, w, **binding)
    else:
        with dense_fusion.region("final_head", None):
            y = F.linear(x, w)
    if y.shape != (len(x), len(w)) or y.dtype != torch.bfloat16 or y.device != x.device:
        raise RuntimeError("wrong final head output geometry")
    if cooperative:
        inputs = (work.hidden, work.norm_weight)
        if work.positions is not None:
            inputs += (work.positions,)
        inquiry = rms_detail.get("stage_plan", {})
        partitioned = inquiry.get("eligible", False) and "partition" in inquiry
        if partitioned:
            inputs += (work.selection.indices,)
        layout = {} if work.vector_plan is None else dict(vector_plan=work.vector_plan)
        actual = identity(vector=bool(work.vector_plan and work.vector_plan["lanes"]),
                          ordered=work.rms_order is not None and work.rms_order.eligible,
                          staged=inquiry.get("eligible", False) and not partitioned,
                          partitioned=partitioned)
        dense_fusion.record("final_head", "norm_projection", inputs+(w,), (work.normalized, y),
                            layer=None, precision="fp32_bf16_round", storage=storage,
                            vocab_start=0, vocab_end=len(w), epsilon=work.epsilon, identity=actual,
                            workspace_bytes=work.normalized.numel()*work.normalized.element_size(), **layout, **rms_detail)
    else:
        dense_fusion.record("final_head", "linear", (x, w), (y,), layer=None, precision="bf16",
                            storage=storage, vocab_start=start, vocab_end=start+len(w))
    if work is not None:
        work.cursor = start+len(w)
    return y
