"""Mixed-dtype streamed Embedding and LM Head."""

import math
import time

import torch

from . import dense_fusion, diagnostic_taps as taps
from .dense_compute import PACKED_LIVE_ROWS, gemm_receiver, linear_shape

from .multi_dtype_store import MultiDtypeStoreMode
from .providers.generic_cuda import deterministic_lm_head
from .specs import DTYPE_BYTES
from .vocab import deterministic_topk, merge_ordered_tiles, merge_topk, ordered_vocab_topk


_TORCH_DTYPES = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}


# Logical transfers remain bounded by the declared staging chunk. A larger
# contiguous projection reuses one already-reserved Transformer byte slot.
HEAD_TILE_BYTES = 64 * 1024 * 1024


def head_tile_rows(hidden_size, dtype_bytes, slot_bytes, chunk_rows, *, phase="prefill"):
    # Decode is a matrix-vector projection per owner. A smaller tile avoids
    # an alternate BF16 reduction observed on identical final hidden states.
    if phase not in ("prefill","decode"):
        raise ValueError("unknown projection phase")
    target = HEAD_TILE_BYTES if phase == "prefill" else HEAD_TILE_BYTES // 2
    per_row = hidden_size * dtype_bytes
    limit = min(target, slot_bytes) // per_row
    rows = max(1, limit // chunk_rows) * chunk_rows
    if rows * per_row > slot_bytes:
        raise ValueError("LM head transfer chunk does not fit the slot")
    return rows


def stage_embedding(source, ids, buffer):
    """Gather exactly the requested vocabulary rows into the caller-owned staging slot."""
    if (source.ndim != 2 or buffer.ndim != 2 or source.size(1) != buffer.size(1)
            or source.dtype != buffer.dtype or ids.ndim != 1 or ids.dtype != torch.long
            or not 0 < ids.numel() <= buffer.size(0)
            or source.device != buffer.device or ids.device != buffer.device):
        raise ValueError("invalid embedding staging geometry, type or capacity")
    rows = buffer[:ids.numel()]
    torch.index_select(source, 0, ids, out=rows)
    return rows


def _check_head_rows(hidden, geometry):
    if (hidden.ndim != 3 or hidden.size(0) != 1 or not geometry
            or any(type(q) is not int or type(m) is not int or q < 1 or q != m
                   for q, m in geometry)
            or sum(q for q, _ in geometry) != hidden.size(1)):
        raise ValueError("invalid head geometry")


def _head_binding(binding, vocab, counts, hidden_size):
    """Require one supported complete-owner selection for either weight source."""
    from .grouped_projection import GroupedProjection, head_partition
    if (type(binding) is not tuple or len(binding) != 3
            or type(binding[-1]) is not int or binding[-1] != vocab):
        raise ValueError("invalid logical Head vocabulary binding")
    handle, lengths, _ = binding
    if type(handle) is not GroupedProjection:
        raise ValueError("invalid logical Head owner geometry")
    head_partition(lengths, counts, hidden_size, vocab)
    return handle, lengths


def project_by_request(hidden, weight, geometry, storage, start, valid, observer, *,
                       packed_rows=False, projection_capture=None, final_work=None, head_bmm=None, head_graph=None):
    """Project only the live owner rows and the valid vocabulary range."""
    _check_head_rows(hidden, geometry)
    if (weight.ndim != 2 or not 0 < valid == len(weight)
            or hidden.size(2) != weight.size(1)):
        raise ValueError("invalid head weight geometry")
    if type(packed_rows) is not bool:
        raise ValueError("invalid packed head mode")
    # Keep the owner geometry separate from the physical projection widths.
    # The packed path submits one projection of [live rows, K] by [N, K].
    counts = tuple(q for q, _ in geometry)
    widths = (hidden.size(1),) if packed_rows else counts
    fused = dense_fusion.enabled("final_head")
    if (fused and not packed_rows) or (final_work is not None and not fused):
        raise ValueError("final_head requires all live rows in one projection")
    backend = "torch_linear_packed_live_rows" if packed_rows else "torch_linear_request_geometry"
    if head_bmm is not None:
        from .input_bmm import HeadBMM
        if (type(head_bmm) is not HeadBMM or not packed_rows or fused or not hidden.is_cuda
                or len(counts) < 2 or any(q != 1 for q in counts)
                or (projection_capture is not None and projection_capture[0].phase != "decode")):
            raise ValueError("head BMM requires a live packed multi-owner CUDA Decode")
        backend = "lt_head_bmm"
    if head_graph is not None:
        handle, lengths = _head_binding(head_graph, valid, counts, hidden.size(-1))
        if (not packed_rows or fused or head_bmm is not None
                or not hidden.is_cuda or start != 0
                or (projection_capture is not None and projection_capture[0].phase != "prefill")):
            raise ValueError("logical Head requires packed Prefill rows and the complete vocabulary")
    if final_work is not None and start == 0:
        backend = "cooperative"
    output = (None if len(widths) == 1 else
              hidden.new_empty((1, hidden.size(1), valid), dtype=torch.float32))
    cursor = 0
    for i, count in enumerate(widths):
        x = hidden[0, cursor:cursor+count]
        if fused:
            from .final_fusion import project_head
            y = project_head(x, weight, storage=storage, start=start, work=final_work)
        elif head_graph is not None:
            projection_stream = torch.cuda.current_stream(x.device).cuda_stream
            y, detail = handle.project_head(x, weight, lengths)
            if detail["head_plan"]["eligible"]:
                backend = "logical_graph"
                if (detail["implementation"] != backend
                        or detail["logical_graph"]["launch_stream"] != projection_stream):
                    raise RuntimeError("Head graph submitted outside the weight consumer stream")
            elif detail["implementation"] != "linear" or "logical_graph" in detail:
                raise RuntimeError("inconsistent pre-dispatch Head plan")
            detail["projection_stream"] = projection_stream
        elif head_bmm is not None:
            y, detail = head_bmm.project(x, weight, storage=storage, start=start)
        else:
            y = torch.nn.functional.linear(x, weight)
        if projection_capture is not None:
            meta, owners = projection_capture
            receipt = linear_shape(
                x, weight, y, meta=meta, owners=owners if packed_rows else (owners[i],),
                lengths=counts if packed_rows else (count,), layer=None, operation="lm_head",
                mode=PACKED_LIVE_ROWS if packed_rows else "requestwise",
                storage=storage, vocab_start=start)
            if backend == "cooperative":
                receipt["implementation"] = backend
                if final_work.vector_plan is not None:
                    receipt["vector_plan"] = final_work.vector_plan
            elif head_bmm is not None or head_graph is not None:
                receipt.update(detail)
            gemm_receiver()(receipt)
        if output is None:
            output = y.float().unsqueeze(0)
        else:
            output[0, cursor:cursor+count].copy_(y)
        del y
        if observer is not None:
            observer(dict(storage=storage, backend=backend,
                          row_start=cursor, row_end=cursor+count, vocab_start=start,
                          vocab_end=start+valid, m=count, n=len(weight), k=weight.shape[1]))
        cursor += count
    return output


class MixedVocabStreamingRuntime:
    def __init__(
        self,
        plan,
        store,
        transformer_runtime,
        embedding_staging_rows=256,
        profile=False,
    ):
        self.plan = plan
        self.vocab = plan.vocab
        self.store = store
        self.runtime = transformer_runtime
        self.device = transformer_runtime.device
        self.device_slots = transformer_runtime.transfer_slots
        self.copy_stream = transformer_runtime.copy_stream
        self.compute_stream = transformer_runtime.compute_stream
        self.coordinator = transformer_runtime.coordinator
        self.profile = bool(profile)
        self.requestwise_projection = False
        self.embedding_staging_rows = int(embedding_staging_rows)
        if self.embedding_staging_rows < 1:
            raise ValueError("embedding_staging_rows must be positive")
        self.stream_embedding = (self.vocab.embedding_mode == "streamed" and plan.units[0].layer_id == 0
                                 and self.vocab.embedding_name in plan.weights)
        self.stream_lm_head = (self.vocab.lm_head_mode == "streamed"
                               and self.vocab.lm_head_name in plan.weights)
        embedding_spec = plan.weights.get(self.vocab.embedding_name)
        lm_spec = plan.weights.get(self.vocab.lm_head_name)
        if lm_spec is not None and lm_spec.alias_of is not None:
            lm_spec = plan.weights[lm_spec.alias_of]
        if ((embedding_spec is not None and embedding_spec.quantization is not None)
                or (lm_spec is not None and lm_spec.quantization is not None)):
            raise ValueError("quantized vocabulary weights are not supported")
        self.embedding_spec = embedding_spec
        self.lm_spec = lm_spec
        self.embedding_staging = None
        self.embedding_ready = None
        if self.stream_embedding:
            self.embedding_staging = torch.empty(
                (self.embedding_staging_rows, plan.geometry.hidden_size),
                dtype=_TORCH_DTYPES[embedding_spec.storage_dtype],
                device="cpu",
                pin_memory=True,
            )
            self.embedding_ready = torch.cuda.Event(enable_timing=False)
        self.chunk_count = int(
            math.ceil(plan.geometry.vocab_size / float(self.vocab.chunk_rows))
        )
        self.ready_events = (
            [torch.cuda.Event(enable_timing=False) for _ in range(self.chunk_count)]
            if self.stream_lm_head
            else []
        )
        self.free_events = (
            [torch.cuda.Event(enable_timing=False) for _ in range(self.chunk_count)]
            if self.stream_lm_head
            else []
        )
        self.lm_head_input_ready = (
            torch.cuda.Event(enable_timing=False)
            if self.stream_lm_head
            else None
        )
        self.head_staging_slots = None
        if (
            self.stream_lm_head
            and store.mode == MultiDtypeStoreMode.PINNED_STAGING
        ):
            self.head_staging_slots = [
                torch.empty(
                    (
                        self.vocab.chunk_rows,
                        plan.geometry.hidden_size,
                    ),
                    dtype=_TORCH_DTYPES[lm_spec.storage_dtype],
                    device="cpu",
                    pin_memory=True,
                )
                for _ in self.device_slots
            ]
        self.last_profile = None
        self.last_embedding_wall_ms = 0.0
        self.last_embedding_copy_bytes = 0
        self.last_embedding_h2d_bytes = 0
        self._closed = False

    @property
    def extra_pinned_cpu_bytes(self):
        result = 0
        if self.embedding_staging is not None:
            result += self.embedding_staging.numel() * self.embedding_staging.element_size()
        if self.head_staging_slots is not None:
            result += sum(
                tensor.numel() * tensor.element_size()
                for tensor in self.head_staging_slots
            )
        return result

    def embedding(self, input_ids):
        if not self.stream_embedding:
            raise RuntimeError("embedding streaming is disabled")
        started = time.perf_counter()
        shape = tuple(input_ids.shape)
        ids = input_ids.detach().reshape(-1).to(device="cpu", dtype=torch.long)
        if ids.numel() > self.embedding_staging_rows:
            raise ValueError("embedding staging capacity exceeded")
        source = self.store.view(self.vocab.embedding_name)
        staging = stage_embedding(source, ids, self.embedding_staging)
        self.last_embedding_copy_bytes = staging.numel() * staging.element_size()
        self.last_embedding_h2d_bytes = self.last_embedding_copy_bytes
        output = torch.empty(
            (ids.numel(), self.plan.geometry.hidden_size),
            dtype=staging.dtype,
            device=self.device,
        )
        with torch.cuda.stream(self.copy_stream):
            output.copy_(staging, non_blocking=True)
            self.embedding_ready.record(self.copy_stream)
        taps.vocab("embedding_ready", self.copy_stream, self.embedding_ready,
                   nbytes=self.last_embedding_h2d_bytes)
        self.compute_stream.wait_event(self.embedding_ready)
        taps.vocab("embedding_wait", self.compute_stream, self.embedding_ready)
        self.last_embedding_wall_ms = (time.perf_counter() - started) * 1000.0
        return output.view(shape + (self.plan.geometry.hidden_size,))

    def _head_source(self, start, end, slot_index, previous_ready):
        source = self.store.view(self.vocab.lm_head_name)[start:end]
        if self.head_staging_slots is None:
            if not source.is_pinned():
                raise RuntimeError("full_pinned LM Head source is not pinned")
            return source, 0.0, 0.0
        wait_started = time.perf_counter()
        if previous_ready is not None:
            previous_ready.synchronize()
        copy_started = time.perf_counter()
        target = self.head_staging_slots[slot_index][: end - start]
        target.copy_(source)
        copied = time.perf_counter()
        return target, (copy_started - wait_started) * 1000.0, (
            copied - copy_started
        ) * 1000.0

    def _project_chunk(self, hidden_states, weight, start, receipts):
        """Record only successful projections using row and vocabulary half-open ranges."""
        rows, width = weight.shape
        if not self.requestwise_projection:
            partial = deterministic_lm_head(hidden_states, weight)
            if receipts is not None:
                receipts.append(dict(storage="streamed", backend="deterministic_cuda_fp32_accum_native_output",
                                     row_start=0, row_end=hidden_states.numel() // width,
                                     vocab_start=start, vocab_end=start+rows))
            return partial

        # A single-row GEMM keeps the projection independent of unrelated
        # requests even while they share the transferred vocabulary shard.
        parts = []
        for i, row in enumerate(hidden_states.reshape(-1, width).split(1)):
            parts.append(torch.nn.functional.linear(row, weight))
            if receipts is not None:
                dtype = "bf16" if weight.dtype == torch.bfloat16 else str(weight.dtype)
                receipts.append(dict(storage="streamed", backend="requestwise_torch_" + dtype,
                                     row_start=i, row_end=i+1, vocab_start=start, vocab_end=start+rows))
        return torch.cat(parts, dim=0).view(*hidden_states.shape[:-1], rows)

    def lm_head_topk(self, hidden_states, top_k=10, return_full_logits=False, *,
                     projection_observer=None, projection_geometry=None, projection_phase="prefill",
                     packed_rows=False, projection_capture=None, final_work=None, head_bmm=None, head_graph=None):
        if self._closed:
            raise RuntimeError("vocabulary runtime closed")
        if dense_fusion.enabled("final_head") and (not packed_rows or projection_geometry is None):
            raise ValueError("final_head requires a packed projection with live rows")
        if head_graph is not None:
            if (not packed_rows or projection_geometry is None or projection_phase != "prefill"
                    or dense_fusion.enabled("final_head") or head_bmm is not None):
                raise ValueError("invalid streamed logical Head binding")
            _head_binding(head_graph, self.plan.geometry.vocab_size,
                          tuple(q for q, _ in projection_geometry), self.plan.geometry.hidden_size)
        if head_bmm is not None and (not packed_rows or projection_geometry is None
                                     or projection_phase != "decode" or dense_fusion.enabled("final_head")):
            raise ValueError("streamed head BMM requires packed non-cooperative Decode")
        if (type(packed_rows) is not bool or
                (projection_geometry is None and (packed_rows or projection_capture is not None or final_work is not None))):
            raise ValueError("packed head requires live owner geometry")
        if projection_geometry is None:
            return self._lm_head_topk(hidden_states, top_k, return_full_logits, projection_observer, None, projection_phase)
        _check_head_rows(hidden_states, projection_geometry)
        if hidden_states.size(-1) != self.plan.geometry.hidden_size:
            raise ValueError("invalid LM head work geometry")
        buffers = (hidden_states, self.head_staging_slots, self.device_slots)
        if final_work is not None:
            buffers += (final_work,)
        with self.runtime.vocab_transfer(buffers):
            return self._lm_head_topk(hidden_states, top_k, return_full_logits,
                                      projection_observer, projection_geometry, projection_phase,
                                      packed_rows, projection_capture, final_work, head_bmm, head_graph)

    def _lm_head_topk(self, hidden_states, top_k, return_full_logits,
                      projection_observer, projection_geometry, projection_phase,
                      packed_rows=False, projection_capture=None, final_work=None, head_bmm=None, head_graph=None):
        if not self.stream_lm_head:
            raise RuntimeError("LM Head streaming is disabled")
        if top_k < 1 or top_k > self.plan.geometry.vocab_size:
            raise ValueError("top_k is outside vocabulary range")
        self.last_profile = None
        started = time.perf_counter()
        # The producer event covers the prepared rows, or the source hidden
        # states and row indices when the first tile also computes the norm.
        producer_stream = torch.cuda.current_stream(self.device)
        self.lm_head_input_ready.record(producer_stream)
        taps.vocab("head_input", producer_stream, self.lm_head_input_ready,
                   vocab_size=self.plan.geometry.vocab_size)
        self.compute_stream.wait_event(self.lm_head_input_ready)
        taps.vocab("head_wait", self.compute_stream, self.lm_head_input_ready)
        # A Head plan can retain the original Linear. Publish the producer
        # actually executed, including when external observation is disabled.
        receipts = [] if projection_observer is not None or head_graph is not None else None
        global_values = None
        global_indices = None
        logits = None
        if return_full_logits:
            logits = torch.empty(
                hidden_states.shape[:-1] + (self.plan.geometry.vocab_size,),
                dtype=torch.float32,
                device=self.device,
            )
        transferred = 0
        staged = 0
        staging_copy_ms = 0.0
        staging_wait_ms = 0.0
        slot_count = len(self.device_slots)
        chunk = self.vocab.chunk_rows
        grouped = projection_geometry is not None
        select = ordered_vocab_topk if grouped else deterministic_topk
        merge = merge_ordered_tiles if grouped else merge_topk
        tile_rows = (head_tile_rows(self.plan.geometry.hidden_size,
                                  DTYPE_BYTES[self.lm_spec.storage_dtype],
                                  self.device_slots[0].numel(), chunk, phase=projection_phase) if grouped else chunk)
        if head_graph is not None and tile_rows < self.plan.geometry.vocab_size:
            raise ValueError("logical Head requires a single vocabulary tile")
        per_tile = tile_rows // chunk
        for index in range(self.chunk_count):
            # Pinned chunks cycle independently of GPU slots, which are held
            # until all rows in that tile have been projected.
            slot_index = index % slot_count
            tile, offset = divmod(index, per_tile)
            device_index = tile % slot_count
            tile_start = tile * tile_rows
            start = index * self.vocab.chunk_rows
            end = min(start + self.vocab.chunk_rows, self.plan.geometry.vocab_size)
            rows = end - start
            source, wait_ms, copy_ms = self._head_source(
                start,
                end,
                slot_index,
                self.ready_events[index - slot_count] if index >= slot_count else None,
            )
            staging_wait_ms += wait_ms
            staging_copy_ms += copy_ms
            if self.head_staging_slots is not None:
                staged += source.numel() * source.element_size()
            if offset == 0 and tile >= slot_count:
                previous = (tile - slot_count + 1) * per_tile - 1
                self.copy_stream.wait_event(self.free_events[previous])
                taps.vocab("reuse", self.copy_stream, self.free_events[previous], slot=device_index)
            byte_count = source.numel() * source.element_size()
            with torch.cuda.stream(self.copy_stream):
                dst = self.device_slots[device_index]
                begin = offset * chunk * self.plan.geometry.hidden_size * source.element_size()
                dst[begin:begin+byte_count].copy_(
                    source.reshape(-1).view(torch.uint8),
                    non_blocking=True,
                )
                self.ready_events[index].record(self.copy_stream)
            if taps.enabled():
                taps.vocab("copy", self.copy_stream, self.ready_events[index], slot=device_index,
                           start=start, end=end, nbytes=byte_count, tile=tile)
            transferred += byte_count
            if offset + 1 < per_tile and index + 1 < self.chunk_count:
                continue
            # The final ready event covers all prior copies on this stream.
            self.compute_stream.wait_event(self.ready_events[index])
            taps.vocab("copy_wait", self.compute_stream, self.ready_events[index],
                       slot=device_index, tile=tile)
            with torch.cuda.stream(self.compute_stream):
                start = tile_start
                rows = end - start
                size = rows * self.plan.geometry.hidden_size * source.element_size()
                weight = dst[:size].view(_TORCH_DTYPES[self.lm_spec.storage_dtype]).view(
                    rows, self.plan.geometry.hidden_size)
                if grouped:
                    partial = project_by_request(hidden_states, weight, projection_geometry,
                                                 "streamed", start, rows,
                                                 receipts.append if receipts is not None else None,
                                                 packed_rows=packed_rows, projection_capture=projection_capture,
                                                 final_work=final_work, head_bmm=head_bmm, head_graph=head_graph)
                else:
                    partial = self._project_chunk(hidden_states, weight, start, receipts)
                local_k = min(top_k, rows)
                values, indices = select(partial, local_k)
                global_values, global_indices = merge(
                    global_values,
                    global_indices,
                    values,
                    indices + start,
                    top_k,
                )
                if logits is not None:
                    logits[..., start:end] = partial
                del partial, values, indices
                self.free_events[index].record(self.compute_stream)
                taps.vocab("retire", self.compute_stream, self.free_events[index], slot=device_index, tile=tile)
        self.coordinator.wait_event(self.free_events[-1])
        self.coordinator.synchronize()
        taps.vocab("drained", self.coordinator, self.free_events[-1])
        if final_work is not None:
            final_work.verify()
        self.last_profile = {
            "wall_ms": (time.perf_counter() - started) * 1000.0,
            "h2d_bytes": transferred,
            "lm_head_pageable_to_pinned_bytes": staged,
            "lm_head_pageable_to_pinned_ms": staging_copy_ms,
            "lm_head_buffer_wait_ms": staging_wait_ms,
            "chunk_count": self.chunk_count,
            "projection_tile_rows": tile_rows,
            "chunk_rows": self.vocab.chunk_rows,
            "embedding_wall_ms": self.last_embedding_wall_ms,
            "lm_head_backend": ("cooperative_first_tile" if final_work is not None
                                else receipts[0]["backend"] if head_graph is not None
                                else "lt_head_bmm" if head_bmm is not None
                                else "torch_linear_packed_live_rows" if packed_rows
                                else "torch_linear_request_geometry" if grouped
                                else "requestwise_torch_bf16" if self.requestwise_projection
                                else "deterministic_cuda_fp32_accum_native_output"),
        }
        if projection_observer is not None:
            # Observers cannot interrupt a shared slot while it is in flight.
            for receipt in receipts:
                projection_observer(receipt)
        return {
            "values": global_values,
            "indices": global_indices,
            "logits": logits,
        }

    def profile_stats(self):
        result = dict(self.last_profile or {})
        result["embedding_wall_ms"] = self.last_embedding_wall_ms
        result["embedding_pageable_to_pinned_bytes"] = self.last_embedding_copy_bytes
        result["embedding_h2d_bytes"] = self.last_embedding_h2d_bytes
        return result

    def resource_stats(self):
        return {
            "closed": self._closed,
            "pinned_bytes": (
                0 if self._closed else self.extra_pinned_cpu_bytes
            ),
            "event_count": (
                len(self.ready_events)
                + len(self.free_events)
                + int(self.embedding_ready is not None)
                + int(self.lm_head_input_ready is not None)
            ),
            "stream_embedding": self.stream_embedding,
            "stream_lm_head": self.stream_lm_head,
        }

    def close(self):
        if self._closed:
            return
        self.embedding_staging = None
        self.embedding_ready = None
        self.lm_head_input_ready = None
        self.head_staging_slots = None
        self.ready_events = []
        self.free_events = []
        self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
        return False
