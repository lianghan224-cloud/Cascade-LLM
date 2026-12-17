"""Shape-aware Full/Chunked Prefill and Decode routing contract."""

from enum import Enum

import torch


class PagedWorkload(str, Enum):
    FULL_PREFILL = "full_prefill"
    CHUNKED_PREFILL = "chunked_prefill"
    DECODE = "decode"
    SHORT_SUFFIX = "short_suffix"

    @property
    def backend_method(self):
        return "decode" if self == PagedWorkload.DECODE else "prefill"

    @property
    def capability_phase(self):
        return "decode" if self == PagedWorkload.DECODE else "prefill"


def classify_paged_workload(request, phase=None):
    """Classify without treating every Q>1 workload as generic prefill."""

    if isinstance(phase, PagedWorkload):
        normalized = phase.value
    elif phase is None:
        normalized = None
    elif isinstance(phase, str):
        normalized = phase.lower().replace("-", "_")
    else:
        raise ValueError("paged workload phase must be a string or PagedWorkload")
    explicit = {item.value: item for item in PagedWorkload}
    if normalized not in {None, "prefill", *explicit}:
        raise ValueError("unknown paged workload phase {!r}".format(normalized))

    batch = getattr(request, "batch_view", request)
    host_query = getattr(batch, "host_query_lengths", None)
    host_sequence = getattr(batch, "host_sequence_lengths", None)
    if (host_query is None) != (host_sequence is None):
        raise ValueError("paged workload requires both host length arrays")
    if host_query is None:
        if (hasattr(batch, "host_query_lengths")
                and hasattr(batch, "host_sequence_lengths")):
            raise ValueError("prepared paged workload requires host length metadata")
        query_tensor = batch.query_lengths
        sequence_tensor = batch.sequence_lengths
        if (query_tensor.device.type == "cuda"
                or sequence_tensor.device.type == "cuda"):
            raise ValueError("CUDA paged workload requires host length metadata")
        integer_dtypes = {
            torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8,
        }
        if (query_tensor.dtype not in integer_dtypes
                or sequence_tensor.dtype not in integer_dtypes):
            raise TypeError("paged workload length tensors must contain integers")
        if query_tensor.ndim != 1 or sequence_tensor.ndim != 1:
            raise ValueError("paged workload length tensors must be one-dimensional")
        query_lengths = tuple(query_tensor.tolist())
        sequence_lengths = tuple(sequence_tensor.tolist())
    else:
        if (not isinstance(host_query, tuple)
                or not isinstance(host_sequence, tuple)
                or any(type(item) is not int for item in host_query + host_sequence)):
            raise TypeError("paged workload host lengths must be integer tuples")
        query_lengths = host_query
        sequence_lengths = host_sequence
    batch_size = getattr(batch, "batch_size", len(query_lengths))
    if type(batch_size) is not int:
        raise TypeError("paged workload batch size must be an integer")
    if (len(query_lengths) != len(sequence_lengths)
            or len(query_lengths) != batch_size):
        raise ValueError("paged workload lengths do not match batch")
    if not query_lengths:
        raise ValueError("paged workload requires a non-empty batch")
    if any(query <= 0 or sequence <= 0 or query > sequence
           for query, sequence in zip(query_lengths, sequence_lengths)):
        raise ValueError("paged workload host lengths are invalid")
    query_positions = getattr(batch, "query_positions", None)
    if query_positions is not None and sum(query_lengths) != int(query_positions.numel()):
        raise ValueError("paged workload host query lengths do not match query positions")
    maximum = max(query_lengths)
    full_prefill = all(
        query == sequence for query, sequence in zip(query_lengths, sequence_lengths)
    )
    if normalized in explicit:
        valid = {
            "full_prefill": full_prefill,
            "chunked_prefill": not full_prefill and maximum > 4,
            "decode": not full_prefill and maximum == 1,
            "short_suffix": not full_prefill and maximum <= 4,
        }
        if not valid[normalized]:
            raise ValueError(
                "paged workload {} does not match query lengths {} and sequence lengths {}".format(
                    normalized, query_lengths, sequence_lengths
                )
            )
        return explicit[normalized]
    if full_prefill:
        return PagedWorkload.FULL_PREFILL
    if maximum == 1 and normalized is None:
        return PagedWorkload.DECODE
    if maximum <= 4:
        return PagedWorkload.SHORT_SUFFIX
    return PagedWorkload.CHUNKED_PREFILL
