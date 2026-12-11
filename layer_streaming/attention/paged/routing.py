"""Shape-aware Full/Chunked Prefill and Decode routing contract."""

from enum import Enum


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

    normalized = (
        phase.value if isinstance(phase, PagedWorkload)
        else None if phase is None else str(phase).lower().replace("-", "_")
    )
    explicit = {
        item.value: item for item in PagedWorkload
    }
    batch = getattr(request, "batch_view", request)
    host_query = getattr(batch, "host_query_lengths", None)
    host_sequence = getattr(batch, "host_sequence_lengths", None)
    if (host_query is None) != (host_sequence is None):
        raise ValueError("paged workload requires both host length arrays")
    if host_query is None:
        if batch.query_lengths.device.type == "cuda":
            raise ValueError("CUDA paged workload requires host length metadata")
        query_lengths = tuple(int(item) for item in batch.query_lengths.tolist())
        sequence_lengths = tuple(int(item) for item in batch.sequence_lengths.tolist())
    else:
        query_lengths = tuple(int(item) for item in host_query)
        sequence_lengths = tuple(int(item) for item in host_sequence)
        if len(query_lengths) != len(sequence_lengths) or len(query_lengths) != batch.batch_size:
            raise ValueError("paged workload host lengths do not match batch")
    if not query_lengths:
        raise ValueError("paged workload requires a non-empty batch")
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
