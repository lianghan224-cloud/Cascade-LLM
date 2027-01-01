"""Paged provider workspace contracts."""

from dataclasses import dataclass

from ...kv.types import host_index


@dataclass(frozen=True)
class PagedWorkspaceShape:
    batch_size: int
    max_sequence_length: int
    num_query_heads: int
    num_kv_heads: int
    head_dim: int
    page_size: int
    dtype: str
    dtype_bytes: int
    max_query_length: int | None = None  # optional actual per-request bound

    def validate(self):
        for name in (
            "batch_size",
            "max_sequence_length",
            "num_query_heads",
            "num_kv_heads",
            "head_dim",
            "page_size",
            "dtype_bytes",
        ):
            if host_index(getattr(self, name), name) <= 0:
                raise ValueError("workspace shape {} must be positive".format(name))
        if self.max_query_length is not None and not (
                0 < host_index(self.max_query_length, "max_query_length") <= self.max_sequence_length):
            raise ValueError("workspace query length exceeds the sequence domain")
        if self.num_query_heads % self.num_kv_heads:
            raise ValueError("workspace shape has invalid GQA head ratio")
        return self


@dataclass(frozen=True)
class PagedWorkspaceEstimate:
    bytes: int
    policy: str
    scales_with_context: bool
    contains_full_kv: bool
    contains_full_scores: bool

    def validate_production(self):
        if self.scales_with_context or self.contains_full_kv or self.contains_full_scores:
            raise ValueError("production paged workspace violates V1 memory contract")
        return self
