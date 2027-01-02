"""Paged KV payload-kernel ABI, separate from page lifecycle ownership."""

from ..device_domains import TORCH_LEGACY_SMS
from dataclasses import dataclass

from ..qualification_status import qualification_status


PAGED_KV_KERNEL_ABI_VERSION = 1


@dataclass(frozen=True)
class PagedKVKernelCapability:
    backend_name: str
    backend_version: str
    backend_abi: int
    architectures: tuple
    dtypes: tuple
    page_sizes: tuple
    head_dims: tuple
    supports_append: bool
    supports_copy: bool
    qualification_status: str

    def __post_init__(self):
        object.__setattr__(
            self,
            "qualification_status",
            qualification_status(self.qualification_status),
        )
        if int(self.backend_abi) <= 0:
            raise ValueError("backend_abi must be positive")

    def as_dict(self):
        return {name: getattr(self, name) for name in self.__dataclass_fields__}


class PagedKVKernelBackend:
    """Executes payload writes/copies but never owns PageHandle lifecycle."""

    name = "abstract_kv_kernel"
    schema_version = 1

    @property
    def provider_abi(self):
        return int(self.capability().backend_abi)

    @property
    def qualification_status(self):
        return self.capability().qualification_status

    def capability(self):
        raise NotImplementedError

    def append_kv(self, append_input):
        raise NotImplementedError

    def copy_pages(self, store, source_page_ids, target_page_ids, valid_tokens):
        if not len(source_page_ids) == len(target_page_ids) == len(valid_tokens):
            raise ValueError("copy page lists must have equal length")
        rows = tuple(zip(source_page_ids, target_page_ids, valid_tokens))
        if not rows:
            return
        capacity = getattr(store, "page_count", None)
        page_size = getattr(store, "page_size", None)
        if not all(type(bound) is int and bound > 0 for bound in (capacity, page_size)):
            raise ValueError("page copy requires the actual store geometry")
        sources, targets = set(), set()
        for source, target, valid in rows:
            if (any(type(x) is not int or x < 0 for x in (source, target, valid))
                    or max(source, target) >= capacity
                    or valid > page_size
                    or target in targets):
                raise ValueError("invalid page copy range or repeated target")
            sources.add(source)
            targets.add(target)
        if sources & targets:
            raise ValueError("overlapping page copy")
        for row in rows:
            store.copy_page(*row)


class TorchPagedKVKernelBackend(PagedKVKernelBackend):
    """Portable correctness backend for CPU/CUDA payload operations."""

    name = "torch_paged_kv"

    def capability(self):
        return PagedKVKernelCapability(
            backend_name=self.name,
            backend_version="1",
            backend_abi=PAGED_KV_KERNEL_ABI_VERSION,
            architectures=("cpu", *TORCH_LEGACY_SMS),
            dtypes=("bf16", "fp16"),
            page_sizes=(16, 32),
            head_dims=(),
            supports_append=True,
            supports_copy=True,
            qualification_status="numerically_qualified",
        )

    def append_kv(self, append_input):
        append_input.validate()
        pages = append_input.slot_mapping.page_ids
        offsets = append_input.slot_mapping.offsets
        for token_index in range(append_input.slot_mapping.token_count):
            page_id = int(pages[token_index].item())
            offset = int(offsets[token_index].item())
            append_input.key_pool_view[page_id, :, offset, :].copy_(
                append_input.key[token_index]
            )
            append_input.value_pool_view[page_id, :, offset, :].copy_(
                append_input.value[token_index]
            )
