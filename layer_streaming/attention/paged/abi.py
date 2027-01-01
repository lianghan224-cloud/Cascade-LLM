"""Frozen Paged Attention Provider ABI V1."""

from dataclasses import dataclass

import torch

from ...kv.batch_state import PagedBatchView
from ...kv.page_view import DeviceSelectedPageView, SelectedPageView, positive_scale, require_integral
from ...kv.slot_mapping import (SlotMapping, validate_disjoint_pools, validate_pool_extent,
                                  verify_append_call)


PAGED_ATTENTION_ABI_VERSION = 1


@dataclass(frozen=True)
class PagedKVAppendInput:
    key: torch.Tensor
    value: torch.Tensor
    key_pool_view: torch.Tensor
    value_pool_view: torch.Tensor
    slot_mapping: SlotMapping
    page_size: int
    num_kv_heads: int
    head_dim: int

    def validate(self):
        if type(self.slot_mapping) is not SlotMapping or any(
                type(x) is not int or not 0 < x < 2**31
                for x in (self.page_size, self.num_kv_heads, self.head_dim, self.slot_mapping.token_count)):
            raise ValueError("invalid append geometry or token count")
        self.slot_mapping.__post_init__()
        if self.key.shape != self.value.shape or self.key.ndim != 3:
            raise ValueError("key/value must be [token, kv_head, head_dim]")
        if self.key.shape != (
            self.slot_mapping.token_count,
            int(self.num_kv_heads),
            int(self.head_dim),
        ):
            raise ValueError("append key/value geometry is invalid")
        expected_tail = (
            int(self.num_kv_heads),
            int(self.page_size),
            int(self.head_dim),
        )
        if self.key_pool_view.ndim != 4 or tuple(self.key_pool_view.shape[1:]) != expected_tail:
            raise ValueError("key page pool geometry is invalid")
        if self.value_pool_view.shape != self.key_pool_view.shape:
            raise ValueError("key/value page pools must share a shape")
        tensors = (
            self.key,
            self.value,
            self.key_pool_view,
            self.value_pool_view,
            self.slot_mapping.page_ids,
            self.slot_mapping.offsets,
        )
        if len({item.device for item in tensors}) != 1:
            raise ValueError("append tensors must share a device")
        if len({item.dtype for item in tensors[:4]}) != 1:
            raise ValueError("append dtype does not match page pool")
        pages = self.key_pool_view.shape[0]
        validate_pool_extent(pages, *expected_tail, self.key.element_size())
        if self.slot_mapping.token_count > pages * self.page_size:
            raise ValueError("append exceeds page pool or address range")
        heads, size, dim = expected_tail
        strides = (heads * size * dim, size * dim, dim, 1)
        if any(t.layout != torch.strided or t.stride() != strides
               for t in (self.key_pool_view, self.value_pool_view)):
            raise ValueError("append page pools require contiguous HND strides")
        validate_disjoint_pools(self.key_pool_view, self.value_pool_view, self.key, self.value,
                                self.slot_mapping.page_ids, self.slot_mapping.offsets)
        verify_append_call(self)
        return self


@dataclass(frozen=True)
class PagedAttentionInput:
    query: torch.Tensor
    key_pool_view: torch.Tensor
    value_pool_view: torch.Tensor
    batch_view: PagedBatchView
    page_size: int
    num_query_heads: int
    num_kv_heads: int
    head_dim: int
    softmax_scale: float
    causal: bool
    kv_dtype: str
    output_dtype: str
    selected_pages: SelectedPageView
    workspace: object = None
    return_logsumexp: bool = False

    @property
    def flat_block_table(self):
        return self.selected_pages.flat_page_ids

    @property
    def block_table_indptr(self):
        return self.selected_pages.block_table_indptr

    @property
    def logical_block_ids(self):
        return self.selected_pages.logical_block_ids

    @property
    def page_valid_tokens(self):
        return self.selected_pages.page_valid_tokens

    @property
    def sequence_lengths(self):
        return self.batch_view.sequence_lengths

    @property
    def query_indptr(self):
        return self.batch_view.query_indptr

    @property
    def query_positions(self):
        return self.batch_view.query_positions

    @property
    def tail_valid_tokens(self):
        return self.batch_view.tail_valid_tokens

    @property
    def slot_mapping(self):
        return self.batch_view.slot_mapping

    def _validate_scalars(self):
        # Shared by host and device descriptors. Validate scalar metadata
        # before truncation, division or reading device-resident page tables.
        for name in ("page_size", "num_query_heads", "num_kv_heads", "head_dim"):
            if require_integral(getattr(self, name), name) <= 0:
                raise ValueError(name + " must be a positive integer")
        if require_integral(self.batch_view.page_size, "batch page size") != self.page_size:
            raise ValueError("attention and batch page size must match")
        positive_scale(self.softmax_scale)

    def validate(self):
        self._validate_scalars()
        if self.query.ndim != 3:
            raise ValueError("query must be [total_query_token, query_head, head_dim]")
        if tuple(self.query.shape[1:]) != (
            int(self.num_query_heads),
            int(self.head_dim),
        ):
            raise ValueError("query geometry is invalid")
        if int(self.query.shape[0]) != self.batch_view.total_query_tokens:
            raise ValueError("query token count does not match batch view")
        if self.block_table_indptr.shape != (self.batch_view.batch_size + 1,):
            raise ValueError("selected block indptr does not match batch")
        if int(self.block_table_indptr[-1].item()) != int(
            self.flat_block_table.numel()
        ):
            raise ValueError("selected block indptr does not cover selected pages")
        if int(self.num_query_heads) % int(self.num_kv_heads):
            raise ValueError("query heads must be divisible by KV heads")
        expected_tail = (
            int(self.num_kv_heads),
            int(self.page_size),
            int(self.head_dim),
        )
        if self.key_pool_view.ndim != 4 or tuple(self.key_pool_view.shape[1:]) != expected_tail:
            raise ValueError("key pool must be HND [page, head, token, dim]")
        if self.value_pool_view.shape != self.key_pool_view.shape:
            raise ValueError("K/V pools must share a shape")
        tensors = (
            self.query,
            self.key_pool_view,
            self.value_pool_view,
            self.flat_block_table,
            self.block_table_indptr,
            self.logical_block_ids,
            self.page_valid_tokens,
            self.sequence_lengths,
            self.query_indptr,
            self.query_positions,
        )
        if len({item.device for item in tensors}) != 1:
            raise ValueError("paged attention tensors must share a device")
        expected_dtype = {
            "bf16": torch.bfloat16,
            "fp16": torch.float16,
        }.get(str(self.kv_dtype))
        if expected_dtype is None:
            raise ValueError("unsupported executable KV dtype {}".format(self.kv_dtype))
        if (self.key_pool_view.dtype != expected_dtype
                or self.value_pool_view.dtype != expected_dtype):
            raise ValueError("KV dtype does not match key/value page pools")
        if self.query.dtype not in {torch.bfloat16, torch.float16, torch.float32}:
            raise ValueError("unsupported query dtype")
        return self


@dataclass(frozen=True)
class DevicePagedAttentionInput(PagedAttentionInput):
    """Additive device-selected Decode ABI; V1 Host ABI remains unchanged.

    The validation deliberately uses tensor metadata only.  Device values are
    checked with asynchronous assertions so this production entry point never
    extracts a CUDA scalar merely to launch attention.
    """

    selected_pages: DeviceSelectedPageView

    def validate_device_decode(self):
        self._validate_scalars()
        selected = self.selected_pages
        if not isinstance(selected, DeviceSelectedPageView):
            raise TypeError("device attention requires DeviceSelectedPageView")
        if self.query.ndim != 3:
            raise ValueError("query must be [batch, query_head, head_dim]")
        if tuple(self.query.shape) != (
            self.batch_view.batch_size,
            int(self.num_query_heads),
            int(self.head_dim),
        ):
            raise ValueError("device Decode requires one query token per request")
        if not self.batch_view.batch_size:
            raise ValueError("device Decode requires at least one request")
        count = require_integral(selected.selection_count, "selection_count")
        if count <= 0 or count != int(selected.flat_page_ids.numel()):
            raise ValueError("device selected-page count is invalid")
        if selected.block_table_indptr.shape != (
            self.batch_view.batch_size + 1,
        ):
            raise ValueError("device selected indptr does not match batch")
        if selected.physical_slot_tensor.dtype != torch.int32:
            raise TypeError("device physical slots must use int32")
        if not selected.physical_slot_tensor.is_contiguous():
            raise ValueError("device physical slots must be contiguous")
        for name, tensor in (
            ("logical IDs", selected.logical_block_ids),
            ("valid tokens", selected.page_valid_tokens),
            ("selected indptr", selected.block_table_indptr),
            ("sequence lengths", self.batch_view.sequence_lengths),
            ("query lengths", self.batch_view.query_lengths),
            ("query indptr", self.batch_view.query_indptr),
            ("query positions", self.batch_view.query_positions),
        ):
            if tensor.dtype != torch.int32:
                raise TypeError("device {} must use int32".format(name))
            if not tensor.is_contiguous():
                raise ValueError("device {} must be contiguous".format(name))
        if int(self.num_query_heads) % int(self.num_kv_heads):
            raise ValueError("query heads must be divisible by KV heads")
        expected_tail = (
            int(self.num_kv_heads),
            int(self.page_size),
            int(self.head_dim),
        )
        if (
            self.key_pool_view.ndim != 4
            or tuple(self.key_pool_view.shape[1:]) != expected_tail
        ):
            raise ValueError("key pool must be HND [slot, head, token, dim]")
        if self.value_pool_view.shape != self.key_pool_view.shape:
            raise ValueError("K/V pools must share a shape")
        tensors = (
            self.query,
            self.key_pool_view,
            self.value_pool_view,
            selected.physical_slot_tensor,
            selected.logical_block_ids,
            selected.page_valid_tokens,
            selected.block_table_indptr,
            selected.epoch_tensor,
            selected.current_epoch_tensor,
            selected.generation_tensor,
            selected.location_state_tensor,
            selected.error_state_tensor,
            self.batch_view.query_lengths,
            self.batch_view.sequence_lengths,
            self.batch_view.query_indptr,
            self.batch_view.query_positions,
        )
        if len({tensor.device for tensor in tensors}) != 1:
            raise ValueError("device attention tensors must share a device")
        expected_dtype = {
            "bf16": torch.bfloat16,
            "fp16": torch.float16,
        }.get(str(self.kv_dtype))
        if expected_dtype is None:
            raise ValueError("unsupported executable KV dtype {}".format(self.kv_dtype))
        if (self.key_pool_view.dtype != expected_dtype
                or self.value_pool_view.dtype != expected_dtype):
            raise ValueError("KV dtype does not match key/value page pools")
        if self.query.dtype not in {torch.bfloat16, torch.float16, torch.float32}:
            raise ValueError("unsupported query dtype")
        # Guard actual metadata on the submitting stream, never host-read it.
        torch._assert_async(
            (self.batch_view.query_lengths == 1).all()
            & (self.batch_view.query_indptr[0] == 0)
            & (self.batch_view.query_indptr.diff() == 1).all(),
            "device Decode requires one query token per request",
        )
        torch._assert_async(
            selected.block_table_indptr[-1] == count,
            "device selected indptr does not cover selected pages",
        )
        torch._assert_async(
            torch.all(selected.error_state_tensor == 0),
            "device selected-page validation failed",
        )
        torch._assert_async(
            torch.all(selected.physical_slot_tensor >= 0),
            "device selected page is not GPU resident",
        )
        return self

    def validate(self):
        return self.validate_device_decode()


@dataclass(frozen=True)
class PagedAttentionOutput:
    output: torch.Tensor
    logsumexp: object
    provider_metrics: dict
