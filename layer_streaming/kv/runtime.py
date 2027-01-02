"""KV Framework V1 transactional paged runtime."""
import math
import threading
import torch
from ..attention.paged import (
    PagedAttentionDispatcher,
    default_paged_registry,
)
from ..kv_policy import (
    KVDataType,
    KVPolicy,
    KVReusePolicy,
    KVSelectionPolicy,
    KVStoragePolicy,
)
from .batch_state import build_paged_batch_view
from .page_view import positive_scale, require_integral
from .allocator import page_reserve, pages_for_tokens
from .active_runtime import ActiveTierRuntimeMixin
from .errors import KVCapacityError, KVLifecycleError, KVUnsupportedError
from .execution import KVExecutionCoordinator
from .metrics import KVMetrics
from .ownership import OwnershipManager
from .page_pool import KVPagePoolV1
from .prefix_cache import PrefixCache
from .request_table import RequestTable
from .runtime_close import close_stores
from .slot_mapping import validate_pool_extent
from .runtime_profile import build_runtime_profile
from .runtime_validation import validate_runtime_provider
from .reuse import (
    PrefixMemoryReuse,
    RequestOnlyReuse,
    SessionReuse,
)
from .selection import (
    DenseSelection,
    RGKVBudget,
    RGKVSelectionPolicy,
    rgkv_scorer_provider,
)
from .stores import GPUKVStore
from .types import RequestLifecycleState, host_index
class PagedKVRuntime(ActiveTierRuntimeMixin):
    """Final page/request/batch owner used by model executors.
    The logical block table stores generation-checked PageHandle objects. Only
    `prepare_batch` compacts them into GPU physical page IDs for a provider.
    """
    abi_version = 1
    schema_version = 1
    @property
    def provider_abi(self):
        return self.attention_backend.provider_abi
    @property
    def qualification_status(self):
        return self.attention_backend.qualification_status
    def capability(self):
        return {
            "schema_version": self.schema_version,
            "provider_abi": self.provider_abi,
            "qualification_status": self.qualification_status,
            "policy": self.policy.capability(),
            "attention": self.attention_backend.capability().as_dict(),
            "page_kernel": self.kv_kernel_backend.capability().as_dict(),
        }
    def __init__(
        self,
        layer_count,
        num_query_heads,
        num_kv_heads,
        head_dim,
        page_count,
        page_size=16,
        dtype=torch.bfloat16,
        device="cuda:0",
        policy=None,
        softmax_scale=None,
        reserved_free_pages=0,
        provider_registry=None,
        allow_reference=False,
        store=None,
        prefill_backend="reference_paged_exact",
        max_prefix_pages=None,
        max_prefix_bytes=None,
        prefetch_timeout_seconds=10.0,
        tier_tensor_factory=None,
        dense_decode_bytes=0,
    ):
        self.layer_count = require_integral(layer_count, "layer_count")
        self.num_query_heads = require_integral(num_query_heads, "num_query_heads")
        self.num_kv_heads = require_integral(num_kv_heads, "num_kv_heads")
        self.head_dim = require_integral(head_dim, "head_dim")
        self.page_count = require_integral(page_count, "page_count")
        self.page_size = require_integral(page_size, "page_size")
        self.device = torch.device(device)
        self.dtype = dtype
        self.prefetch_timeout_seconds = float(prefetch_timeout_seconds)
        if self.prefetch_timeout_seconds <= 0:
            raise ValueError("prefetch_timeout_seconds must be positive")
        if self.layer_count <= 0 or self.page_count <= 0:
            raise ValueError("layer_count and page_count must be positive")
        if self.num_query_heads <= 0 or self.num_kv_heads <= 0:
            raise ValueError("attention head counts must be positive")
        if self.num_query_heads % self.num_kv_heads:
            raise ValueError("query heads must be divisible by KV heads")
        if self.head_dim <= 0 or self.page_size <= 0:
            raise ValueError("head_dim and page_size must be positive")
        inferred_dtype = {
            torch.bfloat16: KVDataType.BF16,
            torch.float16: KVDataType.FP16,
        }.get(dtype)
        if inferred_dtype is None:
            # FP32 is permitted only for CPU reference unit tests.
            if self.device.type != "cpu" or dtype != torch.float32:
                raise ValueError("V1 executable KV supports BF16/FP16")
            inferred_dtype = KVDataType.BF16
        self.policy = policy or KVPolicy(
            dtype=inferred_dtype,
            page_size=self.page_size,
            attention_backend=(
                "reference_paged_exact"
                if self.device.type == "cpu"
                else "generic_cuda"
            ),
        )
        self._validate_policy(inferred_dtype)
        if dense_decode_bytes:
            from ..memory import uses_dense_sdpa
            if self.device.type != "cuda" or not uses_dense_sdpa(self.policy, prefill_backend):
                raise ValueError("incompatible budgeted dense decode policy")
        validate_pool_extent(self.page_count, self.num_kv_heads, self.page_size, self.head_dim,
                             4 if self.dtype == torch.float32 else 2)
        if self.device.type == "cuda" and self.num_kv_heads > 65535:
            raise ValueError("KV head count exceeds CUDA append grid")
        self.softmax_scale = positive_scale(
            softmax_scale
            if softmax_scale is not None
            else 1.0 / math.sqrt(float(self.head_dim))
        )
        self.registry = provider_registry or default_paged_registry(load_cuda=True)
        self.dispatcher = PagedAttentionDispatcher(
            self.registry,
            self.policy.attention_backend,
            allow_reference=allow_reference,
            prefill_provider_name=prefill_backend,
            dense_decode_bytes=dense_decode_bytes,
        )
        self._provider_admission = validate_runtime_provider(self, allow_reference=allow_reference)
        self._writer_to_close = (self.kv_kernel_backend
                                 if hasattr(self._provider_admission, "verify_runtime_writer") else None)
        validate_page_capacity = getattr(self._provider_admission, "validate_page_capacity", None)
        if validate_page_capacity is not None:
            validate_page_capacity(self.page_count, reserved_free_pages)
        # Provider-specific checks retain their stricter ABI and error type.
        reserved_free_pages = page_reserve(reserved_free_pages, self.page_count)
        self._initialize_active_tier_state()
        self._logical_page_bytes = self._kv_logical_page_bytes()
        if self.policy.storage == KVStoragePolicy.GPU_CPU:
            if store is not None:
                raise ValueError(
                    "GPU_CPU runtime constructs its bounded hot store from policy"
                )
            self._initialize_active_tier(
                reserved_free_pages, tier_tensor_factory
            )
        else:
            self.store = store or GPUKVStore(
                layer_count=self.layer_count,
                page_count=self.page_count,
                num_kv_heads=self.num_kv_heads,
                page_size=self.page_size,
                head_dim=self.head_dim,
                dtype=dtype,
                device=self.device,
            )
            self.page_pool = KVPagePoolV1(
                page_count=self.page_count,
                store_id=self.store.store_id,
                dtype=self.policy.dtype.value,
                layout="hnd",
                format_version=1,
                reserved_free_pages=reserved_free_pages,
            )
        self.selection = (
            RGKVSelectionPolicy(
                budget=RGKVBudget(
                    total_page_budget=(
                        self.policy.page_budget or self.page_count
                    ),
                    recent_pages=min(
                        self.policy.page_budget or self.page_count,
                        pages_for_tokens(self.policy.recent_window, self.page_size),
                    ),
                ),
                mode=("full" if self.policy.page_budget == 0 else "budget"),
                scorer=rgkv_scorer_provider(self.policy.rgkv_scorer),
            )
            if self.policy.selection == KVSelectionPolicy.RGKV
            else DenseSelection()
        )
        if self.policy.selection == KVSelectionPolicy.QUEST_HEADMEAN_RESEARCH:
            from .selection.ragged_sparse import UnboundQuest
            self.selection=UnboundQuest()
        self.reuse = {
            KVReusePolicy.REQUEST_ONLY: RequestOnlyReuse,
            KVReusePolicy.SESSION: SessionReuse,
            KVReusePolicy.PREFIX_MEMORY: PrefixMemoryReuse,
        }[self.policy.reuse]()
        self._metrics = KVMetrics()
        self._closed = False
        self._lock = threading.RLock()
        self.request_table = RequestTable(
            self.page_size,
            self.page_count,
            self.layer_count,
        )
        self._requests = self.request_table
        self.prefix_cache = PrefixCache(
            self.page_size,
            self.page_pool,
            self.layer_count,
            self._metrics,
            max_prefix_pages=max_prefix_pages,
            max_prefix_bytes=max_prefix_bytes,
            page_bytes=self._logical_page_bytes,
        )
        # Compatibility inspection aliases; ownership remains in PrefixCache.
        self.prefix_index = self.prefix_cache.index
        self._prefix_owned = self.prefix_cache.owned_handles
        self.ownership = OwnershipManager(self)
        self.execution = KVExecutionCoordinator(self)

    def _check_open(self):
        if self._closed:
            raise KVLifecycleError("KV runtime is closed")
        scope = getattr(self, "_tier_ragged_scope", None)
        if scope is not None:
            scope.check()
    @property
    def provider_bundle(self):
        return self.dispatcher.bundle
    @property
    def attention_backend(self):
        return self.dispatcher.attention_backend
    @property
    def kv_kernel_backend(self):
        return self.dispatcher.kv_kernel_backend
    def capacity(self, max_length=None):
        return self._runtime_capacity(max_length)
    def create_request(
        self,
        max_length,
        request_id=None,
        reuse_namespace="default",
        lifecycle_state=RequestLifecycleState.ACTIVE,
    ):
        with self._lock:
            self._check_open()
            scope = getattr(self, "_tier_ragged_scope", None)
            if scope is None and self.policy.selection == KVSelectionPolicy.QUEST_HEADMEAN_RESEARCH:
                raise KVUnsupportedError("Quest head-mean research requires an explicit sparse tier scope")
            if scope is not None:
                scope.check()
                if type(max_length) is not int or not 1 <= max_length <= scope.plan.max_context_tokens:
                    raise ValueError("request exceeds explicit tiered context")
                lengths = (max_length, *(st.block_table.max_length for st in self._requests.values()))
                if sum((n + self.page_size - 1) // self.page_size for n in lengths) > min(
                        self.page_count - self.page_pool.reserved_free_pages, self._tier_capacity_pages()):
                    raise KVCapacityError("live request reservations exceed tiered page capacity")
            if self._provider_admission is not None:
                self._provider_admission.validate_request_length(max_length)
            self._active_tier_admit(max_length)
            return self.request_table.create(
                max_length=max_length,
                request_id=request_id,
                reuse_namespace=reuse_namespace,
                lifecycle_state=lifecycle_state,
            )
    def request(self, request_id):
        self._check_open()
        return self.request_table.request(request_id)
    def abort_append(self, state):
        with self._lock:
            scope = getattr(self, "_tier_ragged_scope", None)
            if scope is not None:
                scope.interrupted_owner(state)
            self.request_table.owned_batch((state,))
            if self.active_tier_enabled:
                self._tier_abort_append(state)
            return self.ownership.abort_append(state)
    def append(self, requests, layer, key, value, query_lengths, *, _rotary=None):
        with self._lock:
            self._check_open()
            return self.execution.append(
                self.request_table.owned_batch(requests), layer, key, value, query_lengths,
                **({"_rotary": _rotary} if _rotary is not None else {}),
            )

    def commit(self, state):
        with self._lock:
            scope = getattr(self, "_tier_ragged_scope", None)
            if scope is not None:
                scope.check()
            self.request_table.owned_batch((state,))
            self._check_open()
            return self.ownership.commit(state)
    def wait_attention_fence(self, fence_or_id, timeout_seconds=5.0):
        with self._lock:
            fence = self.ownership.wait_attention_fence(
                fence_or_id, timeout_seconds
            )
            self.confirm_attention_execution(fence.operation_id)
            self.ownership.prune_completed_fences()
            return fence

    def drain_attention_fence(self, fence_or_id, timeout_seconds=5.0):
        return self.wait_attention_fence(fence_or_id, timeout_seconds)

    def rollback(self, state, target_length, target_version=None):
        with self._lock:
            scope = getattr(self, "_tier_ragged_scope", None)
            if scope is not None:
                scope.check()
            self.request_table.owned_batch((state,))
            if self.active_tier_enabled:
                raise KVUnsupportedError(
                    "Active Tier rollback is not implemented in the minimal "
                    "request-only runtime"
                )
            return self.ownership.rollback(
                state,
                target_length=target_length,
                target_version=target_version,
            )
    def commit_speculative(self, state, draft_start, accepted_tokens):
        with self._lock:
            self._check_open()
            self.request_table.owned_batch((state,))
            draft_start = host_index(draft_start, "draft_start")
            accepted = host_index(accepted_tokens, "accepted_tokens")
            if draft_start < 0 or accepted < 0:
                raise ValueError("speculative draft start and accepted tokens must not be negative")
            target = draft_start + accepted
            if target > state.sequence_length:
                raise ValueError("speculative commit exceeds the appended draft")
            return self.rollback(state, target)

    def prepare_batch(
        self,
        requests,
        query_lengths,
        layer,
        query_positions=None,
        slot_mappings=None,
    ):
        with self._lock:
            scope = getattr(self, "_tier_ragged_scope", None)
            if scope is not None:
                scope.check()
            self._check_open()
            requests = self.request_table.owned_batch(requests)
            return build_paged_batch_view(
                requests=requests,
                query_lengths=query_lengths,
                layer=layer,
                device=self.device,
                page_size=self.page_size,
                query_positions=query_positions,
                slot_mappings=slot_mappings,
            )

    def fork(self, state, request_id=None, max_length=None, branch=True):
        with self._lock:
            self.request_table.owned_batch((state,))
            if self.active_tier_enabled:
                raise KVUnsupportedError(
                    "Active Tier fork/COW is outside request_only support"
                )
            return self.ownership.fork(
                state,
                request_id=request_id,
                max_length=max_length,
                branch=branch,
            )
    def session_fork(self, state, request_id=None, max_length=None):
        with self._lock:
            self.request_table.owned_batch((state,))
            if self.active_tier_enabled:
                raise KVUnsupportedError(
                    "Active Tier session fork is outside request_only support"
                )
            return self.reuse.fork(
                self,
                state,
                request_id=request_id,
                max_length=max_length,
            )
    def commit_branch(self, parent, branch):
        with self._lock:
            self.request_table.owned_batch((parent, branch))
            if self.active_tier_enabled:
                raise KVUnsupportedError(
                    "Active Tier branch commit is outside request_only support"
                )
            return self.ownership.commit_branch(parent, branch)
    def discard_branch(self, branch):
        self.release(branch)

    def register_prefix(self, state, token_ids):
        with self._lock:
            self.request_table.owned_batch((state,))
            if self.active_tier_enabled:
                raise KVUnsupportedError(
                    "Active Tier prefix reuse is outside request_only support"
                )
            return self.reuse.register_prefix(self, state, token_ids)
    def _register_prefix_impl(self, state, token_ids):
        with self._lock:
            return self.prefix_cache.register(state, token_ids)

    def reuse_prefix(
        self,
        token_ids,
        max_length,
        reuse_namespace="default",
        request_id=None,
    ):
        if self.active_tier_enabled:
            raise KVUnsupportedError(
                "Active Tier prefix reuse is outside request_only support"
            )
        return self.reuse.lookup_prefix(
            self,
            token_ids,
            max_length,
            reuse_namespace=reuse_namespace,
            request_id=request_id,
        )

    def _reuse_prefix_impl(
        self,
        token_ids,
        max_length,
        reuse_namespace="default",
        request_id=None,
    ):
        with self._lock:
            result = self.prefix_cache.reuse(
                self,
                token_ids,
                max_length,
                reuse_namespace=reuse_namespace,
                request_id=request_id,
            )
            state, _ = result
            try:
                if hasattr(self.selection, "reuse_request_from_page_metadata"):
                    self.selection.reuse_request_from_page_metadata(
                        self, state
                    )
                elif hasattr(self.selection, "build_request_layer"):
                    for layer in range(self.layer_count):
                        self.selection.build_request_layer(self, state, layer)
            except BaseException:
                self.release(state)
                raise
            return result
    def reset(self, state):
        with self._lock:
            scope = getattr(self, "_tier_ragged_scope", None)
            if scope is not None:
                scope.check()
            self.request_table.owned_batch((state,))
            if self.active_tier_enabled:
                self._tier_unregister_state(state)
            return self.ownership.reset(state)
    def release(self, state):
        with self._lock:
            scope = getattr(self, "_tier_ragged_scope", None)
            if scope is not None:
                scope.interrupted_owner(state)
            if state.lifecycle_state == RequestLifecycleState.RELEASED:
                return
            self.request_table.owned_batch((state,))
            if self.active_tier_enabled:
                self._tier_unregister_state(state)
            return self.ownership.release(state)
    def confirm_attention_execution(self, fence_id=None, limit=None):
        """Confirm one call, or poll pending calls, under the Runtime lock."""
        with self._lock:
            try:
                if fence_id is not None:
                    return self._metrics.confirm_attention_execution(fence_id)
                completed = self._metrics.reap_completed_attention(limit=limit)
                self.ownership.prune_completed_fences()
                return completed
            finally:
                scope = getattr(self, "_tier_ragged_scope", None)
                if scope is not None:
                    scope.poll_groups()
    def enable_attention_route_events(self, sink):
        """Opt in to a host-only diagnostic trace before Attention starts."""
        with self._lock:
            self._check_open()
            self._metrics.enable_attention_route_events(sink)
    def detach_attention_route_events(self, sink):
        """End a bounded diagnostic after all requests and completion events drain."""
        with self._lock:
            self._check_open()
            if (sink is None or self._metrics._route_event_sink is not sink
                    or self._metrics.pending_attention_fence_ids() or self._metrics._route_event_ids
                    or self.request_table or self.page_pool.allocated_pages):
                raise RuntimeError("live Attention work or mismatched route observer")
            self._metrics._route_event_sink = None

    def enable_migration_trace(self, trace):
        """Attach an optional host-only trace before Attention and migrations."""
        with self._lock:
            self._check_open()
            if not self.active_tier_enabled:
                raise RuntimeError("migration trace requires Active Tier")
            if self._metrics._route_event_sink is not trace.attention_routes:
                raise RuntimeError("attach the trace's Attention route collector first")
            if self.active_tier.prefetch_count or self.active_tier.eviction_count:
                raise RuntimeError("attach migration trace before the first migration")
            self._migration_trace = trace
            self.active_tier.migration_trace = trace
    def profile_stats(self):
        with self._lock:
            self.confirm_attention_execution()
            return build_runtime_profile(self)
    def quiesce(self, timeout_seconds=5.0):
        """Wait for bounded page kernels and release all transient page pins."""
        with self._lock:
            self._check_open()
            self.ownership.quiesce(timeout_seconds=timeout_seconds)
            if self.active_tier_enabled:
                self.active_tier.quiesce(timeout=timeout_seconds)
                tier_stats = self.active_tier.stats()
                if tier_stats["pending_tier_operations"]:
                    raise KVLifecycleError(
                        "Active Tier still has pending migration/attention work"
                    )
            self.page_pool.wait_quiescent(timeout_seconds=timeout_seconds)
            self.page_pool.validate_invariants()
            return self.profile_stats()
    def close(self):
        with self._lock:
            scope = getattr(self, "_tier_ragged_scope", None)
            if scope is not None:
                scope.wait_owned()
            try:
                if self._closed:
                    return
                self.ownership.quiesce()
                for state in tuple(self._requests.values()):
                    self.release(state)
                self.prefix_cache.close()
                if self.active_tier_enabled:
                    self.active_tier.close()
                if self._writer_to_close is not None:
                    self._writer_to_close.close_current_modules(self.device)
                self.ownership.close()
                close_stores(self.store, self.cpu_store)
                self._closed = True
            finally:
                self.confirm_attention_execution()
    def __enter__(self):
        self._check_open()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
        return False
