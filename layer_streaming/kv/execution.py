"""Page-kernel and attention execution coordination without page ownership."""

from contextlib import contextmanager, nullcontext
import time

import torch

from .. import diagnostic_taps as taps

from ..attention.paged import (
    DevicePagedAttentionInput,
    PagedAttentionInput,
    PagedKVAppendInput,
    PagedWorkload,
    classify_paged_workload,
)
from .errors import KVLifecycleError
from .batch_state import PagedBatchViewV2, snapshot_host_lengths
from .page_view import DeviceSelectedPageView
from .ready import order_query_readiness, validate_query_readiness
from .slot_mapping import (SlotMapping, bound_append, validate_disjoint_pools,
                           validate_transactions, validate_slot_range)
from .types import host_index
from .types import PageState
from .stores.tiered import ResidencyState

# R6.8 v4: trusted canonical provider identities captured at deterministic module
# initialisation, never lazily from mutable classes at first admission.  The
# provider modules import only the attention ABI/errors, so this does not cycle
# back through kv.execution.
from ..providers.generic_cuda.paged_attention import (
    GenericCUDAPagedAttentionBackend as _GenericProvider,
)
from ..providers.sm80.paged_attention import (
    SM80PagedAttentionBackend as _SM80Provider,
)
from ..providers.sm86.paged_attention import (
    SM86PagedAttentionBackend as _SM86Provider,
)
from ..providers.sm89.paged_attention import (
    SM89PagedAttentionBackend as _SM89Provider,
)
from ..providers.sm90.paged_attention import (
    SM90PagedAttentionBackend as _SM90Provider,
)
from ..attention.paged.dispatcher import (
    PagedAttentionDispatcher as _PagedAttentionDispatcher,
)

_AUDITED_PROVIDER_CLASSES = frozenset((
    _GenericProvider, _SM80Provider, _SM86Provider, _SM89Provider, _SM90Provider,
))
_AUDITED_DECODE_FUNCTIONS = frozenset(
    item.__dict__["decode_device"]
    for item in _AUDITED_PROVIDER_CLASSES if "decode_device" in item.__dict__)
_AUDITED_LAUNCH_FUNCTIONS = frozenset(
    item.__dict__["_launch_attention"]
    for item in _AUDITED_PROVIDER_CLASSES if "_launch_attention" in item.__dict__)
_AUDITED_DISPATCH_METHOD = _PagedAttentionDispatcher.execute_device


class KVExecutionCoordinator:
    """Build kernel inputs while OwnershipManager controls every reference."""

    def __init__(self, runtime):
        self.runtime = runtime
        self._pool_identity = self._store_identity()
        provider = getattr(runtime, "_provider_admission", None)
        plan = getattr(provider, "plan", None)
        self._bucketed_binding = ((provider, plan)
                                  if getattr(plan, "attention_mode", None) == "bucketed_sdpa" else None)
        self._route_started = None
        self._attention_call_id = None
        self._engine_returned = False

    def _checked_admission(self):
        runtime = self.runtime
        admission = runtime._provider_admission
        if self._bucketed_binding is not None:
            provider, plan = self._bucketed_binding
            if (admission is not provider or runtime.dispatcher.attention_backend is not provider
                    or provider.plan is not plan or plan.attention_mode != "bucketed_sdpa"
                    or runtime.active_tier_enabled or runtime.selection.name != "dense"):
                raise KVLifecycleError("bucketed Native provider, plan or storage changed")
        elif getattr(getattr(admission, "plan", None), "attention_mode", None) == "bucketed_sdpa":
            raise KVLifecycleError("unbound bucketed Native provider")
        return admission

    def _store_identity(self):
        store = getattr(self.runtime, "store", None)
        return tuple((id(t), t.data_ptr(), tuple(t.stride()), tuple(t.shape))
                     for t in (getattr(store, "keys", None), getattr(store, "values", None))
                     if isinstance(t, torch.Tensor))

    def record_unreported_failure(self, error):
        """Cover an engine call whose later bookkeeping failed before Metrics."""
        route = self._route_started
        if route is None:
            return
        path, workload, states, layer, started = route
        if path == "active_tier_streaming":
            engine = self.runtime._tier_streaming_attention.name
        else:
            if not self.runtime.dispatcher._engine_invoked:
                return
            decision = self.runtime.dispatcher.last_decision or {}
            engine = decision.get("attention_backend", "unavailable")
        self.runtime._metrics.record_attention_execution(
            engine=engine, workload=workload, execution_path=path,
            status="failed", error=type(error).__name__,
            route_result=("engine_returned_post_bookkeeping_failed"
                          if self._engine_returned else "raised"),
            route_context=self._route_context(
                states, layer, (time.perf_counter() - started) * 1000.0,
                dispatched=path != "active_tier_streaming",
            ),
        )

    def _device_decode_all_resident(self, state, layer):
        """Device Selected can read only pages with a current GPU slot."""
        handles = state.block_table.handles
        if not handles:
            return False
        for handle in handles:
            self.runtime.page_pool.descriptor(handle)
            key = self.runtime._tier_registered_key(handle)
            if key is None or not self.runtime.active_tier._gpu_resident(key, layer):
                return False
        return True

    def _dense_scope_reason(self, requests, query, query_lengths, phase):
        """Static applicability first; CPU calls never probe a CUDA device."""
        runtime = self.runtime
        if not runtime.active_tier_enabled or runtime.selection.name != "dense":
            return "policy"
        if not runtime.policy.experimental_dense_decode:
            return "experimental_disabled"
        if phase != "decode" or tuple(query_lengths) != (1,) or len(requests) != 1:
            return "workload"
        if runtime.device.type != "cuda" or query.device.type != "cuda":
            return "device"
        if (runtime.policy.accuracy.value != "exact"
                or runtime.policy.reuse.value != "request_only"
                or runtime.policy.storage.value != "gpu_cpu"
                or runtime.policy.selection.value != "none"):
            return "policy"
        if (query.dtype not in {torch.bfloat16, torch.float16}
                or query.dtype != runtime.dtype or query.device != runtime.device
                or runtime.num_kv_heads <= 0 or runtime.num_query_heads <= 0
                or runtime.num_query_heads % runtime.num_kv_heads
                or runtime.page_size not in {16, 32}
                or not 1 <= runtime.head_dim <= 256):
            return "geometry"
        provider = runtime.attention_backend
        identity_reason = self._dense_provider_identity_reason(runtime)
        if identity_reason is not None:
            return identity_reason
        if provider.is_reference or not provider.supports_device_selected_view:
            return "provider"
        capability = provider.capability()
        if (not capability.supports_decode
                or runtime.policy.dtype.value not in capability.dtypes
                or runtime.page_size not in capability.page_sizes
                or (capability.head_dims and runtime.head_dim not in capability.head_dims)
                or (runtime.num_kv_heads == 1 < runtime.num_query_heads
                    and not capability.supports_mqa)
                or (runtime.num_query_heads == runtime.num_kv_heads
                    and not capability.supports_mha)
                or (1 < runtime.num_kv_heads < runtime.num_query_heads
                    and not capability.supports_gqa)):
            return "capability"
        return self._dense_device_environment(query.device)

    @staticmethod
    def _dense_device_environment(device, expected_stream=None):
        """Validate the allocator/capture/stream environment of the caller.

        R6.7 binds Dense to the caller's current compute stream instead of
        requiring the default stream: the streaming executor runs layer
        callbacks on its own stream.  A non-default stream is therefore
        qualified.  When ``expected_stream`` is given (the stream captured at
        Dense entry) a changed stream is a contract error; it is checked before
        the provider launch and before the Guard records its completion Event.
        Only the real CUDA branch calls this boundary; CPU tests fake it.
        """
        if torch.cuda.get_allocator_backend() != "native":
            return "allocator"
        if (expected_stream is not None
                and torch.cuda.current_stream(device) != expected_stream):
            return "stream"
        # Capture queries are device-local, unlike current_stream(device).
        with torch.cuda.device(device):
            if torch.cuda.is_current_stream_capturing():
                return "capture"
        return None

    @staticmethod
    def _dense_stream_scope(stream):
        """Pin every Dense device operation to one stream.

        R6.7 v3 removes the R1 lifetime ambiguity structurally: metadata H2D,
        the query clone, the provider launch and the Guard Event are all
        enqueued inside this scope on the captured caller stream.  A CPU/fake
        boundary keeps ``None`` (no CUDA stream) and returns a nullcontext.
        This is not a new stream: it selects the stream the caller already
        produced Q and the Append on.
        """
        if stream is None:
            return nullcontext()
        return torch.cuda.stream(stream)

    def _dense_cleanup_escaped_stream(self, query, bound_stream, primary_error,
                                      guard=None):
        """Guaranteed inner cleanup: register borrowed Q and order escaped work.

        Runs from an inner except *inside* the stream scope, before the scope
        restores.  The borrowed Q is registered first so a later ordering
        failure cannot lose the allocator registration.  A dependency Event
        record/wait failure is attached to the primary error; it is not
        converted into a new lifecycle state and adds no host wait.
        """
        if query.device.type != "cuda" or bound_stream is None:
            return
        observed = torch.cuda.current_stream(query.device)
        if observed == bound_stream:
            return
        try:
            query.record_stream(observed)
        except BaseException as registration_error:
            self._dense_attach_cleanup(primary_error, registration_error)
        try:
            with torch.cuda.device(query.device):
                event = torch.cuda.Event(enable_timing=False)
                event.record(observed)
            bound_stream.wait_event(event)
        except BaseException as ordering_error:
            # No completion proof for the escaped work.  In the supported
            # pre-launch path that work is per-call (borrowed-Q clone / metadata
            # Pre-launch work is per-call, but when a guard exists the failed
            # coverage edge must still fail closed: retain the guard/tensors as
            # UNPROVEN so no later unrelated Event can release it.
            if guard is not None:
                guard.retain_unproven("escaped_stream_ordering_failed")
            self._dense_attach_cleanup(primary_error, ordering_error)

    @staticmethod
    def _dense_order_stream(device, from_stream, to_stream):
        """Order queued work on ``from_stream`` onto ``to_stream``.

        Returns the ordering error, if any, and never raises.  Used for the two
        places where a caller-side stream may differ from the admitted stream:
        an explicit cross-stream ready-Q declaration (U-1) and a provider that
        changed the current stream and did not restore it (U-2).
        """
        try:
            with torch.cuda.device(device):
                event = torch.cuda.Event(enable_timing=False)
                event.record(from_stream)
            to_stream.wait_event(event)
        except BaseException as ordering_error:
            return ordering_error
        return None

    def _dense_apply_query_readiness(self, query, bound_stream, query_ready):
        """Order the declared producer work onto the admitted stream.

        ``None`` is not proven.  The public entry rejects a missing declaration
        before this point; the private adapter keeps the documented CPU helper
        path and labels it ``"unproven"``.
        """
        if query_ready is None:
            return "unproven"
        if bound_stream is None or query.device.type != "cuda":
            return "unproven"
        return order_query_readiness(query_ready, query, bound_stream)

    def _dense_readiness_corrupt(self, message):
        self.runtime._metrics.dense_corrupt_calls += 1
        raise KVLifecycleError("CORRUPT Dense: " + message)

    def _dense_validate_query_readiness(self, query, query_ready):
        """Validate an explicit ready-Q declaration before any Q read/kernel.

        Returns ``"missing"`` when no declaration was supplied or ``"valid"``.
        Raises ``KVLifecycleError`` for a non-ticket, unrecorded caller Event,
        forged/untrusted ticket, foreign device/stream, or a declaration bound to
        a different query view.
        """
        if query_ready is None:
            return "missing"
        try:
            validate_query_readiness(query_ready, query)
        except KVLifecycleError as error:
            message = str(error)
            prefix = "CORRUPT Dense: "
            body = (message[len(prefix):] if message.startswith(prefix)
                    else "invalid query readiness declaration")
            self._dense_readiness_corrupt(body)
        return "valid"

    @staticmethod
    def _dense_provider_identity_reason(runtime):
        """Admit only trusted canonical provider/dispatcher implementations.

        The canonical identities are captured at module import, so replacing a
        class method before the first admission cannot poison a lazy cache.  The
        checker verifies the exact audited provider class, the exact
        ``decode_device`` and ``_launch_attention`` function objects (inherited
        SM classes resolve to the audited Generic functions and remain admitted),
        and the exact unmodified ``PagedAttentionDispatcher.execute_device`` bound
        to the same provider.  Instance overrides, class replacements, spoofed
        module strings and a replaced stream-selecting launch helper are
        ineligible before launch.  Narrow trusted-code/concurrent global
        monkeypatch limits remain documented.
        """
        provider = runtime.attention_backend
        cls_ = type(provider)
        if cls_ not in _AUDITED_PROVIDER_CLASSES:
            return "provider"
        if "decode_device" in vars(provider):
            return "provider"
        if "_launch_attention" in vars(provider):
            return "provider"
        if cls_.__dict__.get("decode_device") is not None and (
                cls_.__dict__["decode_device"] not in _AUDITED_DECODE_FUNCTIONS):
            return "provider"
        if getattr(cls_, "decode_device", None) not in _AUDITED_DECODE_FUNCTIONS:
            return "provider"
        if cls_.__dict__.get("_launch_attention") is not None and (
                cls_.__dict__["_launch_attention"] not in _AUDITED_LAUNCH_FUNCTIONS):
            return "provider"
        if getattr(cls_, "_launch_attention", None) not in _AUDITED_LAUNCH_FUNCTIONS:
            return "provider"
        dispatcher = getattr(runtime, "dispatcher", None)
        if dispatcher is not None:
            if getattr(dispatcher, "attention_backend", None) is not provider:
                return "provider"
            if "execute_device" in vars(dispatcher):
                return "provider"
            if type(dispatcher).__dict__.get("execute_device") is not (
                    _AUDITED_DISPATCH_METHOD):
                return "provider"
            if getattr(type(dispatcher), "execute_device", None) is not (
                    _AUDITED_DISPATCH_METHOD):
                return "provider"
        return None

    def _dense_validate_and_snapshot(self, state, layer, *, guard,
                                     query_position=None):
        """Validate Host authorities under the arena guard, without device reads.

        A miss is returned only after checking *all* rows, including the staged
        tail and CPU payload. Device ABI masks cannot prove these invariants.
        """
        runtime = self.runtime
        tier, hot = runtime.active_tier, runtime.store

        def require(condition, message):
            if not condition:
                raise KVLifecycleError("CORRUPT Dense: " + message)

        try:
            with runtime._lock, tier._lock, hot._lock:
                require(runtime.request_table.owns(state), "foreign request")
                state.ensure_active()
                require(guard.coordinator is tier and not guard.closed
                        and not guard.submitted and guard.request_id == state.request_id
                        and tier._execution_guards.get(guard.token) is guard
                        and hot.has_execution_guard(guard.token), "invalid execution guard")
                require(0 <= layer < runtime.layer_count, "layer")
                length, size = int(state.layer_lengths[layer]), runtime.page_size
                require(length > 0, "empty context")
                require(query_position is None or int(query_position) == length - 1,
                        "query position")
                count = (length + size - 1) // size
                handles = state.block_table.handles
                require(len(handles) >= count, "incomplete page coverage")
                transaction = state.pending_append
                staged_logical = None
                entry = None
                if transaction is not None:
                    require(transaction.token_count == 1
                            and transaction.start == state.sequence_length
                            and transaction.end == length
                            and layer in transaction.completed_layers,
                            "staged transaction/layer")
                    staged_logical = transaction.start // size
                    entries = runtime._tier_pending_appends.get(state.request_id, ())
                    require(len(entries) == 1 and entries[0]["logical"] == staged_logical,
                            "staged mapping")
                    entry = entries[0]
                    fence = transaction.layer_fences.get(layer)
                    require(fence is not None and fence.kind == "append"
                            and fence.wait_succeeded and fence.error is None
                            and fence.status == "completed", "staged Append Fence")
                    # The existing CPU fixture's completed Append fence has no handles.
                    cpu_fence = runtime.device.type == "cpu" and fence.cuda_event is None
                    require(cpu_fence or handles[staged_logical] in fence.source_handles,
                            "staged Fence handle")
                else:
                    require(length == state.sequence_length, "committed length")
                    require(not runtime._tier_pending_appends.get(state.request_id),
                            "orphan append mapping")
                rows, identities, slots, resident = [], set(), set(), 0
                for logical, handle in enumerate(handles[:count]):
                    descriptor = runtime.page_pool.descriptor(handle)
                    require(descriptor.page_id == handle.page_id
                            and descriptor.generation == handle.generation,
                            "PageHandle descriptor identity")
                    identity = handle.identity()
                    require(identity not in identities, "duplicate page")
                    identities.add(identity)
                    require(descriptor.ref_count > 0
                            and runtime.ownership.request_mapping(state, logical)
                            in descriptor.logical_mappings, "request mapping/refs")
                    require(descriptor.state not in {
                        PageState.FREE, PageState.RELEASING, PageState.COPYING,
                        PageState.MIGRATING, PageState.EVICT_PENDING,
                    } and descriptor.inflight_io == 0, "page in flight")
                    valid = min(size, length - logical * size)
                    staged = logical == staged_logical
                    old_valid = (min(size, max(0, transaction.start - logical * size))
                                 if staged else valid)
                    require(descriptor.valid_tokens == old_valid, "valid token extent")
                    key = runtime._tier_registered_key(handle)
                    require(key is not None and key.pool_uuid == handle.pool_uuid
                            and key.page_id == handle.page_id
                            and key.page_generation == handle.generation
                            and key.data_epoch == descriptor.data_version,
                            "registration Generation/Epoch")
                    registration = tier._registration(key)
                    require(registration.page_handle.identity() == identity,
                            "Coordinator registration")
                    record = hot._record(key)
                    require(set(record.locations) == set(range(runtime.layer_count)),
                            "incomplete layer locations")
                    location = record.locations[layer]
                    is_resident = (location.gpu_state == ResidencyState.RESIDENT
                                   and location.gpu_slot is not None)
                    slot_id = -1
                    if is_resident:
                        hot.resolve_gpu_layer(key, layer, touch=False)
                        slot = hot._slot_record(location.gpu_slot, page_key=key)
                        slot_id = location.gpu_slot.slot_id
                        require(slot_id not in slots, "duplicate physical slot")
                        slots.add(slot_id)
                        require(not slot.inflight_io and not slot.single_page_write,
                                "slot write/IO in flight")
                        allowed_operations = set()
                        if staged:
                            require(entry["handle"].identity() == identity
                                    and entry["key"] == key
                                    and entry["slot"] == location.gpu_slot
                                    and not entry.get("write_inflight", False),
                                    "staged slot mapping")
                            operation = "append:{}:{}:{}".format(
                                state.request_id, transaction.start, logical)
                            require(entry["operation"] == operation and valid == old_valid + 1,
                                    "staged operation/extent")
                            allowed_operations.add(operation)
                        require(slot.pending_operations == allowed_operations,
                                "unknown/missing pending operation")
                        resident += 1
                    else:
                        require(not staged, "staged tail is not resident")
                        require(location.gpu_state == ResidencyState.ABSENT
                                and location.gpu_slot is None, "GPU transition")
                        # A cold prefix is safe only with a complete, current CPU copy.
                        for current_layer, item in record.locations.items():
                            require(item.cpu_state == ResidencyState.RESIDENT
                                    and item.cpu_slot is not None, "missing CPU payload")
                            page = runtime.cpu_store.read(
                                item.cpu_slot, expected_data_epoch=key.data_epoch)
                            require(page.layer == current_layer
                                    and str(page.logical_block_id) == key.logical_key
                                    and page.valid_tokens == valid, "CPU payload identity/extent")
                    rows.append((handle.page_id, logical, valid, slot_id,
                                 key.data_epoch, descriptor.data_version, handle.generation,
                                 descriptor.generation, 1 if is_resident else 2, staged))
                require(sum(row[2] for row in rows) == length, "incomplete token coverage")
                names = ("page_ids", "logical_ids", "valid_tokens", "physical_slots",
                         "expected_epochs", "current_epochs", "expected_generations",
                         "current_generations", "location_flags", "staged_mask")
                snapshot = dict(zip(names, zip(*rows)))
                eligible = resident == count
                snapshot.update(eligible=eligible,
                                reason=(None if eligible else "capacity"
                                        if count > hot.gpu_capacity_pages else "cold_prefix"),
                                length=length, required_pages=count, resident_pages=resident,
                                staged_rows=int(staged_logical is not None),
                                extra_handles=len(handles) - count)
                return snapshot
        except Exception as error:
            if str(error).startswith("CORRUPT Dense:"):
                raise
            raise KVLifecycleError("CORRUPT Dense: " + str(error)) from error

    def _build_dense_device_view(self, snapshot, *, device):
        fields = {"flat_page_ids": "page_ids", "logical_block_ids": "logical_ids",
                  "page_valid_tokens": "valid_tokens", "gpu_physical_slots": "physical_slots",
                  "expected_epochs": "expected_epochs", "current_epochs": "current_epochs",
                  "expected_generations": "expected_generations",
                  "current_generations": "current_generations", "location_flags": "location_flags",
                  "staged_tail_mask": "staged_mask"}
        values = {}
        for name, key in fields.items():
            dtype = (torch.bool if name == "staged_tail_mask" else torch.int64
                     if "epochs" in name or "generations" in name else torch.int32)
            values[name] = torch.tensor(snapshot[key], dtype=dtype, device=device)
            if torch.device(device).type == "cuda":
                self.runtime._metrics.dense_metadata_h2d_bytes += (
                    values[name].numel() * values[name].element_size())
        count = snapshot["required_pages"]
        values.update(block_table_indptr=torch.tensor((0, count), dtype=torch.int32, device=device),
                      valid_mask=torch.ones(count, dtype=torch.bool, device=device),
                      error_mask=torch.zeros(count, dtype=torch.int32, device=device))
        if torch.device(device).type == "cuda":
            self.runtime._metrics.dense_metadata_h2d_bytes += 8  # int32 indptr upload
        return DeviceSelectedPageView(**values, selection_name="dense", exact=True,
                                      selection_count=count, metadata={})

    def _dense_ineligible(self, reason):
        metrics = self.runtime._metrics
        metrics.dense_ineligible_calls += 1
        metrics.dense_ineligible_reasons[reason] = (
            metrics.dense_ineligible_reasons.get(reason, 0) + 1)

    def _dense_batch_from_snapshot(self, state, layer, snapshot, selected, device):
        """The executable Batch and selected view share one guarded Host source."""
        def upload(values):
            tensor = torch.tensor(values, dtype=torch.int32, device=device)
            if torch.device(device).type == "cuda":
                self.runtime._metrics.dense_metadata_h2d_bytes += tensor.numel() * 4
            return tensor
        length = snapshot["length"]
        empty = selected.flat_page_ids[:0]
        return PagedBatchViewV2(
            request_ids=(state.request_id,), query_indptr=upload((0, 1)),
            block_table_indptr=selected.block_table_indptr,
            flat_block_table=selected.flat_page_ids,
            flat_logical_block_ids=selected.logical_block_ids,
            flat_page_valid_tokens=selected.page_valid_tokens,
            flat_page_generations=selected.current_generations,
            sequence_lengths=upload((length,)), query_lengths=upload((1,)),
            tail_valid_tokens=upload((snapshot["valid_tokens"][-1],)),
            slot_mapping=SlotMapping(empty, empty),
            query_positions=upload((length - 1,)), page_size=self.runtime.page_size,
            layer=layer)

    @staticmethod
    def _dense_attach_cleanup(error, cleanup_error):
        try:
            error.kv_cleanup_errors = tuple(getattr(error, "kv_cleanup_errors", ())) + (cleanup_error,)
        except BaseException:
            # A provider's exception may forbid attribute assignment. Preserve
            # that primary exception rather than replacing it while annotating.
            pass

    def _attend_dense_device(self, state, layer, query, *, query_position=None,
                             causal=True, return_logsumexp=False,
                             query_ready=None, readiness_status=None):
        """Dense-only adapter; one cleanup owner, never replay after device work.

        Unit tests may call this adapter with CPU fixtures and a Fake provider;
        the public route still requires the real CUDA scope/environment gate.
        """
        runtime, metrics = self.runtime, self.runtime._metrics
        started = time.perf_counter()
        # U-1: the public entry has already validated + ordered the producer
        # dependency before any Q read and passes ``readiness_status``.  Direct
        # adapter calls validate here; a CUDA call without a ticket is
        # Dense-ineligible, never "proven".  CPU helper fixtures keep the
        # documented non-device path.
        if (query.device.type == "cuda"
                and torch.device(query.device) != runtime.device):
            # A cross-device caller cannot share this Guard's completion Event.
            # This return reads no Q, so it precedes readiness validation.
            self._dense_ineligible("device")
            return None
        if readiness_status is None:
            status = self._dense_validate_query_readiness(query, query_ready)
            if status == "missing" and query.device.type == "cuda":
                self._dense_ineligible("readiness")
                return None
        # Bind Dense to the caller's current compute stream, never to the
        # PyTorch default stream.  Every per-call tensor, the provider launch
        # and both completion Events stay on this one stream.
        bound_stream = (
            torch.cuda.current_stream(query.device)
            if query.device.type == "cuda" else None)
        runtime.dispatcher.last_decision = None
        runtime.dispatcher._engine_invoked = False
        guard = runtime.active_tier.begin_hot_cache_execution(state.request_id)
        # Retain the borrowed Q before any queued device work can detach it.
        guard.retain_refs((query,), reason="borrowed_query")
        device_work_possible = False
        abort_attempted = False
        error = result = snapshot = None
        selected = batch = local_query = None
        readiness = "unproven"
        metadata_start = metrics.dense_metadata_h2d_bytes
        clone_start = metrics.dense_query_clone_d2d_bytes
        wait_start = metrics.dense_guard_wait_ms
        try:
            snapshot = self._dense_validate_and_snapshot(
                state, layer, guard=guard, query_position=query_position)
            metrics.dense_required_pages += snapshot["required_pages"]
            metrics.dense_resident_pages += snapshot["resident_pages"]
            metrics.dense_staged_rows += snapshot["staged_rows"]
            if not snapshot["eligible"]:
                # Do not run Tiered unless abort really succeeded.
                abort_attempted = True
                guard.abort()
                guard = None
                self._dense_ineligible(snapshot["reason"])
                metrics.device_view_fallback_count += 1
                return None
            if query.device.type == "cuda":
                reason = self._dense_device_environment(query.device)
                if reason is not None:
                    abort_attempted = True
                    guard.abort()
                    guard = None
                    self._dense_ineligible(reason)
                    return None
            metrics.dense_eligible_calls += 1
            # R1: all candidate-queued Dense work is pinned to bound_stream.
            # The Guard Event is recorded after this work on the same stream,
            # so waiting it proves completion of every H2D/D2D/launch op the
            # candidate enqueued.  CPU fixtures use a nullcontext.
            with self._dense_stream_scope(bound_stream):
                try:
                    # U-1: establish the caller-declared ready-Q dependency on
                    # the admitted stream before any metadata/H2D/D2D/kernel
                    # work.  An invalid declaration raises readiness corruption
                    # here, before the provider is reachable.
                    if readiness_status is None:
                        readiness = self._dense_apply_query_readiness(
                            query, bound_stream, query_ready)
                    else:
                        readiness = readiness_status
                    device_work_possible = True
                    # U-10/G05: keep every per-call object that device work can
                    # still reference strongly attached to the Guard while the
                    # completion window is unproven.  This is retention, not an
                    # arena-release proof; release requires the Event.
                    selected = self._build_dense_device_view(snapshot, device=query.device)
                    guard.retain_refs((selected,), reason="selected_view")
                    # Build Batch and selection from the same post-Guard snapshot;
                    # no pre-admission device Batch or readback is needed.
                    batch = self._dense_batch_from_snapshot(
                        state, layer, snapshot, selected, query.device)
                    guard.retain_refs((batch,), reason="batch_view")
                    # Same-stream allocation also covers provider-local outputs.
                    local_query = query.clone(memory_format=torch.contiguous_format)
                    guard.retain_refs((local_query,), reason="query_clone")
                    if query.device.type == "cuda":
                        metrics.dense_query_clone_d2d_bytes += query.numel() * query.element_size()
                        if self._dense_device_environment(
                                query.device, expected_stream=bound_stream) is not None:
                            raise KVLifecycleError(
                                "Dense compute stream changed after metadata creation")
                    key_pool, value_pool = runtime.store.layer_view(layer)
                    request = DevicePagedAttentionInput(
                        query=local_query, key_pool_view=key_pool, value_pool_view=value_pool,
                        batch_view=batch, page_size=runtime.page_size,
                        num_query_heads=runtime.num_query_heads, num_kv_heads=runtime.num_kv_heads,
                        head_dim=runtime.head_dim, softmax_scale=runtime.softmax_scale,
                        causal=bool(causal), kv_dtype=runtime.policy.dtype.value,
                        output_dtype=runtime.policy.dtype.value, selected_pages=selected,
                        workspace=None, return_logsumexp=bool(return_logsumexp))
                    result = self._attend_active_tier_device_hit(
                        state, layer, request, guard, defer_final_metrics=True,
                        expected_stream=bound_stream, retain_result=True)
                except BaseException as stream_error:
                    # An exception can arrive after a device op was already
                    # enqueued (e.g. a partial query.clone) and before the
                    # post-clone check.  Register borrowed Q, retain every local
                    # that already exists, and order the escaped work onto bound
                    # *before* this scope restores, so the original Guard
                    # Event/close covers it, then preserve the primary error.
                    try:
                        guard.retain_refs(
                            (query, selected, batch, local_query, result),
                            reason="escaped_partial")
                    except BaseException as retain_error:
                        # Never replace the primary exception with a retention
                        # annotation; a guard may already have been released
                        # when the Event proved completion.
                        self._dense_attach_cleanup(stream_error, retain_error)
                    self._dense_cleanup_escaped_stream(
                        query, bound_stream, stream_error, guard)
                    raise
        except BaseException as current_error:
            error = current_error
            if str(error).startswith("CORRUPT Dense:"):
                metrics.dense_corrupt_calls += 1
        finally:
            if guard is not None:
                waiting = time.perf_counter()
                try:
                    if device_work_possible:
                        metrics.dense_guard_close_calls += 1
                        metrics.explicit_sync_count += 1
                        # Original bounded Guard close: the Guard Event is
                        # recorded on bound after any escaped-stream ordering
                        # dependency the inner cleanup enqueued before restore.
                        if bound_stream is None:
                            guard.close(timeout=runtime.prefetch_timeout_seconds)
                        else:
                            with torch.cuda.stream(bound_stream):
                                guard.close(timeout=runtime.prefetch_timeout_seconds)
                    elif not abort_attempted:
                        abort_attempted = True
                        guard.abort()
                except BaseException as cleanup_error:
                    if error is None:
                        error = cleanup_error
                    else:
                        self._dense_attach_cleanup(error, cleanup_error)
                finally:
                    if device_work_possible:
                        metrics.dense_guard_wait_ms += (time.perf_counter() - waiting) * 1000.0
        elapsed = (time.perf_counter() - started) * 1000.0
        if error is not None:
            # No submitted observation exists: the helper deferred it for Dense.
            try:
                self._record_dispatch_execution(
                    "decode", "active_tier_device_selected", "failed", error,
                    states=(state,), layer=layer, host_execute_ms=elapsed, dense_final=True)
            except BaseException as diagnostic_error:
                self._dense_attach_cleanup(error, diagnostic_error)
            raise error
        before_record = sum(metrics._attention_executions.values())
        try:
            metrics.attention_calls += 1
            metrics.decode_attention_ms += elapsed
            metrics.gpu_hit_device_attention_calls += 1
            metrics.workspace_peak_bytes = max(metrics.workspace_peak_bytes,
                int(result.provider_metrics.get("workspace_bytes", 0)))
            result.provider_metrics.update(
                attention_fence_id=guard.completion_fence.operation_id,
                selected_view="device", selection="dense", selected_metadata_d2h=0,
                explicit_sync_count=1, python_attention_wave_count=0,
                dense_query_ready=readiness,
                dense_required_pages=snapshot["required_pages"],
                dense_resident_pages=snapshot["resident_pages"],
                dense_staged_rows=snapshot["staged_rows"],
                dense_metadata_h2d_bytes=metrics.dense_metadata_h2d_bytes - metadata_start,
                dense_query_clone_d2d_bytes=metrics.dense_query_clone_d2d_bytes - clone_start,
                dense_guard_close_calls=1,
                dense_guard_wait_ms=metrics.dense_guard_wait_ms - wait_start,
                hot_cache_execution_guard="arena")
            completion = self._attention_completion_fence(
                result, "attention_device_call", stream=bound_stream)
            self._record_dispatch_execution(
                "decode", "active_tier_device_selected",
                "submitted" if completion is not None else "completed",
                completion_fence=completion, states=(state,), layer=layer,
                host_execute_ms=elapsed, dense_final=True)
        except BaseException as diagnostic_error:
            # A reporting failure cannot bypass the already completed Guard.
            if sum(metrics._attention_executions.values()) == before_record:
                try:
                    self._record_dispatch_execution(
                        "decode", "active_tier_device_selected", "failed", diagnostic_error,
                        states=(state,), layer=layer, host_execute_ms=elapsed, dense_final=True)
                except BaseException as cleanup_error:
                    self._dense_attach_cleanup(diagnostic_error, cleanup_error)
            raise
        return result

    def _route_context(self, states, layer, host_execute_ms=None, dispatched=False):
        if self.runtime._metrics._route_event_sink is None:
            return None
        decision = (self.runtime.dispatcher.last_decision or {}) if dispatched else {}
        request_ids = [state.request_id for state in states]
        return {
            "configured_provider": self.runtime.policy.attention_backend,
            "dispatcher_selected": decision.get("selected", "unavailable"),
            "dispatcher_backend": decision.get("attention_backend", "unavailable"),
            "engine_invoked": self.runtime.dispatcher._engine_invoked if dispatched else True,
            "request_id": request_ids[0] if len(request_ids) == 1 else "unavailable",
            "request_ids": request_ids,
            "session_id": "unavailable",
            "layer": int(layer),
            "kv_length": (
                states[0].pending_append.end if len(states) == 1
                and states[0].pending_append is not None
                else states[0].sequence_length if len(states) == 1 else "unavailable"
            ),
            "token_step": "unavailable",
            "attention_call_id": (self._attention_call_id if self._attention_call_id is not None
                                  else "unavailable"),
            "host_execute_ms": host_execute_ms if host_execute_ms is not None else "unavailable",
        }

    def _record_dispatch_execution(self, workload, path, status, error=None,
                                   completion_fence=None, states=(), layer=None,
                                   host_execute_ms=None, dense_final=False, returned_metrics=None):
        decision = self.runtime.dispatcher.last_decision or {}
        invoked = self.runtime.dispatcher._engine_invoked
        recorder = (self.runtime._metrics.record_dense_execution if dense_final
                    else self.runtime._metrics.record_attention_execution)
        native_mode = decision.get("selection_mode")
        binding = None
        if native_mode in ("configured_prefill", "native_decode") and invoked:
            proof_source = (
                "cuda_event" if completion_fence is not None else
                "cpu_return" if status == "completed" and self.runtime.device.type == "cpu" else None
            )
            reported = returned_metrics or {}
            returned = reported.get("provider")
            # A profiled wrapper can deliberately call a registered lower-width
            # implementation. Do not relabel that leaf as the wrapper or infer
            # operator calls from the logical batch width.
            binding = (decision["requested"], decision["selected"], native_mode,
                       decision["is_reference"], proof_source, returned,
                       reported.get("actual_attention_provider", returned),
                       reported.get("phase"), len(states), reported.get("native_tick"),
                       reported.get("native_op"), reported.get("attention_batch_size"),
                       reported.get("attention_operator_calls"))
            if "attention_batch_sizes" in decision:
                binding += (decision["attention_batch_sizes"],)
        recorder(
            native_phase_binding=binding,
            engine=(decision.get("attention_backend", "unavailable")
                    if invoked else "unavailable"),
            workload=decision.get("workload") or workload,
            execution_path=path, status=status,
            fallback_reason=decision.get("fallback_reason"),
            error=None if error is None else type(error).__name__,
            completion_fence=completion_fence,
            route_context=self._route_context(
                states, layer, host_execute_ms, dispatched=True
            ),
        )

    def _attention_completion_fence(self, result, kind, stream=None, *, request_ids=None, source_handles=()):
        """Record a unique Event after this call's final stream work.

        ``stream`` is supplied by Dense so the observation Event is recorded on
        the same caller compute stream that carried the provider launch, not on
        whatever current stream a later caller happens to hold.
        """
        if self.runtime.device.type != "cuda":
            return None
        if stream is None:
            event = torch.cuda.Event(enable_timing=False)
            event.record(torch.cuda.current_stream(self.runtime.device))
        else:
            with torch.cuda.device(stream.device):
                event = torch.cuda.Event(enable_timing=False)
                event.record(stream)
        fence = self.runtime.ownership._fence(kind, cuda_event=event, request_id=request_ids, source_handles=source_handles)
        result.provider_metrics["attention_completion_fence_id"] = fence.operation_id
        return fence

    @staticmethod
    def normalize_kv_tensor(tensor, total_tokens, num_kv_heads, head_dim, *, preserve_stride=False):
        if tensor.ndim == 4 and tensor.shape[0] == 1:
            tensor = tensor.squeeze(0).transpose(0, 1)
        if tensor.ndim != 3 or tuple(tensor.shape) != (
            int(total_tokens),
            int(num_kv_heads),
            int(head_dim),
        ):
            raise ValueError(
                "KV tensor must be [total_token, kv_head, head_dim], got {}".format(
                    tuple(tensor.shape)
                )
            )
        return tensor if preserve_stride else tensor.contiguous()

    def append(self, requests, layer, key, value, query_lengths, *, _rotary=None):
        runtime = self.runtime
        requests = tuple(requests)
        query_lengths = snapshot_host_lengths(query_lengths)
        if len(requests) != len(query_lengths) or not requests:
            raise ValueError("append batch metadata is invalid")
        admission = self._checked_admission()
        if _rotary is not None or self._bucketed_binding is not None:
            from ..dense_fusion import enabled
            if enabled("rope_kv") != (_rotary is not None):
                raise KVLifecycleError("RoPE KV append differs from selected fusion mode")
            if _rotary is not None:
                from .rope_kv import validate_append
                validate_append(_rotary, runtime, requests, layer, key, value, query_lengths)
        if admission is not None:
            verify_writer = getattr(admission, "verify_runtime_writer", None)
            if verify_writer is not None:
                verify_writer(runtime)
            admission.admit_append(requests, query_lengths)
            admission.admit_stream(runtime.device)
        if min(query_lengths) <= 0 or len({state.request_id for state in requests}) != len(requests):
            raise ValueError("invalid token count or duplicate append request")
        scope = getattr(runtime, "_tier_ragged_scope", None)
        if scope is not None:
            scope.guard_append(requests, query_lengths)
        if scope is None and runtime.active_tier_enabled and len(requests) != 1:
            raise NotImplementedError(
                "Active Tier append currently supports batch 1"
            )
        if runtime.selection.name == "rgkv" and len(requests) != 1:
            raise NotImplementedError("RGKV append currently supports batch 1")
        layer = host_index(layer, "layer")
        if layer < 0 or layer >= runtime.layer_count:
            raise IndexError("layer is outside KV runtime")
        total_tokens = sum(query_lengths)
        if total_tokens >= 2**31 or runtime.page_count > 2**31:
            raise ValueError("append exceeds int32 coordinate range")
        key_pool, value_pool = runtime.store.layer_view(layer)
        if self._pool_identity:
            if (self._store_identity() != self._pool_identity
                    or not key_pool.is_set_to(runtime.store.keys[layer])
                    or not value_pool.is_set_to(runtime.store.values[layer])):
                raise KVLifecycleError("append store or layer views changed")
        validate_disjoint_pools(key_pool, value_pool, key, value)
        key = self.normalize_kv_tensor(
            key, total_tokens, runtime.num_kv_heads, runtime.head_dim, preserve_stride=_rotary is not None
        )
        value = self.normalize_kv_tensor(
            value, total_tokens, runtime.num_kv_heads, runtime.head_dim, preserve_stride=_rotary is not None
        )
        if key.device != runtime.device or value.device != runtime.device:
            raise ValueError("KV append tensors are on the wrong device")
        if key.dtype != runtime.dtype or value.dtype != runtime.dtype:
            raise ValueError("KV append tensors have the wrong dtype")
        if scope is not None:
            for st in requests:
                if st.pending_append and layer in st.pending_append.completed_layers:
                    raise KVLifecycleError("layer was appended twice in one group tick")
            scope._tick = (requests, query_lengths)
        pending = []
        try:
            for state, token_count in zip(requests, query_lengths):
                transaction = runtime.ownership.begin_append(state, token_count)
                if layer in transaction.completed_layers:
                    raise KVLifecycleError(
                        "layer was appended twice in one transaction"
                    )
                pending.append(transaction)
            validate_transactions(runtime, requests, pending, layer,
                                  min(key_pool.size(0), value_pool.size(0)))
            with torch.inference_mode(False):
                if runtime.active_tier_enabled:
                    tier_pages = tuple(runtime._tier_append_slot_mapping(st, tx)
                                       for st, tx in zip(requests, pending))
                    validate_slot_range(
                        tuple(p for tx in pending for p in tx._tier_slots),
                        tuple(pos % runtime.page_size for tx in pending for pos in range(tx.start, tx.end)),
                        key_pool.size(0), runtime.page_size,
                    )
                    pages = tier_pages[0] if len(tier_pages) == 1 else torch.cat(tier_pages)
                else:
                    pages = torch.cat([item._write_pages for item in pending])
                offsets = torch.cat([item._write_offsets for item in pending])
            writer = runtime.kv_kernel_backend
            request = PagedKVAppendInput(
                key=key, value=value, key_pool_view=key_pool, value_pool_view=value_pool,
                slot_mapping=SlotMapping(pages, offsets), page_size=runtime.page_size,
                num_kv_heads=runtime.num_kv_heads, head_dim=runtime.head_dim,
            )
            stream = torch.cuda.current_stream(runtime.device) if runtime.device.type == "cuda" else None
            append_handles = runtime.ownership.begin_append_kernel(
                layer, requests, pending
            )
            if scope is not None:
                scope._unpublished = (layer, list(append_handles))
            try:
                if _rotary is None and taps.enabled():
                    taps.tensor_point("kv_write_k", key, layout="THD")
                    taps.tensor_point("kv_write_v", value, layout="THD")
                with bound_append(request, writer):
                    if _rotary is None:
                        writer.append_kv(request)
                    else:
                        writer.append_rotary_kv(request, _rotary, stream)
                        if taps.enabled():
                            taps.tensor_point("kv_write_k", _rotary.result[1], layout="THD")
                            taps.tensor_point("kv_write_v", value, layout="THD")
                append_fence = runtime.ownership.record_append_kernel(layer, append_handles, stream)
            except BaseException as original_error:
                if scope is not None:
                    # The outer exception handler proves completion and drains
                    # exact unpublished pins before releasing either owner's KV.
                    raise
                try:
                    runtime.ownership.abort_append_kernel(layer, append_handles, stream)
                except BaseException as cleanup_error:
                    try:
                        original_error.kv_cleanup_errors = (cleanup_error,)
                    except BaseException:
                        pass
                raise
            if scope is not None:
                scope._unpublished = None  # event registration succeeded
            taps.fence_point("kv_write", runtime.page_pool, layer, append_fence, stream)
            observer = getattr(runtime, "_append_observer", None)
            if observer is not None:
                observer(layer, writer, requests, query_lengths, append_fence)
            if hasattr(runtime.selection, "stage_append_layer"):
                offset = 0
                update_started = time.perf_counter()
                for state, transaction, token_count in zip(
                    requests, pending, query_lengths
                ):
                    runtime.selection.stage_append_layer(
                        runtime,
                        state,
                        layer,
                        key[offset : offset + token_count],
                        transaction,
                        (token_count,),
                    )
                    offset += token_count
                runtime._metrics.rgkv_update_ms += (
                    time.perf_counter() - update_started
                ) * 1000.0
            if runtime.active_tier_enabled:
                for state in requests:
                    runtime._tier_publish_append_layer(state, layer, append_fence)
            for state, transaction in zip(requests, pending):
                transaction.completed_layers.add(layer)
                transaction.layer_fences[layer] = append_fence
                state.layer_lengths[layer] = transaction.end
            runtime._metrics.append_calls += 1
            runtime._metrics.append_tokens += total_tokens
        except BaseException as original_error:
            if scope is not None:
                scope.fail_group(requests, original_error)
            cleanup_errors = []
            for state, transaction in zip(requests, pending):
                transaction._failed = True
                try:
                    if runtime.active_tier_enabled:
                        runtime._tier_abort_append(state)
                    runtime.ownership.abort_append(state)
                except BaseException as cleanup_error:
                    cleanup_errors.append(cleanup_error)
            if cleanup_errors:
                # Keep the actual append/provider exception as the raised
                # error; cleanup diagnostics remain inspectable without
                # masking the cause on Python 3.10.
                try:
                    original_error.kv_cleanup_errors = tuple(cleanup_errors)
                except BaseException:
                    pass
            raise
        for state in requests:
            if len(state.pending_append.completed_layers) == runtime.layer_count:
                transaction = state.pending_append
                committed = False
                try:
                    # Ownership first drains every layer Append Fence and
                    # publishes the one authoritative global Data Epoch.
                    runtime.ownership.commit(state)
                    committed = True
                    if runtime.active_tier_enabled:
                        runtime._tier_commit_append(state, transaction)
                    if hasattr(runtime.selection, "commit_append"):
                        update_started = time.perf_counter()
                        runtime.selection.commit_append(
                            runtime, state, transaction
                        )
                        runtime._metrics.rgkv_update_ms += (
                            time.perf_counter() - update_started
                        ) * 1000.0
                    elif hasattr(runtime.selection, "build_request_layer"):
                        changed = range(
                            transaction.start // runtime.page_size,
                            (transaction.end - 1) // runtime.page_size + 1,
                        )
                        for current_layer in range(runtime.layer_count):
                            runtime.selection.build_request_layer(
                                runtime,
                                state,
                                current_layer,
                                changed_blocks=changed,
                            )
                except BaseException as original_error:
                    if scope is not None:
                        scope.fail_group(requests, original_error)
                    cleanup_errors = []
                    publication_started = bool(
                        transaction.ownership_publication_started
                    )
                    if not committed and not publication_started:
                        # Ownership commit can fail while draining an Append
                        # Fence, before the authoritative Data Epoch exists.
                        # Discard transaction-local summaries and restore the
                        # original logical mappings/lengths exactly as any
                        # earlier append-layer failure would.
                        try:
                            if runtime.active_tier_enabled:
                                runtime._tier_abort_append(state)
                            runtime.ownership.abort_append(state)
                        except BaseException as cleanup_error:
                            cleanup_errors.append(cleanup_error)
                    # Once payload and Page epoch have committed, the prior
                    # payload cannot be reconstructed from compact summaries.
                    # Never expose a half-published Request: invalidate and
                    # release it completely while preserving the root error.
                    if committed or publication_started:
                        if runtime.active_tier_enabled:
                            try:
                                runtime._tier_unregister_state(
                                    state, validate_epoch=False
                                )
                            except BaseException as cleanup_error:
                                cleanup_errors.append(cleanup_error)
                        try:
                            if hasattr(runtime.selection, "abort_append"):
                                runtime.selection.abort_append(
                                    state, transaction
                                )
                        except BaseException as cleanup_error:
                            cleanup_errors.append(cleanup_error)
                        # release() must not re-enter ordinary append rollback:
                        # this request is being invalidated, not restored.
                        state.pending_append = None
                        try:
                            runtime.ownership.release(state)
                        except BaseException as cleanup_error:
                            cleanup_errors.append(cleanup_error)
                    if cleanup_errors:
                        try:
                            original_error.kv_cleanup_errors = tuple(
                                cleanup_errors
                            )
                        except BaseException:
                            pass
                    raise
        if scope is not None and all(state.pending_append is None for state in requests):
            scope._tick = None
        if runtime.active_tier_enabled:
            return tuple(SlotMapping(row_pages, tx.slot_offsets)
                         for row_pages, tx in zip(tier_pages, pending))
        return tuple(
            SlotMapping(item.slot_page_ids, item.slot_offsets)
            for item in pending
        )

    def attend(
        self,
        requests,
        layer,
        query,
        query_lengths,
        query_positions=None,
        causal=True,
        return_logsumexp=False,
        phase=None,
        query_ready=None,
        causal_window=None,
        prompt_lengths=None,
    ):
        runtime = self.runtime
        requests = tuple(requests)
        scope = getattr(runtime, "_tier_ragged_scope", None)
        if scope is None and runtime.active_tier_enabled and len(requests) != 1:
            raise NotImplementedError(
                "Active Tier attention currently supports batch 1"
            )
        query_lengths = snapshot_host_lengths(query_lengths)
        if scope is not None:
            scope.guard(requests, query_lengths)
            if not causal:
                raise ValueError("tiered dense research requires causal attention")
        total_tokens = sum(query_lengths)
        normalized_query = query
        if query.ndim == 4 and query.shape[0] == 1 and len(requests) == 1:
            normalized_query = query.squeeze(0).transpose(0, 1)
        if normalized_query.ndim != 3 or tuple(normalized_query.shape) != (
            total_tokens,
            runtime.num_query_heads,
            runtime.head_dim,
        ):
            raise ValueError(
                "query must be flattened [token, query_head, head_dim]"
            )
        dense_target = (runtime.active_tier_enabled
                        and runtime.selection.name == "dense")
        dense_readiness = "unproven"
        # The resident Native path can also consume Q on a different stream.
        # Its append fence only covers KV, never a separate Q producer. Order
        # an explicit declaration before contiguous() or selection reads Q.
        if query_ready is not None and (dense_target or query.device.type == "cuda"):
            self._dense_validate_query_readiness(query, query_ready)
            bound = (torch.cuda.current_stream(query.device)
                     if query.device.type == "cuda" else None)
            dense_readiness = self._dense_apply_query_readiness(
                query, bound, query_ready)
        dense_position = None
        if query_positions is not None:
            query_positions = tuple(query_positions)
        if (dense_target and phase in ("decode", PagedWorkload.DECODE)
                and query_lengths == (1,) and query_positions is not None):
            if len(query_positions) != 1:
                raise ValueError("query_positions must match the request batch")
            positions = query_positions[0]
            if isinstance(positions, torch.Tensor):
                if positions.device.type == "cuda":
                    runtime._metrics.query_positions_host_bridges += 1
                    runtime._metrics.query_positions_d2h_bytes += (
                        positions.numel() * positions.element_size())
                    runtime._metrics.host_scalar_readbacks += 1
                positions = positions.detach().reshape(-1).tolist()
            positions = snapshot_host_lengths(positions, "query positions")
            if len(positions) != 1:
                raise ValueError("Decode query position count must be one")
            dense_position = positions[0]
            query_positions = (positions,)
        admission = self._checked_admission()
        if admission is not None:
            if self._bucketed_binding is not None:
                admission.verify_runtime_writer(runtime)
            admission.admit_stream(runtime.device)
        batch = runtime.prepare_batch(
            requests,
            query_lengths,
            layer,
            query_positions=query_positions,
        )
        windowed = False
        if causal_window is not None:
            if type(causal_window) is not int or causal_window < 1 or causal is not True:
                raise ValueError("invalid causal window")
            longest = max(batch.host_sequence_lengths)
            if longest >= causal_window:
                from ..attention.paged.reference import (LegacyGatherSDPAReferenceBackend,
                                                        ReferencePagedExactBackend, WindowedReferenceInput)
                windowed = (query.device.type == "cpu" and not runtime.active_tier_enabled
                            and runtime.selection.name == "dense"
                            and type(runtime.dispatcher.attention_backend) in
                            (LegacyGatherSDPAReferenceBackend, ReferencePagedExactBackend))
                if longest > causal_window and not windowed:
                    raise ValueError("configured causal window requires a dense CPU reference provider")
        require_phase = getattr(getattr(runtime, "dispatcher", None), "require_phase", None)
        if callable(require_phase):
            require_phase(phase)
        workload = classify_paged_workload(batch, phase=phase)
        if admission is not None:
            admission.admit_attention(
                batch, normalized_query, runtime.device,
                causal, return_logsumexp, workload.value, runtime.page_count,
            )
        # U-1: validate and order the ready-Q dependency before *any* operation
        # that can read Q (the 4D view transforms are metadata-only, but the
        # contiguous copy and every adapter flatten/copy are not).  This runs
        # before the scope gates too, so an invalid explicit declaration cannot
        # fall through to Tiered just because another reason is ineligible, and
        # a valid declaration also orders Q for a documented Tiered fallback.
        dense_reason = None
        if dense_target:
            dense_reason = self._dense_scope_reason(
                requests, query, query_lengths, phase)
            if dense_reason is None and query_ready is None:
                # Missing proof is ordinary Dense ineligibility (documented
                # legacy Tiered policy), never labeled proven or repaired.
                self._dense_ineligible("readiness")
                dense_reason = "readiness"
        query = normalized_query.contiguous()
        if dense_target and scope is None:
            if dense_reason is None:
                requests[0].ensure_active()
                if not runtime.request_table.owns(requests[0]):
                    raise KVLifecycleError(
                        "Dense request belongs to another runtime")
                dense_result = self._attend_dense_device(
                    requests[0], layer, query, query_position=dense_position,
                    causal=causal, return_logsumexp=return_logsumexp,
                    query_ready=query_ready, readiness_status=dense_readiness)
                if dense_result is not None:
                    return dense_result
            elif dense_reason != "readiness":
                self._dense_ineligible(dense_reason)
        device_guard = None
        rgkv_decode = (
            runtime.active_tier_enabled
            and runtime.selection.name == "rgkv"
            and workload == PagedWorkload.DECODE
        )
        tiered_rgkv_decode = rgkv_decode and runtime.policy.rgkv_tiered_decode
        device_decode_candidate = (
            rgkv_decode and query.device.type == "cuda" and not tiered_rgkv_decode
            and self._device_decode_all_resident(requests[0], layer)
        )
        if device_decode_candidate or tiered_rgkv_decode:
            # Freeze hot-slot identity before selection gathers Location
            # metadata. This closes the selection-to-launch reuse window while
            # leaving Request refs and Page ownership untouched.
            device_guard = runtime.active_tier.begin_hot_cache_execution(
                request_id=requests[0].request_id
            )
        selection_started = time.perf_counter()
        try:
            if scope is not None and scope.is_sparse:
                from .selection.ragged_sparse import select_owners
                selected=select_owners(runtime,requests,layer,query,batch,workload.capability_phase)
            else:
                selected = runtime.selection.select(requests, layer, query, batch)
        except BaseException as error:
            if device_guard is not None:
                # Selection can enqueue scorer/assert kernels. Preserve arena
                # identity until the current stream reaches this event.
                try:
                    fence = device_guard.submit_close()
                    error.attention_fence_id = fence.operation_id
                    if tiered_rgkv_decode:
                        fence.wait(timeout_seconds=runtime.prefetch_timeout_seconds)
                except BaseException as cleanup_error:
                    try:
                        error.kv_cleanup_errors = (cleanup_error,)
                    except BaseException:
                        pass
            if "stale" in str(error).lower() and runtime.selection.name != "dense":
                runtime._metrics.rgkv_stale_index_count += 1
            raise
        selection_enqueue_ms = (time.perf_counter() - selection_started) * 1000.0
        device_decode = (
            device_decode_candidate
            and isinstance(selected, DeviceSelectedPageView)
        )
        if (device_decode_candidate or tiered_rgkv_decode) and not isinstance(
            selected, DeviceSelectedPageView
        ):
            fence = device_guard.submit_close()
            if tiered_rgkv_decode:
                fence.wait(timeout_seconds=runtime.prefetch_timeout_seconds)
            error = KVLifecycleError(
                "RGKV CUDA Decode did not produce DeviceSelectedPageView"
            )
            error.attention_fence_id = fence.operation_id
            raise error
        selected_entries = None
        if tiered_rgkv_decode:
            try:
                selected_entries = selected.resolve_entries(
                    requests, runtime.page_pool
                )
            except BaseException as error:
                try:
                    device_guard.close(timeout=runtime.prefetch_timeout_seconds)
                except BaseException as cleanup_error:
                    error.kv_cleanup_errors = (cleanup_error,)
                raise
            device_guard.close(timeout=runtime.prefetch_timeout_seconds)
        if runtime.selection.name != "dense":
            scorer = getattr(runtime.selection, "scorer", None)
            selection_stats = (
                runtime.selection.stats()
                if hasattr(runtime.selection, "stats")
                else {}
            )
            runtime._metrics.observe_rgkv_selection(
                pages_total=int(batch.flat_block_table.shape[0]),
                pages_selected=int(selected.flat_page_ids.shape[0]),
                index_bytes=int(selection_stats.get("index_bytes", 0)),
                selection_enqueue_ms=float(selection_enqueue_ms),
                # CUDA score/top-k duration needs device events resolved after
                # a later synchronization.  Do not mislabel host enqueue time
                # as kernel execution time.
                timing_sampled=False,
                # Scoring itself stays tensorized. The current CPU
                # Ownership/Location bridge packs boundaries, logical IDs,
                # physical IDs and valid-token metadata into one bulk Host
                # transfer. It remains an explicit synchronization, but is no
                # longer one synchronization per selected scalar/page.
                cpu_sync_count=(
                    0
                    if device_decode
                    else int(selected.logical_block_ids.device.type == "cuda")
                ),
                # Device epoch validation rejects stale metadata without a
                # candidate-wide host scan, but PageHandle generation and
                # lifecycle authority are still checked once per selected
                # entry by resolve_entries(). Keep that bridge visible.
                host_authority_page_checks=(
                    0
                    if device_decode
                    else int(selected.flat_page_ids.shape[0])
                ),
            )
        key_pool, value_pool = runtime.store.layer_view(layer)
        request_type = DevicePagedAttentionInput if device_decode else PagedAttentionInput
        if windowed:
            request_type = WindowedReferenceInput
        extra = {"causal_window": causal_window} if windowed else {}
        # HF may configure a window larger than the complete workload.
        # Such a prefix is still fully dense. Keep its real prompt lengths
        # for both CPU SDPA paths, without overriding windowed dispatch.
        if (prompt_lengths is not None and phase == "prefill" and causal is True
                and not windowed and query.device.type == "cpu"
                and query.dtype == torch.bfloat16 and not runtime.active_tier_enabled
                and runtime.selection.name == "dense" and not return_logsumexp):
            from ..attention.paged.reference import CPUChunkedPrefillInput, LegacyGatherSDPAReferenceBackend
            if type(runtime.dispatcher.attention_backend) is LegacyGatherSDPAReferenceBackend:
                request_type = CPUChunkedPrefillInput
                extra["prompt_lengths"] = tuple(prompt_lengths)
        request = request_type(
            query=query,
            key_pool_view=key_pool,
            value_pool_view=value_pool,
            batch_view=batch,
            page_size=runtime.page_size,
            num_query_heads=runtime.num_query_heads,
            num_kv_heads=runtime.num_kv_heads,
            head_dim=runtime.head_dim,
            softmax_scale=runtime.softmax_scale,
            causal=bool(causal),
            kv_dtype=runtime.policy.dtype.value,
            output_dtype=(
                "bf16" if runtime.dtype == torch.bfloat16
                else "fp16" if runtime.dtype == torch.float16
                else "fp32"
            ),
            selected_pages=selected,
            workspace=None,
            return_logsumexp=bool(return_logsumexp),
            **extra,
        )
        if device_decode:
            return self._attend_active_tier_device_hit(
                requests[0], layer, request, device_guard, workload
            )
        if runtime.active_tier_enabled:
            selected_count = int(selected.flat_page_ids.shape[0])
            is_cuda_bridge = selected.logical_block_ids.device.type == "cuda"
            if workload == PagedWorkload.DECODE:
                runtime._metrics.observe_decode_execution(
                    selected_metadata_d2h=int(is_cuda_bridge),
                    selected_metadata_d2h_bytes=(
                        8 * (len(requests) + 1 + (9 if tiered_rgkv_decode else 3) * selected_count)
                        if is_cuda_bridge else 0
                    ),
                    host_scalar_readbacks=int(is_cuda_bridge),
                    # Each page is visited twice by the bounded two-pass
                    # implementation. CUDA waves synchronously close after
                    # each visit; CPU reference waves are not CUDA syncs.
                    explicit_sync_count=(
                        2 * selected_count * int(is_cuda_bridge)
                        + int(tiered_rgkv_decode and is_cuda_bridge)
                    ),
                    python_attention_wave_count=2 * selected_count,
                )
            return self._attend_active_tier(
                requests, layer, request, selected, workload,
                selected_entries=selected_entries, scope=scope,
            )
        if selected.logical_block_ids.device.type == "cuda":
            selected_count = int(selected.flat_page_ids.shape[0])
            runtime._metrics.observe_decode_execution(
                selected_metadata_d2h=1,
                selected_metadata_d2h_bytes=8 * (len(requests) + 1 + 3 * selected_count),
            )
        handles = selected.resolve_handles(requests, runtime.page_pool)
        runtime.ownership.begin_attention_kernel(layer, handles)
        started = time.perf_counter()
        runtime.dispatcher.last_decision = None
        runtime.dispatcher._engine_invoked = False
        if runtime._metrics._route_event_sink is not None:
            self._route_started = (
                "paged_dispatcher",
                workload.value,
                requests, layer, started,
            )
        try:
            if self._bucketed_binding is not None:
                from ..attention.paged.bucketed_kv import bind_bucket_pages
                self._checked_admission()
                request = bind_bucket_pages(request, requests, handles, layer, ownership=runtime.ownership)
            elif runtime.device.type == "cpu" and getattr(runtime, "_pipeline_cpu_buckets", None) is not None:
                from ..attention.paged.bucketed_kv import bind_bucket_pages
                runtime._pipeline_cpu_buckets.verify_cpu_attention(runtime)
                request = bind_bucket_pages(request, requests, handles, layer, ownership=runtime.ownership)
            result = runtime.dispatcher.execute(request, phase=workload)
            self._engine_returned = True
        except BaseException as original_error:
            self._record_dispatch_execution(
                workload.value,
                "paged_dispatcher", "failed", original_error,
                states=requests, layer=layer,
                host_execute_ms=(time.perf_counter() - started) * 1000.0,
            )
            try:
                failed_fence = runtime.ownership.abort_attention_kernel(
                    layer, handles, error=original_error
                )
                original_error.attention_fence_id = failed_fence.operation_id
            except BaseException as cleanup_error:
                try:
                    original_error.kv_cleanup_errors = (cleanup_error,)
                except BaseException:
                    pass
            raise
        elapsed = (time.perf_counter() - started) * 1000.0
        runtime._metrics.attention_calls += 1
        if workload == PagedWorkload.DECODE:
            runtime._metrics.decode_attention_ms += elapsed
        else:
            runtime._metrics.prefill_attention_ms += elapsed
        workspace_bytes = int(
            result.provider_metrics.get("workspace_bytes", 0)
        )
        runtime._metrics.workspace_peak_bytes = max(
            runtime._metrics.workspace_peak_bytes,
            workspace_bytes,
        )
        fence = runtime.ownership.record_attention_kernel(
            layer,
            handles,
            request_ids=(state.request_id for state in requests),
        )
        if taps.enabled() and fence.cuda_event is not None:
            taps.fence_point("kv_last_read", runtime.page_pool, layer, fence,
                             torch.cuda.current_stream(runtime.device))
        result.provider_metrics["attention_fence_id"] = fence.operation_id
        result.provider_metrics["selected_pin_count"] = len(handles)
        completion_fence = self._attention_completion_fence(
            result, "attention_call"
        )
        self._record_dispatch_execution(
            workload.value,
            "paged_dispatcher",
            "submitted" if completion_fence is not None else "completed",
            completion_fence=completion_fence, returned_metrics=result.provider_metrics,
            states=requests, layer=layer, host_execute_ms=elapsed,
        )
        return result

    def _attend_active_tier_device_hit(self, state, layer, request, guard,
                                     workload=PagedWorkload.DECODE, *,
                                     defer_final_metrics=False,
                                     expected_stream=None, retain_result=False):
        """Launch the strict all-GPU-resident device-selected Decode path.

        Selection IDs, Page generation/epoch validation and logical-to-hot-slot
        resolution remain device resident.  The arena-wide execution guard is
        ownership-neutral: it only prevents Location slot reuse until the
        compute-stream event completes.
        """

        runtime = self.runtime
        started = time.perf_counter()
        runtime.dispatcher.last_decision = None
        runtime.dispatcher._engine_invoked = False
        if runtime._metrics._route_event_sink is not None:
            self._route_started = ("active_tier_device_selected", "decode",
                                   (state,), layer, started)
        try:
            result = runtime.dispatcher.execute_device(
                request, phase=workload
            )
            self._engine_returned = True
        except BaseException as original_error:
            if not defer_final_metrics:
                self._record_dispatch_execution(
                    "decode", "active_tier_device_selected", "failed",
                    original_error, states=(state,), layer=layer,
                    host_execute_ms=(time.perf_counter() - started) * 1000.0,
                )
            # The provider may have enqueued validation or partial kernel work
            # before raising.  For Dense (defer_final_metrics) the outer Dense
            # cleanup is the single submit/close owner on *all* exceptions: it
            # joins any escaped stream onto bound before the outer finally
            # records the Guard Event there.  Submitting here would record the
            # Event on whatever stream the provider left current and release the
            # arena before bound work is covered.  RGKV keeps its original path.
            if not defer_final_metrics:
                cleanup_error = None
                try:
                    fence = guard.submit_close()
                    original_error.attention_fence_id = fence.operation_id
                except BaseException as current_error:
                    cleanup_error = current_error
                if cleanup_error is not None:
                    try:
                        original_error.kv_cleanup_errors = (cleanup_error,)
                    except BaseException:
                        pass
            raise
        elapsed = (time.perf_counter() - started) * 1000.0
        if retain_result and result is not None:
            # G05/U-10: keep the provider output (and any logsumexp) strongly
            # referenced by the Guard until device completion is proven.  Retain
            # before the provider-stream check below so a violation/join failure
            # cannot detach the output.
            guard.retain_refs((result,), reason="provider_output")
        if expected_stream is not None:
            observed = torch.cuda.current_stream(request.query.device)
            if observed != expected_stream:
                # U-2: the provider changed the admitted compute stream and did
                # not restore it.  The final proof must cover *both* the original
                # bound work and every escaped stream.  Join escaped -> bound
                # with a correct-direction dependency edge (Event on the escaped
                # stream, bound waits on it); the outer bounded close then
                # records the single Guard Event on bound, which covers both.
                # Never record the Guard Event on the escaped stream alone.
                change_error = KVLifecycleError(
                    "provider changed the admitted Dense compute stream")
                join_error = self._dense_order_stream(
                    request.query.device, observed, expected_stream)
                if join_error is not None:
                    # No edge, therefore no proof that covers both streams.
                    # Fail closed by retaining the same Guard and its tensors;
                    # ordinary close must not release on an unrelated Event.
                    guard.retain_unproven("provider_stream_join_failed")
                    self._dense_attach_cleanup(change_error, join_error)
                    raise change_error
                # The join is enqueued on bound; re-raising lets the outer
                # finally record/wait the Guard Event on bound (under the bound
                # scope), which now covers the original and escaped work.
                raise change_error
        fence = guard.submit_close()
        if defer_final_metrics:
            return result
        runtime._metrics.attention_calls += 1
        runtime._metrics.decode_attention_ms += elapsed
        runtime._metrics.workspace_peak_bytes = max(
            runtime._metrics.workspace_peak_bytes,
            int(result.provider_metrics.get("workspace_bytes", 0)),
        )
        runtime._metrics.observe_decode_execution(
            gpu_hit_device_attention_calls=1,
        )
        result.provider_metrics["attention_fence_id"] = fence.operation_id
        result.provider_metrics["selected_view"] = "device"
        result.provider_metrics["selected_metadata_d2h"] = 0
        result.provider_metrics["host_scalar_readbacks"] = 0
        result.provider_metrics["explicit_sync_count"] = 0
        result.provider_metrics["python_attention_wave_count"] = 0
        result.provider_metrics["device_view_fallback_count"] = 0
        result.provider_metrics["hot_cache_execution_guard"] = "arena"
        completion_fence = self._attention_completion_fence(
            result, "attention_device_call"
        )
        self._record_dispatch_execution(
            "decode", "active_tier_device_selected", "submitted",
            completion_fence=completion_fence,
            states=(state,), layer=layer, host_execute_ms=elapsed,
        )
        return result

    def _attend_active_tier(
        self, states, layer, request, selected, workload, selected_entries=None, scope=None
    ):
        """Run exact attention through one-page residency waves."""

        runtime = self.runtime
        bridged_device_selection = selected_entries is not None
        if selected_entries is None:
            selected_entries = selected.resolve_entries(
                states, runtime.page_pool
            )
        if scope is not None and scope.is_sparse:
            from .selection.ragged_sparse import validate_receipt
            counts = validate_receipt(
                runtime, selected, states, layer, request.batch_view.host_sequence_lengths,
                selected_entries, expected_phase=workload.capability_phase,
            )
            owners=tuple(state for state,count in zip(states,counts) for _ in range(count))
        elif scope is not None:
            owners = tuple(state for state, length in zip(states, request.batch_view.host_sequence_lengths)
                           for _ in range((length + runtime.page_size - 1) // runtime.page_size))
            if len(owners) != len(selected_entries):
                raise ValueError("dense selected span does not match request page counts")
        else:
            owners = (states[0],) * len(selected_entries)
        handles = tuple(entry.handle for entry in selected_entries)
        selected_keys_ordered = tuple(
            runtime._tier_registered_key(entry.handle)
            for entry in selected_entries
        )
        selected_keys = set(selected_keys_ordered)
        if None in selected_keys:
            raise KVLifecycleError(
                "selected logical page has no Active Tier location"
            )
        visited_keys = set()
        prefetched_keys = set()
        prefetch_submissions = 0
        visit = 0

        @contextmanager
        def page_loader(index):
            nonlocal visit, prefetch_submissions
            state = owners[index]
            key = selected_keys_ordered[index]
            if key is None:
                raise KVLifecycleError(
                    "selected logical page has no Active Tier location"
                )
            visit += 1
            visited_keys.add(key)
            wave = runtime.active_tier.acquire_wave(
                (key,),
                request_id="tier-attention:{}:{}:{}".format(
                    state.request_id, int(layer), visit
                ),
                timeout=runtime.prefetch_timeout_seconds,
                layer=int(layer),
                trace_context=(
                    {"request_id": state.request_id,
                     "attention_call_id": self._attention_call_id}
                    if self._attention_call_id is not None else None
                ),
            )
            try:
                prefetched_keys.update(wave.prefetched_page_keys)
                prefetch_submissions += len(wave.prefetched_page_keys)
                page = wave.layer_pages(layer)[0]
                yield page.key, page.value
            finally:
                wave.close(timeout=runtime.prefetch_timeout_seconds)

        started = time.perf_counter()
        workload = classify_paged_workload(request.batch_view, phase=workload).value
        if runtime._metrics._route_event_sink is not None:
            self._route_started = (
                "active_tier_streaming", workload, states, layer, started,
            )
        if scope is not None:
            scope.before_compute()
        failure_phase = "compute"
        fence = None
        try:
            if scope is not None:
                result = runtime._tier_streaming_attention.execute_ragged_dense(
                    request, page_loader, selected_entries, states, scope)
            else:
                result = runtime._tier_streaming_attention.execute(
                    request, page_loader, page_metadata=tuple(
                        (entry.logical_block_id, entry.valid_tokens) for entry in selected_entries))
            self._engine_returned = True
            failure_phase = "physical_readset"
            if visited_keys != selected_keys:
                raise KVLifecycleError(
                    "temporary attention pin/read set diverged from Selection"
                )
            if not prefetched_keys.issubset(selected_keys):
                raise KVLifecycleError(
                    "Active Tier prefetched a page outside Selection"
                )
            elapsed = (time.perf_counter() - started) * 1000.0
            runtime._metrics.attention_calls += 1
            if workload == PagedWorkload.DECODE:
                runtime._metrics.decode_attention_ms += elapsed
            else:
                runtime._metrics.prefill_attention_ms += elapsed
            workspace_bytes = int(
                result.provider_metrics.get("workspace_bytes", 0)
            )
            runtime._metrics.workspace_peak_bytes = max(
                runtime._metrics.workspace_peak_bytes, workspace_bytes
            )
            failure_phase = "completion_event"
            completion_fence = (
                self._attention_completion_fence(
                    result, "attention_tiered_call", request_ids=tuple(st.request_id for st in states),
                    source_handles=handles) if scope is not None
                else self._attention_completion_fence(result, "attention_tiered_call")
            )
            if completion_fence is None:
                if scope is not None and runtime.device.type == "cuda":
                    raise KVLifecycleError("missing group CUDA completion event")
                fence = runtime.ownership._fence(
                    "attention_tiered_streaming",
                    request_id=tuple(state.request_id for state in states),
                    source_handles=handles,
                ).mark_completed(runtime.ownership._next_operation_epoch())
            else:
                fence = completion_fence
            failure_phase = "completion_registration"
            runtime.ownership._remember_fence(fence)
            if scope is not None and completion_fence is not None:
                scope.remember_group(fence, states, handles, layer)
            failure_phase = "diagnostic_publication"
            result.provider_metrics["attention_fence_id"] = fence.operation_id
            result.provider_metrics["selected_pin_count"] = 1
            result.provider_metrics["tiered_selected_pages"] = len(handles)
            result.provider_metrics["kernel_actual_read_pages"] = len(visited_keys)
            result.provider_metrics["temporary_attention_pin_peak"] = 1
            result.provider_metrics["prefetch_selected_only"] = True
            result.provider_metrics["prefetch_unique_pages"] = len(prefetched_keys)
            result.provider_metrics["prefetch_page_submissions"] = prefetch_submissions
            runtime._metrics.record_attention_execution(
                engine=runtime._tier_streaming_attention.name,
                workload=workload, execution_path="active_tier_streaming",
                residency_path=("cold_page_migration" if prefetched_keys
                                else "all_resident"),
                status=("submitted" if completion_fence is not None else "completed"),
                completion_fence=completion_fence,
                route_context=self._route_context(states, layer, elapsed),
            )
            return result
        except BaseException as error:
            if scope is not None:
                # A bookkeeping error after computation must not make a tick
                # replayable. A registered event is not completion evidence.
                scope.failed_attention = {
                    "request_ids": tuple(state.request_id for state in states),
                    "handles": handles, "fence": fence, "phase": failure_phase,
                    "error": error, "device": str(runtime.device),
                }
                failed = dict(engine=runtime._tier_streaming_attention.name,
                    workload=workload, execution_path="active_tier_streaming",
                    residency_path=("cold_page_migration" if prefetched_keys else "all_resident"),
                    status="failed", error=type(error).__name__,
                    route_result=("model_output_not_published:" + failure_phase))
                try:
                    runtime._metrics.record_attention_execution(
                        **failed, route_context=self._route_context(states, layer,
                        (time.perf_counter() - started) * 1000.0))
                except BaseException as diagnostic_error:
                    # Never ask a failed sink to emit again. Preserve a local
                    # failure count separately from external diagnostic delivery.
                    error.kv_diagnostic_error = diagnostic_error
                    runtime._metrics.record_attention_execution(**failed, emit_route=False)
                finally:
                    scope.fail_group(states, error)
            else:
                # Preserve the B1 observation contract for unscoped callers.
                if self._engine_returned:
                    raise
                runtime._metrics.record_attention_execution(
                    engine=runtime._tier_streaming_attention.name,
                    workload=workload, execution_path="active_tier_streaming",
                    residency_path=("cold_page_migration" if prefetched_keys else "all_resident"),
                    status="failed", error=type(error).__name__,
                    route_context=self._route_context(states, layer,
                        (time.perf_counter() - started) * 1000.0))
            raise
