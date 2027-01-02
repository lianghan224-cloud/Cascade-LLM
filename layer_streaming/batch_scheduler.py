"""Bounded single-device request queue over packed paged KV work items."""

from collections import deque
from dataclasses import dataclass, field
from inspect import getattr_static
import threading

import torch

from .batch_generation import run_batch_work_item
from .batch_schedule import RAGGED_CHUNKS, WorkItemMeta, pack_prefill_chunks
from .batch_schedule_compat import prepare_batch_schedule
from .chat import SamplingConfig, select_next_token, validated_stop_ids
from .kv.allocator import decide_admission, pages_for_tokens
from .kv.ragged_api import RaggedBatchKVCache
from .kv.types import host_index


class BatchAdmissionQueueFull(RuntimeError):
    """Admission was refused before creating a request or reserving KV."""


class _SubmittedSampling(SamplingConfig):
    """The validated settings of an admitted or queued request never change."""
    def __setattr__(self, name, value):
        if name in vars(self) or name not in self.__dataclass_fields__:
            raise AttributeError("submitted sampling parameters are immutable")
        super().__setattr__(name, value)

    def __delattr__(self, name):
        raise AttributeError("submitted sampling parameters are immutable")


@dataclass
class BatchRequest:
    request_id: int
    prompt: tuple
    sampling: SamplingConfig
    eos_token_ids: frozenset
    _generator: torch.Generator = field(repr=False)
    _sampling_binding: tuple = field(repr=False)
    state: object = None
    prefill_cursor: int = 0
    pending_token: int | None = None
    generated: list = field(default_factory=list)
    status: str = "queued"
    remote_released: bool = False
    cleanup_uncertain: str | None = None
    remote_admission_receipt: object = None
    forced_ids: tuple | None = None

    def __setattr__(self, name, value):
        if name in ("request_id", "prompt", "sampling", "eos_token_ids", "_sampling_binding", "forced_ids") and name in vars(self):
            raise AttributeError("submitted request parameters are immutable")
        super().__setattr__(name, value)

    def __delattr__(self, name):
        if name in ("request_id", "prompt", "sampling", "eos_token_ids", "_sampling_binding", "forced_ids"):
            raise AttributeError("submitted request parameters are immutable")
        super().__delattr__(name)

    @property
    def generator(self):
        # An inspection handle must not change this request's future draws.
        rng = self._generator
        return None if rng is None else torch.Generator(device=rng.device).set_state(rng.get_state())

    @property
    def capacity_tokens(self):
        return len(self.prompt) + self.sampling.max_new_tokens


class ContinuousBatchScheduler:
    """Fair round-robin batch steps with full-context page reservations."""

    @classmethod
    def scheduled(cls, *args, **kwargs):
        """New public contract: every ragged work item has authoritative metadata."""
        if "require_explicit_phase" in kwargs:
            raise ValueError("the scheduled constructor does not accept a phase override")
        return cls(*args, **kwargs, require_explicit_phase=True)

    @classmethod
    def legacy(cls, *args, **kwargs):
        """Replay the unqualified constructor, without disabling binding/sidecar guards."""
        if "require_explicit_phase" in kwargs:
            raise ValueError("the legacy constructor does not accept a phase override")
        return cls(*args, **kwargs, require_explicit_phase=False)

    def __init__(self, kv_runtime, executor, model_runtime, *, max_queued=32,
                 max_active=8, prefill_chunk_tokens=128, max_batch_size=8, max_context_tokens=None,
                 schedule_binding=None, hybrid_binding=None, hybrid_mode="production", require_explicit_phase=False):
        self._hybrid = hybrid_binding
        self._hybrid_permit = None
        self.kv_runtime = kv_runtime
        self.executor = executor
        self.model_runtime = model_runtime
        if hybrid_binding is None:
            if hybrid_mode != "production":
                raise ValueError("a hybrid research profile needs an explicit binding")
            prepare = prepare_batch_schedule
        else:
            from .qualification import require_hybrid_service
            self._hybrid_permit = require_hybrid_service(hybrid_binding, executor, model_runtime, mode=hybrid_mode)
            prepare = hybrid_binding.build_schedule
        self._schedule = prepare(
            kv_runtime, executor, model_runtime, max_queued=max_queued, max_active=max_active,
            max_batch_size=max_batch_size, prefill_chunk_tokens=prefill_chunk_tokens,
            max_context_tokens=max_context_tokens, binding=schedule_binding,
        )
        self._bound_schedule = self._schedule
        self._bound_execution = self._execution_identity()
        self._executor_top_k = getattr(executor, "top_k", None)
        self._state_owner = kv_runtime if hybrid_binding is None else hybrid_binding
        self._model_owner = model_runtime
        (self.max_queued, self.max_active, self.max_batch_size, self.prefill_chunk_tokens,
         self.max_context_tokens, self.max_work_item_tokens,
         self.max_work_item_requests) = self._schedule.control_limits
        if self._hybrid_permit is not None:
            widths = self._schedule.capability.decode_widths or tuple(range(1, self.max_batch_size + 1))
            self._hybrid_permit.check(context=self.max_context_tokens, prefill=self.prefill_chunk_tokens, widths=widths)
        self._window = None
        if getattr(type(model_runtime), "pipeline_window", False) is True:
            from .pipeline_window import WindowPipelineRuntime
            from .batch_schedule_compat import is_pipeline_binding
            if (type(model_runtime) is not WindowPipelineRuntime or hybrid_binding is not None
                    or not is_pipeline_binding(schedule_binding, kv_runtime, executor, model_runtime)):
                raise ValueError("unbound pipeline scheduler")
            model_runtime.verify_binding(kv_runtime, executor)
            self._window = model_runtime
            self._driving = threading.Lock()
            self._retiring = set()
            self._finishing = set()
        self._linear_plan = getattr(model_runtime, "backend_phase_plan", None)
        if self._linear_plan is not None:
            if hybrid_binding is not None or (self._window is None and
                                               getattr(model_runtime, "run_batch_work_item", None) is not None):
                raise ValueError("explicit Linear phase sidecar requires a local Dense execution path")
            if self._schedule.capability.phase_separated:
                domain = self._schedule.capability.decode_widths
                linear_domain = self._linear_plan.decode_widths
                if type(domain) is range and type(linear_domain) is range:
                    covered = (linear_domain.start == linear_domain.step == 1
                               and min(domain.stop - 1, self.max_batch_size) in linear_domain)
                else:
                    covered = all(w in linear_domain for w in domain if w <= self.max_batch_size)
                if not covered:
                    raise ValueError("Linear phase plan does not cover scheduled Decode widths")
            cols = bool(getattr(executor, "requestwise_linear", False))
            if self.max_batch_size > 1 and self._linear_plan.requestwise_linear != cols:
                raise ValueError("qualified Linear packing does not match executor")
        # A distributed executor can require homogeneous, authoritative metadata
        # without inheriting any local Linear sidecar or fixed Decode profile.
        if type(require_explicit_phase) is not bool:
            raise ValueError("explicit work phase contract must be a bool")
        self._explicit_work_phase = (require_explicit_phase or self._linear_plan is not None or
                                     getattr(type(model_runtime), "requires_explicit_phase", False) is True)
        self._prefill_streak = 0
        self.queued = deque()
        self.active = deque()
        self.requests = {}
        self.recent = deque(maxlen=64)
        self._lock = threading.RLock()
        self.closed = False
        self.shutdown_state = "open"
        self._runtime_close_error = None
        self._remote_release_error = None
        self._cancelling = {}

    def _execution_identity(self):
        """Retain the actual objects and method implementations, independent of provider labels."""
        executor = self.executor
        backend = getattr(self.kv_runtime, "attention_backend", None)
        dispatcher = getattr(self.kv_runtime, "dispatcher", None)
        prefill = (dispatcher.registry.get(dispatcher.prefill_provider_name).attention_backend
                   if dispatcher is not None else None)
        return (executor, type(executor), self.model_runtime, self.kv_runtime,
                getattr_static(executor, "dense_compute_mode", None),
                getattr_static(executor, "requestwise_linear", None),
                type(self._schedule), self._schedule.capability,
                getattr_static(executor, "__call__", None), getattr_static(executor, "begin", None),
                getattr_static(executor, "_attention_output", None), getattr(type(executor), "finish", None),
                getattr(type(self.model_runtime), "run", None), getattr_static(self.model_runtime, "run_batch_work_item", None),
                dispatcher, backend, type(backend), getattr_static(backend, "decode", None),
                getattr_static(backend, "prepare_decode", None), getattr_static(backend, "_execute", None),
                prefill, getattr_static(prefill, "prefill", None), getattr_static(prefill, "prepare_budgeted_dense", None))

    def _check_execution(self, requests=()):
        if any(old is not live for old, live in zip(self._bound_execution, self._execution_identity(), strict=True)):
            raise ValueError("scheduled executor, runtime or backend implementation changed")
        # Reservation pressure may lower admission capacity without replacing
        # the execution capability. Never admit beyond its original ceiling.
        if self._schedule is not self._bound_schedule:
            original = self._bound_schedule.total_reservation_pages
            current = self._schedule.total_reservation_pages
            if (self._bound_schedule.control_limits != self._schedule.control_limits
                    or (current is not None and (type(current) is not int or current < 0))
                    or (original is not None and (current is None or current > original))):
                raise ValueError("scheduled reservation or execution limits changed")
        cap = getattr(self.executor, "top_k", None)
        if type(cap) is not int or cap != self._executor_top_k:
            raise ValueError("executor top_k capacity changed after scheduling")
        if requests:
            vocab = getattr(getattr(self.executor, "config", None), "vocab_size", None)
            finish = getattr_static(self.executor, "finish", None)
            for item in requests:
                k, bound_vocab, bound_finish = item._sampling_binding
                if (type(vocab) is not type(bound_vocab) or vocab != bound_vocab
                        or type(item.sampling.top_k) is not int or item.sampling.top_k != k):
                    raise ValueError("request top_k or executor sampling capacity changed after submission")
                if finish is not bound_finish:
                    raise ValueError("executor finish implementation changed after submission")

    def _check_schedule_limits(self):
        if getattr(self.model_runtime, "backend_phase_plan", None) is not self._linear_plan:
            raise ValueError("Linear phase plan changed after scheduler admission")
        if self._hybrid is not None:
            self._hybrid.check_contract()
        # Preserve legacy controls; strict schedules cannot be modified after
        # their validated runtime was bound to the queue.
        if (self._hybrid is not None or self._schedule.capability.phase_separated) and self._schedule.control_limits != (
                self.max_queued, self.max_active, self.max_batch_size, self.prefill_chunk_tokens,
                self.max_context_tokens, self.max_work_item_tokens, self.max_work_item_requests):
            raise ValueError("strict batch scheduling limits changed after validation")

    def submit(self, request_id, prompt_tokens, sampling=None, eos_token_ids=(), seed=0, *, forced_ids=None):
        with self._lock:
            if self.shutdown_state != "open":
                raise RuntimeError("batch scheduler is closed")
            self._check_schedule_limits()
            self._check_execution()
            request_id = host_index(request_id, "request_id")
            # Exact Python integers need no conversion. A tuple built from a
            # generator has no final size hint: for repeated ragged prompts,
            # those resized tuples can fill CPython's small-tuple freelists.
            prompt = tuple(prompt_tokens) if type(prompt_tokens) is list or type(prompt_tokens) is tuple else None
            if prompt is None or not all(type(token) is int for token in prompt):
                # Keep coercion order/iterator semantics for subclasses,
                # booleans, numeric strings, and objects implementing __int__.
                prompt = None
                prompt = tuple(int(token) for token in prompt_tokens)
            config = _SubmittedSampling.for_executor(
                self.executor, **(sampling.as_dict() if sampling is not None else {}))
            if not prompt:
                raise ValueError("batch prompt must not be empty")
            capability = self._schedule.capability
            if capability.phase_separated and capability.prefill_mode != RAGGED_CHUNKS and len(prompt) > capability.full_prefill_tokens:
                raise ValueError(capability.prompt_limit_error or "batch request exceeds model context length")
            model_config = getattr(self.executor, "config", None)
            vocab_size = getattr(model_config, "vocab_size", None)
            if vocab_size is not None and any(
                token < 0 or token >= vocab_size for token in prompt
            ):
                raise ValueError("batch prompt token is outside model vocabulary")
            context_limit = getattr(model_config, "max_position_embeddings", None)
            profile_limit = getattr(self.executor, "max_context_tokens", None)
            if profile_limit is not None:
                context_limit = min(profile_limit, context_limit or profile_limit)
            if self.max_context_tokens is not None:
                context_limit = min(self.max_context_tokens, context_limit or self.max_context_tokens)
            if context_limit is not None and len(prompt) + config.max_new_tokens > context_limit:
                raise ValueError("batch request exceeds model context length")
            eos = validated_stop_ids(eos_token_ids, vocab_size)
            if forced_ids is not None:
                if (self._window is None or eos or type(forced_ids) not in (list, tuple)
                        or len(forced_ids) != config.max_new_tokens - 1
                        or any(type(t) is not int or not 0 <= t < vocab_size for t in forced_ids)):
                    raise ValueError("fixed PP trajectory requires one valid input per Decode and no EOS")
                forced_ids = tuple(forced_ids)
            cap = self.executor.top_k
            if config.min_new_tokens and len(eos) >= min(cap, vocab_size or cap):
                raise ValueError("executor top_k needs at least one non-EOS candidate")
            if len(self.queued) >= self.max_queued:
                raise BatchAdmissionQueueFull("batch admission queue is full")
            if request_id in self.requests:
                raise ValueError("duplicate batch request ID")
            if self._hybrid_permit is not None:
                self._hybrid_permit.check(context=len(prompt)+config.max_new_tokens,
                                          prefill=len(prompt), widths=(1,))
            if self._hybrid is not None:
                if not self._hybrid.coordinator.can_fit(len(prompt) + config.max_new_tokens, total=True):
                    raise ValueError("request exceeds total hybrid state budget")
            else:
                pool = self.kv_runtime.page_pool
                capacity = pool.page_count - pool.reserved_free_pages
                if self._schedule.total_reservation_pages is not None:
                    capacity = min(capacity, self._schedule.total_reservation_pages)
                if pages_for_tokens(len(prompt) + config.max_new_tokens, self.kv_runtime.page_size) > capacity:
                    raise ValueError("request exceeds total KV page budget")
            generator = torch.Generator(device=self.model_runtime.device).manual_seed(int(seed))
            # Diagnostic projection hooks are installed before submit. They
            # must remain the same for the entire queued and active lifetime.
            request = BatchRequest(
                request_id, prompt, config,
                eos, generator, (config.top_k, vocab_size, getattr_static(self.executor, "finish", None)),
                forced_ids=forced_ids,
            )
            self.requests[request_id] = request
            self.queued.append(request)
            return request

    def next_single_request_id(self):
        """Read-only demand selector for an explicitly single-request consumer."""
        with self._lock:
            if self.max_active != 1 or self.max_batch_size != 1:
                raise RuntimeError("consumer demand requires a single-request scheduler")
            head = self.active or self.queued
            return head[0].request_id if head else None

    def _validate_consumer_demand(self, eligible):
        # A full-singleton plan already validated width one and exactly
        # declared all legal Decode widths. No new width or mixed phase is
        # available merely because a stream granted a credit.
        if ((not self._schedule.capability.phase_separated and self._window is None)
                or type(eligible) is not frozenset):
            raise ValueError("consumer demand requires a validated phase-separated batch schedule")
        # Equality of dictionary/set keys alone would let a flag or float
        # grant work to an unrelated integer owner.
        for request_id in eligible:
            host_index(request_id, "request_id")

    def _demanded_head(self, eligible):
        return next((item for item in self.queued if item.request_id in eligible), None)

    def _admission_decision(self, head):
        if self._hybrid is not None:
            from .state_resources import ResourceAdmission
            return ResourceAdmission(self._hybrid.coordinator.can_fit(head.capacity_tokens))
        pool = self.kv_runtime.page_pool
        unallocated = sum(
            pages_for_tokens(item.capacity_tokens, self.kv_runtime.page_size)
            - len(item.state.block_table.handles)
            for item in (*self.active, *self._cancelling.values())
        )
        reserved = pool.reserved_free_pages + unallocated
        free = pool.free_pages
        if self._schedule.total_reservation_pages is not None:
            # Include cancelling and externally retained owners, not just
            # the requests that happen to be scheduled in this tick.
            with self.kv_runtime._lock:
                outstanding = sum(pages_for_tokens(st.block_table.max_length, self.kv_runtime.page_size)
                                  for st in self.kv_runtime.request_table.values())
            free = min(free, reserved + self._schedule.total_reservation_pages - outstanding)
        return decide_admission(head.capacity_tokens, self.kv_runtime.page_size, free, reserved)

    def has_consumer_work(self, eligible):
        """Read-only snapshot; `step` repeats checks under the scheduler lock."""
        with self._lock:
            self._validate_consumer_demand(eligible)
            self._check_schedule_limits()
            if self._window is not None and self.shutdown_state == "open" and self._cancelling:
                return True
            if self.shutdown_state != "open" or not eligible:
                return False
            if any(item.request_id in eligible for item in self.active):
                return True
            head = self._demanded_head(eligible)
            return (head is not None and len(self.active) + len(self._cancelling) < self.max_active
                    and self._admission_decision(head).admitted)

    def admit(self, *, consumer_demand=None):
        with self._lock:
            if self.shutdown_state != "open":
                raise RuntimeError("batch scheduler is closed")
            if self.queued or self.active:
                pending = (*self.active, *self.queued)
                try:
                    self._check_execution(pending)
                except BaseException as error:
                    self._cancel_failed(pending, error)
                    raise
            self._check_schedule_limits()
            admitted = []
            if consumer_demand is not None:
                self._validate_consumer_demand(consumer_demand)
            while self.queued and len(self.active) + len(self._cancelling) < self.max_active:
                head = (self.queued[0] if consumer_demand is None
                        else self._demanded_head(consumer_demand))
                if head is None or not self._admission_decision(head).admitted:
                    break
                if self._hybrid_permit is not None:
                    self._hybrid_permit.check(context=head.capacity_tokens, prefill=len(head.prompt), widths=(1,))
                state_runtime = self._state_owner
                state = state_runtime.create_request(
                    head.capacity_tokens, request_id=head.request_id
                )
                remote_admit = getattr(self.model_runtime, "admit_request", None)
                if remote_admit is not None:
                    try:
                        if self._window is not None:
                            head.remote_admission_receipt = remote_admit(head.request_id, head.capacity_tokens,
                                                                         prompt_length=len(head.prompt))
                        else:
                            head.remote_admission_receipt=remote_admit(head.request_id, head.capacity_tokens)
                    except BaseException:
                        state_runtime.release(state)
                        raise
                head.state = state
                head.status = "active"
                if consumer_demand is None:
                    self.queued.popleft()
                else:
                    self.queued.remove(head)
                self.active.append(head)
                admitted.append(head.request_id)
            return admitted

    def cancel(self, request_id):
        with self._lock:
            request = self.requests[host_index(request_id, "request_id")]
            if request.status == "queued":
                self.queued.remove(request)
                request.status = "cancelled"
                return request
            if request.status == "active":
                self.active.remove(request)
                request.status = "cancelling"
                self._cancelling[request.request_id] = request
            if request.status != "cancelling":
                return request
            if request.cleanup_uncertain is not None:
                raise RuntimeError("request cleanup outcome is unproven: " + request.cleanup_uncertain)

            if self._window is not None:
                # The compute owner drains outstanding transfers outside the queue lock.
                # No ID or page is reusable while any rank still owns this lease.
                return request
            if self._hybrid is not None:
                try:
                    self._hybrid.verify_request(request.state, request.request_id)
                except BaseException as error:
                    request.cleanup_uncertain = str(error)
                    self.shutdown_state = "close_failed"
                    raise
            remote_release = getattr(self._model_owner, "release_request", None)
            if (remote_release is not None and not request.remote_released
                    and self._remote_release_error is not None):
                raise RuntimeError("remote release channel is unproven: " + self._remote_release_error)

            # Nothing is released while completion of prior device work is unknown.
            # A failed quiesce has not submitted either release and can be retried.
            state_runtime = self._state_owner
            try:
                state_runtime.quiesce()
            except BaseException as error:
                if self._hybrid is not None and self._hybrid.coordinator.snapshot()["quarantined"]:
                    request.cleanup_uncertain = str(error)
                    self.shutdown_state = "close_failed"
                raise
            if remote_release is not None and not request.remote_released:
                try:
                    if getattr(self._model_owner,"requires_remote_admission_receipt",False):
                        remote_release(request.request_id,receipt=request.remote_admission_receipt)
                    else:
                        remote_release(request.request_id)
                except BaseException as error:
                    # Sending another release after an uncertain ACK can repeat a
                    # committed operation. The transport lacks a retry receipt.
                    request.cleanup_uncertain = str(error)
                    self._remote_release_error = str(error)
                    if self.shutdown_state == "open":
                        self.shutdown_state = "close_failed"
                    raise
                request.remote_released = True
            try:
                state_runtime.release(request.state)
            except BaseException as error:
                # A partial local release is not known to be restartable.
                request.cleanup_uncertain = str(error)
                if self.shutdown_state == "open":
                    self.shutdown_state = "close_failed"
                raise
            request.status = "cancelled"
            self._cancelling.pop(request.request_id)
            return request

    def completion_won(self, request_id):
        """Consult the same lock used to commit a terminal PP token."""
        with self._lock:
            request_id = host_index(request_id, "request_id")
            request = self.requests.get(request_id)
            return bool(request is not None and (request.status == "finished" or
                        self._window is not None and request_id in self._finishing))

    def can_retry_cancel(self, request_id):
        """True only before an incomplete release with an uncertain outcome."""
        with self._lock:
            request = self._cancelling.get(host_index(request_id, "request_id"))
            return (request is not None and request.cleanup_uncertain is None
                    and self._remote_release_error is None)

    def retire(self, request_id):
        """Forget a terminal request after its consumer has read done/error."""
        with self._lock:
            request = self.requests[host_index(request_id, "request_id")]
            if self._window is not None and request.status == "cancelling":
                self._retiring.add(request.request_id)
                return request.status
            if request.status not in {"finished", "cancelled"}:
                raise RuntimeError("cannot retire an active batch request")
            del self.requests[request.request_id]
            self.recent.append((request.request_id, request.status))
            object.__setattr__(request, "prompt", ())
            request.generated.clear()
            request.state = None
            request._generator = None
            request.pending_token = None
            return request.status

    def close(self):
        """Release queued and active requests before closing the model runtime."""
        if self._window is not None:
            return self._close_window()
        with self._lock:
            if self.closed:
                return
            if self.shutdown_state == "closing":
                raise RuntimeError("batch shutdown is already in progress")
            self.shutdown_state = "closing"
            errors = []
            for request in tuple(self.requests.values()):
                if request.status in {"queued", "active", "cancelling"}:
                    try:
                        self.cancel(request.request_id)
                    except BaseException as error:
                        errors.append(error)
            # Do not close a runtime that still owns a live or unproven request.
            if not errors:
                closer = getattr(self._model_owner, "close", None)
                if self._runtime_close_error is not None:
                    errors.append(RuntimeError("runtime close outcome is unproven: " + self._runtime_close_error))
                elif closer is not None:
                    try:
                        closer()
                    except BaseException as error:
                        self._runtime_close_error = str(error)
                        errors.append(error)
            if errors:
                self.shutdown_state = "close_failed"
                error = RuntimeError("batch shutdown failed")
                error.kv_cleanup_errors = tuple(errors)
                raise error from errors[0]
            self.closed = True
            self.shutdown_state = "closed"

    def _cancel_failed(self, chosen, error):
        for item in chosen:
            if item.status not in ("active", "queued"):
                continue
            try:
                self.cancel(item.request_id)
            except BaseException as cleanup_error:
                errors = tuple(getattr(error, "kv_cleanup_errors", ()))
                error.kv_cleanup_errors = errors + (cleanup_error,)

    def _choose(self, active):
        """Select one physical work item and rotate exactly the winning owners."""
        count = min(self.max_batch_size, len(active))
        if self.max_work_item_requests is not None:
            count = min(count, self.max_work_item_requests)
        if self.max_work_item_tokens is not None:
            count = min(count, self.max_work_item_tokens)
        needs_prefill = tuple(item.prefill_cursor < len(item.prompt) for item in active)
        if self._explicit_work_phase and not self._schedule.capability.phase_separated:
            # Keep the round-robin head; rotate only winners so neither phase starves.
            same = tuple(i for i, needed in enumerate(needs_prefill) if needed == needs_prefill[0])
            width = min(count, len(same))
            if not needs_prefill[0] and self._linear_plan is not None:
                width = max(w for w in self._linear_plan.decode_widths if w <= width)
            chosen_indices = same[:width]
        else:
            chosen_indices, self._prefill_streak = self._schedule.capability.choose(
                needs_prefill, count, self._prefill_streak,
            )
        chosen = [active[index] for index in chosen_indices]
        if self._hybrid_permit is not None and chosen:
            self._hybrid_permit.check(context=max(r.capacity_tokens for r in chosen),
                                      prefill=max(len(r.prompt) for r in chosen), widths=(len(chosen),))
        for item in chosen:
            self.active.remove(item)
            self.active.append(item)
        tokens = []
        positions = []
        remaining = self.max_work_item_tokens
        slices = None
        if self._schedule.capability.prefill_mode == RAGGED_CHUNKS and needs_prefill[chosen_indices[0]]:
            slices = pack_prefill_chunks(
                tuple(i.prefill_cursor for i in chosen), tuple(len(i.prompt)-i.prefill_cursor for i in chosen),
                chunk=self.prefill_chunk_tokens, step_tokens=remaining,
                page_size=self._schedule.capability.page_size,
                writable_pages=self._schedule.capability.writable_pages_per_step)
        for index, item in enumerate(chosen):
            if item.prefill_cursor < len(item.prompt):
                start = item.prefill_cursor
                allowance = (self.prefill_chunk_tokens if remaining is None else
                             min(self.prefill_chunk_tokens,
                                 remaining - (len(chosen) - index - 1)))
                end = min(len(item.prompt), start + (slices[index] if slices is not None else allowance))
                tokens.append(item.prompt[start:end])
                positions.append(tuple(range(start, end)))
            else:
                tokens.append((item.pending_token,))
                positions.append((item.state.sequence_length,))
            if remaining is not None:
                remaining -= len(tokens[-1])
        return chosen, tokens, positions

    def _work_cache(self, chosen, tokens, positions):
        separated = self._explicit_work_phase or self._schedule.capability.phase_separated
        # Only the historical unseparated scheduler may mix row phases in one item.
        factory = RaggedBatchKVCache if separated else RaggedBatchKVCache.legacy
        cache = factory(self.kv_runtime, [item.state for item in chosen])
        if separated:
            intents = {item.prefill_cursor < len(item.prompt) for item in chosen}
            if len(intents) != 1:
                raise ValueError("mixed phase selected for separated execution")
            meta = WorkItemMeta.capture("prefill" if intents.pop() else "decode", cache.states,
                                        tuple(map(len, tokens)), positions)
            cache.work_item_meta = meta
            if meta.phase == "prefill":
                cache.prompt_lengths = tuple(len(r.prompt) for r in chosen)
            routes = self._schedule.capability.phase_routes
            cache.batch_execution = self._schedule.capability.execution
            cache.use_sdpa_projection = self._schedule.capability.compact_output
            if cache.batch_execution is not None:
                if self.kv_runtime.attention_backend.name != routes[1][1]:
                    raise ValueError("scheduled output backend changed during execution")
                cache.batch_execution.operator_shape(meta.phase, meta.width)
            if cache.use_sdpa_projection:
                # All tokens still update KV. Only completed prompts and
                # Decode owners have a token to sample at this step.
                cache.output_request_indices = tuple(
                    i for i, item in enumerate(chosen)
                    if meta.phase == "decode" or
                    item.prefill_cursor + meta.query_lengths[i] == len(item.prompt)
                )
            if self._linear_plan is not None:
                self._linear_plan.check_item(
                    meta, bool(getattr(self.executor, "requestwise_linear", False)))
        return cache

    def _emit(self, chosen, tokens, outputs):
        emitted = {}
        try:
            self._check_execution(chosen)
            for item, submitted in zip(chosen, tokens):
                if item.prefill_cursor < len(item.prompt):
                    item.prefill_cursor += len(submitted)
                    if item.prefill_cursor < len(item.prompt):
                        emitted[item.request_id] = None
                        continue
                values, indices = outputs[item.request_id]
                banned = (item.eos_token_ids
                          if len(item.generated) < item.sampling.min_new_tokens else ())
                values, indices = item.sampling.candidates(values, indices, banned)
                token = int(select_next_token(
                    values.reshape(1, 1, -1), indices.reshape(1, 1, -1),
                    temperature=item.sampling.temperature,
                    top_p=item.sampling.top_p, min_p=item.sampling.min_p,
                    repetition_penalty=item.sampling.repetition_penalty,
                    presence_penalty=item.sampling.presence_penalty,
                    frequency_penalty=item.sampling.frequency_penalty,
                    token_history=item.prompt + (tuple(item.generated) if item.forced_ids is None
                                                 else item.forced_ids[:len(item.generated)]),
                    repetition_window=item.sampling.repetition_window,
                    generator=item._generator,
                ).item())
                item.generated.append(token)
                item.pending_token = (token if item.forced_ids is None or
                                      len(item.generated) > len(item.forced_ids) else
                                      item.forced_ids[len(item.generated) - 1])
                emitted[item.request_id] = token
                if token in item.eos_token_ids or len(item.generated) >= item.sampling.max_new_tokens:
                    self.cancel(item.request_id)
                    if self._window is None:
                        item.status = "finished"
                    else:
                        self._finishing.add(item.request_id)
                        item.pending_token = None
        except BaseException as error:
            self._cancel_failed(chosen, error)
            raise
        return emitted

    def step(self, *, consumer_demand=None):
        if self._window is not None:
            # Reject invalid caller input before entering the window's
            # transport and quarantine boundary.
            if consumer_demand is not None:
                self._validate_consumer_demand(consumer_demand)
            return self._window_step(consumer_demand)
        with self._lock:
            if self.shutdown_state != "open":
                raise RuntimeError("batch scheduler is closed")
            if consumer_demand is None:
                self.admit()
                active = tuple(self.active)
            else:
                self.admit(consumer_demand=consumer_demand)
                active = tuple(item for item in self.active if item.request_id in consumer_demand)
            if not active:
                return {}
            chosen, tokens, positions = self._choose(active)
            executor = self.executor
            old_cache = executor.kv_cache if self._hybrid is None else None
            try:
                if self._hybrid is None:
                    cache = self._work_cache(chosen, tokens, positions)
                    executor.kv_cache = cache
                precision = getattr(self, "precision_policy", None)
                if precision is not None:
                    precision(cache.work_item_meta)
                distributed_work = getattr(self.model_runtime, "run_batch_work_item", None)
                if self._hybrid is not None:
                    group_runner=getattr(self._hybrid,"run_group_work_item",None)
                    if group_runner is None:
                        outputs=self._hybrid.run_hybrid_work_item(chosen,tokens,positions)
                    else:
                        intents={item.prefill_cursor < len(item.prompt) for item in chosen}
                        if len(intents)!=1 or not self._schedule.capability.phase_separated:
                            raise ValueError("group hybrid execution needs an explicit homogeneous work item")
                        meta=WorkItemMeta.capture("prefill" if intents.pop() else "decode",
                              tuple(item.state for item in chosen),tuple(map(len,tokens)),positions)
                        outputs=group_runner(meta,chosen,tokens,positions)
                elif distributed_work is None:
                    outputs = run_batch_work_item(
                        executor, self.model_runtime,
                        [item.request_id for item in chosen], tokens, positions,
                    )
                else:
                    outputs = distributed_work(
                        executor, [item.request_id for item in chosen],
                        tokens, positions,
                    )
            except BaseException as error:
                self._cancel_failed(chosen, error)
                raise
            finally:
                if self._hybrid is None:
                    executor.kv_cache = old_cache
            return self._emit(chosen, tokens, outputs)

    def drain_cancellations(self):
        """Release cancelled generation leases between CLI admission rounds."""
        if self._window is None or self.shutdown_state != "open" or not self._driving.acquire(blocking=False):
            raise RuntimeError("PP cancellation needs an idle scheduler")
        try:
            self._window.flush_admissions()
            self._drain_window_releases()
        except BaseException as error:
            self.shutdown_state = "close_failed"
            self._window.quarantine(error)
            raise
        finally:
            self._driving.release()

    def _drain_window_releases(self):
        # Called only by the current driver, at a proven boundary. Concurrent
        # cancels can add to this set, but cannot free or replace these owners.
        with self._lock:
            retired = tuple(self._cancelling.values())
        if not retired:
            return
        window = self._window
        window.release_all(tuple(item.remote_admission_receipt for item in retired))
        self.kv_runtime.quiesce(timeout_seconds=window.timeout_seconds)
        for item in retired:
            self.kv_runtime.release(item.state)
            with self._lock:
                rid = item.request_id
                if self._cancelling.pop(rid) is not item:
                    raise RuntimeError("changed owner during PP drain")
                item.remote_released = True
                item.status = "finished" if rid in self._finishing else "cancelled"
                self._finishing.discard(rid)
                window.terminal(item)
                if rid in self._retiring:
                    self._retiring.remove(rid)
                    self.retire(rid)

    def _window_step(self, consumer_demand):
        """One bounded window. Only independent requests can occupy separate slots."""
        if not self._driving.acquire(blocking=False):
            raise RuntimeError("PP scheduler already has a compute owner")
        try:
            window = self._window
            if self.shutdown_state != "open":
                raise RuntimeError("batch scheduler is closed")
            window.verify_binding(self.kv_runtime, self.executor)
            window.flush_admissions()
            self._drain_window_releases()
            work = []
            with self._lock:
                self.admit(consumer_demand=consumer_demand)
                claimed = set()
                for _ in range(window.max_inflight):
                    active = tuple(item for item in self.active
                                   if item.request_id not in claimed
                                   and (consumer_demand is None or item.request_id in consumer_demand))
                    if not active:
                        break
                    if window.cohort_sizes:
                        active=window.cohort(active,len(work))
                    chosen, tokens, positions = self._choose(active)
                    if window.cohort_sizes and tuple(chosen)!=active:
                        raise ValueError("fixed-load work cannot split a microbatch across phases")
                    cache = self._work_cache(chosen, tokens, positions)
                    claimed.update(item.request_id for item in chosen)
                    work.append((chosen, tokens, positions, cache))
            window.flush_admissions()
            if work:
                window.begin_step()
                for chosen, tokens, positions, cache in work:
                    window.submit(cache, tokens, positions)
                # The driver is the only mutator of KV. No queue or stream lock
                # is held across I/O, computation, injected stalls or fence waits.
                results = window.collect()
                if len(results) != len(work):
                    raise RuntimeError("incomplete PP completion set")
            else:
                results = ()
            emitted = {}
            with self._lock:
                for (chosen, tokens, _, cache), (ticket, outputs) in zip(work, results, strict=True):
                    if ticket.ids != cache.work_item_meta.request_ids:
                        raise RuntimeError("PP completion does not own this work item")
                    if any(self.requests.get(r.request_id) is not r for r in chosen):
                        raise RuntimeError("PP owner changed before commit")
                    # Resolve cancellation and sampling under the same lock.
                    live = [(r, t) for r, t in zip(chosen, tokens) if r.status == "active"]
                    values = (self._emit([r for r, _ in live], [t for _, t in live], outputs)
                              if live else {})
                    window.committed(ticket, values, chosen)
                    emitted.update(values)
            self._drain_window_releases()
            return emitted
        except BaseException as error:
            with self._lock:
                self.shutdown_state = "close_failed"
                self._window.quarantine(error)
            raise
        finally:
            self._driving.release()

    def _close_window(self):
        if not self._driving.acquire(timeout=self._window.timeout_seconds):
            raise TimeoutError("PP compute owner has not drained")
        try:
            with self._lock:
                if self.closed:
                    return
                if self.shutdown_state != "open":
                    raise RuntimeError("uncertain PP completion requires process group teardown")
                self.shutdown_state = "closing"
                for rid in tuple(self.requests):
                    self.cancel(rid)
            self._window.flush_admissions()
            self._drain_window_releases()
            self._window.close()
            with self._lock:
                self.closed = True
                self.shutdown_state = "closed"
        except BaseException as error:
            self.shutdown_state = "close_failed"
            self._window.quarantine(error)
            raise
        finally:
            self._driving.release()
