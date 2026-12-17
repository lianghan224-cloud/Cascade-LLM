"""Bounded single-device request queue over packed paged KV work items."""

from collections import deque
from dataclasses import dataclass, field
import threading

import torch

from .batch_generation import run_batch_work_item
from .chat import SamplingConfig, select_next_token
from .kv.allocator import decide_admission, pages_for_tokens
from .kv.ragged_api import RaggedBatchKVCache


class BatchAdmissionQueueFull(RuntimeError):
    """Admission was refused before creating a request or reserving KV."""


@dataclass
class BatchRequest:
    request_id: int
    prompt: tuple
    sampling: SamplingConfig
    eos_token_ids: frozenset
    generator: torch.Generator
    state: object = None
    prefill_cursor: int = 0
    pending_token: int | None = None
    generated: list = field(default_factory=list)
    status: str = "queued"

    @property
    def capacity_tokens(self):
        return len(self.prompt) + self.sampling.max_new_tokens


class ContinuousBatchScheduler:
    """Fair round-robin batch steps with full-context page reservations."""

    def __init__(self, kv_runtime, executor, model_runtime, *, max_queued=32,
                 max_active=8, prefill_chunk_tokens=128, max_batch_size=8, max_context_tokens=None):
        self.kv_runtime = kv_runtime
        self.executor = executor
        self.model_runtime = model_runtime
        self.max_queued = int(max_queued)
        self.max_active = int(max_active)
        self.prefill_chunk_tokens = int(prefill_chunk_tokens)
        self.max_batch_size = int(max_batch_size)
        if max_context_tokens is not None and (type(max_context_tokens) is not int or max_context_tokens < 2):
            raise ValueError("max_context_tokens must be an integer >= 2")
        self.max_context_tokens = max_context_tokens
        self.max_work_item_tokens = getattr(model_runtime, "max_work_item_tokens", None)
        self.max_work_item_requests = getattr(model_runtime, "max_work_item_requests", None)
        if min(self.max_queued, self.max_active, self.prefill_chunk_tokens, self.max_batch_size) < 1:
            raise ValueError("batch queue limits must be positive")
        if ((self.max_work_item_tokens is not None and self.max_work_item_tokens < 1)
                or (self.max_work_item_requests is not None and self.max_work_item_requests < 1)):
            raise ValueError("model work item cannot fit one token and request")
        if kv_runtime.active_tier_enabled or kv_runtime.selection.name != "dense":
            raise ValueError("continuous batching currently requires dense GPU KV")
        self.queued = deque()
        self.active = deque()
        self.requests = {}
        self.recent = deque(maxlen=64)
        self._lock = threading.RLock()
        self.closed = False

    def submit(self, request_id, prompt_tokens, sampling=None, eos_token_ids=(), seed=0):
        with self._lock:
            if self.closed:
                raise RuntimeError("batch scheduler is closed")
            request_id = int(request_id)
            prompt = tuple(int(token) for token in prompt_tokens)
            config = SamplingConfig(**(sampling or SamplingConfig()).as_dict()).validate()
            pool = self.kv_runtime.page_pool
            if not prompt:
                raise ValueError("batch prompt must not be empty")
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
            eos = frozenset(int(token) for token in eos_token_ids)
            if any(t < 0 or (vocab_size is not None and t >= vocab_size) for t in eos):
                raise ValueError("end token is outside model vocabulary")
            if config.min_new_tokens and len(eos) >= self.executor.top_k:
                raise ValueError("executor top_k needs at least one non-EOS candidate")
            if len(self.queued) >= self.max_queued:
                raise BatchAdmissionQueueFull("batch admission queue is full")
            if request_id in self.requests:
                raise ValueError("duplicate batch request ID")
            if pages_for_tokens(len(prompt) + config.max_new_tokens, self.kv_runtime.page_size) > pool.page_count - pool.reserved_free_pages:
                raise ValueError("request exceeds total KV page budget")
            if config.top_k > self.executor.top_k:
                raise ValueError("request top_k exceeds executor top_k")
            generator = torch.Generator(device=self.model_runtime.device).manual_seed(int(seed))
            request = BatchRequest(
                request_id, prompt, config,
                eos, generator,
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

    def admit(self):
        with self._lock:
            if self.closed:
                raise RuntimeError("batch scheduler is closed")
            admitted = []
            pool = self.kv_runtime.page_pool
            while self.queued and len(self.active) < self.max_active:
                unallocated = sum(
                    pages_for_tokens(item.capacity_tokens, self.kv_runtime.page_size)
                    - len(item.state.block_table.handles)
                    for item in self.active
                )
                head = self.queued[0]
                decision = decide_admission(
                    head.capacity_tokens, self.kv_runtime.page_size, pool.free_pages,
                    pool.reserved_free_pages + unallocated,
                )
                if not decision.admitted:
                    break
                state = self.kv_runtime.create_request(
                    head.capacity_tokens, request_id=head.request_id
                )
                remote_admit = getattr(self.model_runtime, "admit_request", None)
                if remote_admit is not None:
                    try:
                        remote_admit(head.request_id, head.capacity_tokens)
                    except BaseException:
                        self.kv_runtime.release(state)
                        raise
                head.state = state
                head.status = "active"
                self.queued.popleft()
                self.active.append(head)
                admitted.append(head.request_id)
            return admitted

    def cancel(self, request_id):
        with self._lock:
            request = self.requests[int(request_id)]
            if request.status == "queued":
                self.queued.remove(request)
            elif request.status == "active":
                remote_release = getattr(self.model_runtime, "release_request", None)
                remote_error = None
                if remote_release is not None:
                    try:
                        remote_release(request.request_id)
                    except BaseException as error:
                        remote_error = error
                self.kv_runtime.quiesce()
                self.kv_runtime.release(request.state)
                self.active.remove(request)
                request.status = "cancelled"
                if remote_error is not None:
                    raise remote_error
            else:
                return request
            request.status = "cancelled"
            return request

    def retire(self, request_id):
        """Forget a terminal request after its consumer has read done/error."""
        with self._lock:
            request = self.requests[int(request_id)]
            if request.status not in {"finished", "cancelled"}:
                raise RuntimeError("cannot retire an active batch request")
            del self.requests[request.request_id]
            self.recent.append((request.request_id, request.status))
            request.prompt = ()
            request.generated.clear()
            request.state = None
            request.generator = None
            request.pending_token = None
            return request.status

    def close(self):
        """Release queued and active requests before closing the model runtime."""
        with self._lock:
            if self.closed:
                return
            self.closed = True
            errors = []
            for request in tuple(self.requests.values()):
                if request.status in {"queued", "active"}:
                    try:
                        self.cancel(request.request_id)
                    except BaseException as error:
                        errors.append(error)
            closer = getattr(self.model_runtime, "close", None)
            if closer is not None:
                try:
                    closer()
                except BaseException as error:
                    errors.append(error)
            if errors:
                raise RuntimeError("batch shutdown failed") from errors[0]

    def _cancel_failed(self, chosen, error):
        for item in chosen:
            if item.status != "active":
                continue
            try:
                self.cancel(item.request_id)
            except BaseException as cleanup_error:
                errors = tuple(getattr(error, "kv_cleanup_errors", ()))
                error.kv_cleanup_errors = errors + (cleanup_error,)

    def step(self):
        with self._lock:
            if self.closed:
                raise RuntimeError("batch scheduler is closed")
            self.admit()
            if not self.active:
                return {}
            count = min(self.max_batch_size, len(self.active))
            if self.max_work_item_requests is not None:
                count = min(count, self.max_work_item_requests)
            if self.max_work_item_tokens is not None:
                count = min(count, self.max_work_item_tokens)
            chosen = [self.active[index] for index in range(count)]
            self.active.rotate(-count)
            tokens = []
            positions = []
            remaining = self.max_work_item_tokens
            for index, item in enumerate(chosen):
                if item.prefill_cursor < len(item.prompt):
                    start = item.prefill_cursor
                    allowance = (self.prefill_chunk_tokens if remaining is None else
                                 min(self.prefill_chunk_tokens,
                                     remaining - (len(chosen) - index - 1)))
                    end = min(len(item.prompt), start + allowance)
                    tokens.append(item.prompt[start:end])
                    positions.append(tuple(range(start, end)))
                else:
                    tokens.append((item.pending_token,))
                    positions.append((item.state.sequence_length,))
                if remaining is not None:
                    remaining -= len(tokens[-1])
            cache = RaggedBatchKVCache(self.kv_runtime, [item.state for item in chosen])
            old_cache = self.executor.kv_cache
            self.executor.kv_cache = cache
            try:
                distributed_work = getattr(self.model_runtime, "run_batch_work_item", None)
                if distributed_work is None:
                    outputs = run_batch_work_item(
                        self.executor, self.model_runtime,
                        [item.request_id for item in chosen], tokens, positions,
                    )
                else:
                    outputs = distributed_work(
                        self.executor, [item.request_id for item in chosen],
                        tokens, positions,
                    )
            except BaseException as error:
                self._cancel_failed(chosen, error)
                raise
            finally:
                self.executor.kv_cache = old_cache
            emitted = {}
            try:
                for item, submitted in zip(chosen, tokens):
                    if item.prefill_cursor < len(item.prompt):
                        item.prefill_cursor += len(submitted)
                        if item.prefill_cursor < len(item.prompt):
                            emitted[item.request_id] = None
                            continue
                    values, indices = outputs[item.request_id]
                    if len(item.generated) < item.sampling.min_new_tokens and item.eos_token_ids:
                        # Exclude disallowed stop tokens before truncation, so
                        # greedy top_k=1 can select the next legal candidate.
                        allowed = torch.ones_like(indices, dtype=torch.bool)
                        for stop in item.eos_token_ids:
                            allowed &= indices != stop
                        values, indices = values[allowed], indices[allowed]
                    values = values[..., : item.sampling.top_k]
                    indices = indices[..., : item.sampling.top_k]
                    token = int(select_next_token(
                        values.reshape(1, 1, -1), indices.reshape(1, 1, -1),
                        temperature=item.sampling.temperature,
                        top_p=item.sampling.top_p, min_p=item.sampling.min_p,
                        repetition_penalty=item.sampling.repetition_penalty,
                        presence_penalty=item.sampling.presence_penalty,
                        frequency_penalty=item.sampling.frequency_penalty,
                        token_history=item.prompt + tuple(item.generated),
                        repetition_window=item.sampling.repetition_window,
                        generator=item.generator,
                    ).item())
                    item.generated.append(token)
                    item.pending_token = token
                    emitted[item.request_id] = token
                    if token in item.eos_token_ids or len(item.generated) >= item.sampling.max_new_tokens:
                        self.cancel(item.request_id)
                        item.status = "finished"
            except BaseException as error:
                self._cancel_failed(chosen, error)
                raise
            return emitted
