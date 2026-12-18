"""Immutable admission and selection data; no models, providers, CUDA, or I/O."""

from dataclasses import dataclass

CHUNKED_MIXED = "chunked_mixed"
FULL_SINGLETON = "full_singleton"


@dataclass(frozen=True)
class BatchScheduleCapability:
    """Declared scheduling constraints only, not an attention or numerical qualification."""

    prefill_mode: str = CHUNKED_MIXED
    decode_widths: tuple[int, ...] = ()
    full_prefill_tokens: int | None = None
    visible_tokens: int | None = None
    reservation_tokens: int | None = None
    max_consecutive_prefills: int = 0
    page_size: int | None = None
    min_usable_pages: int = 0
    phase_routes: tuple[tuple[str, str], ...] = ()
    prompt_limit_error: str | None = None

    def __post_init__(self):
        if type(self.prefill_mode) is not str:
            raise ValueError("batch prefill policy must be a string")
        if self.prefill_mode == CHUNKED_MIXED:
            if (self.decode_widths != () or self.phase_routes != ()
                    or self.max_consecutive_prefills != 0 or self.min_usable_pages != 0
                    or any(value is not None for value in (self.full_prefill_tokens, self.visible_tokens,
                                                           self.reservation_tokens, self.page_size,
                                                           self.prompt_limit_error))):
                raise ValueError("legacy mixed schedule cannot carry a partial strict declaration")
            return
        if self.prefill_mode != FULL_SINGLETON:
            raise ValueError("unknown batch prefill policy")
        widths = self.decode_widths
        if (type(widths) is not tuple or not widths or any(type(w) is not int or w < 1 for w in widths)
                or widths[0] != 1 or widths != tuple(sorted(set(widths)))):
            raise ValueError("decode widths must be unique increasing positive integers starting at 1")
        bounds = (self.full_prefill_tokens, self.visible_tokens, self.reservation_tokens,
                  self.max_consecutive_prefills, self.page_size)
        if (any(type(n) is not int or n < 1 for n in bounds)
                or not self.full_prefill_tokens <= self.visible_tokens <= self.reservation_tokens
                or self.reservation_tokens < 2 or type(self.min_usable_pages) is not int
                or self.min_usable_pages < 0):
            raise ValueError("invalid strict batch token/page/streak constraints")
        rows = self.phase_routes
        if (type(rows) is not tuple or len(rows) != 2 or any(
                type(row) is not tuple or len(row) != 2
                or any(type(value) is not str or not value for value in row) for row in rows)
                or tuple(row[0] for row in rows) != ("full_prefill", "decode")
                or rows[0][1] == rows[1][1]):
            raise ValueError("strict schedule needs explicit distinct full Prefill and Decode routes")
        if (self.prompt_limit_error is not None
                and (type(self.prompt_limit_error) is not str or not self.prompt_limit_error)):
            raise ValueError("invalid configured full-prefill rejection reason")
        # Zero is the legacy short policy: exact per-request reservation is
        # enforced by the allocator, without promising a simultaneously full pool.
        needed = widths[-1] * ((self.reservation_tokens + self.page_size - 1) // self.page_size)
        if self.min_usable_pages and self.min_usable_pages < needed:
            raise ValueError("declared page minimum cannot honor every maximum reservation")

    @property
    def phase_separated(self):
        return self.prefill_mode == FULL_SINGLETON

    def choose(self, needs_prefill, limit, prefill_streak):
        """Select by position; caller rotates winners and owns all execution."""
        if not self.phase_separated:
            return tuple(range(min(limit, len(needs_prefill)))), 0
        pending = next((index for index, needed in enumerate(needs_prefill) if needed), None)
        ready = tuple(index for index, needed in enumerate(needs_prefill) if not needed)
        if pending is not None and (not ready or prefill_streak < self.max_consecutive_prefills):
            return (pending,), prefill_streak + 1
        width = max((value for value in self.decode_widths if value <= min(limit, len(ready))), default=0)
        return ready[:width], 0


@dataclass(frozen=True)
class BatchSchedule:
    """Resolved admission/selection limits for one configured scheduler."""

    capability: BatchScheduleCapability
    max_queued: int
    max_active: int
    max_batch_size: int
    prefill_chunk_tokens: int
    max_context_tokens: int | None
    max_work_item_tokens: int | None
    max_work_item_requests: int | None

    @property
    def control_limits(self):
        return (self.max_queued, self.max_active, self.max_batch_size, self.prefill_chunk_tokens,
                self.max_context_tokens, self.max_work_item_tokens, self.max_work_item_requests)
