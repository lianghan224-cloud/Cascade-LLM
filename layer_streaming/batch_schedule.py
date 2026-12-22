"""Immutable admission and selection data; no models, providers, CUDA, or I/O."""

from dataclasses import dataclass

CHUNKED_MIXED = "chunked_mixed"
FULL_SINGLETON = "full_singleton"
RAGGED_CHUNKS = "ragged_chunks"


@dataclass(frozen=True)
class BatchScheduleCapability:
    """Declared scheduling constraints only, not an attention or numerical qualification."""

    prefill_mode: str = CHUNKED_MIXED
    decode_widths: tuple[int, ...] | range = ()
    full_prefill_tokens: int | None = None
    visible_tokens: int | None = None
    reservation_tokens: int | None = None
    max_consecutive_prefills: int = 0
    page_size: int | None = None
    min_usable_pages: int = 0
    phase_routes: tuple[tuple[str, str], ...] = ()
    prompt_limit_error: str | None = None

    # Hard limit on physical pages concurrently WRITTEN by selected rows. A
    # provider reserves its own migration/read wave before projecting this.
    writable_pages_per_step: int | None = None
    aggregate_prefill_tokens: int | None = None

    def __post_init__(self):
        if type(self.prefill_mode) is not str:
            raise ValueError("batch prefill policy must be a string")
        if self.aggregate_prefill_tokens is not None and (
                self.prefill_mode != RAGGED_CHUNKS or type(self.aggregate_prefill_tokens) is not int
                or self.aggregate_prefill_tokens < 1):
            raise ValueError("invalid aggregate Prefill token capability")
        if self.writable_pages_per_step is not None and (
                self.prefill_mode != RAGGED_CHUNKS or type(self.writable_pages_per_step) is not int
                or self.writable_pages_per_step < 1):
            raise ValueError("invalid writable page budget for phase-separated ragged chunks")
        if self.prefill_mode == CHUNKED_MIXED:
            if (self.decode_widths != () or self.phase_routes != ()
                    or self.max_consecutive_prefills != 0 or self.min_usable_pages != 0
                    or any(value is not None for value in (self.full_prefill_tokens, self.visible_tokens,
                                                           self.reservation_tokens, self.page_size,
                                                           self.prompt_limit_error))):
                raise ValueError("legacy mixed schedule cannot carry a partial strict declaration")
            return
        if self.prefill_mode not in (FULL_SINGLETON, RAGGED_CHUNKS):
            raise ValueError("unknown batch prefill policy")
        widths = self.decode_widths
        if type(widths) is range:
            if widths.start != 1 or widths.step != 1 or widths.stop < 2:
                raise ValueError("dynamic Decode needs a contiguous nonempty 1..N interval")
        elif (type(widths) is not tuple or not widths or any(type(w) is not int or w < 1 for w in widths)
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
                or tuple(row[0] for row in rows) != (("prefill" if self.prefill_mode == RAGGED_CHUNKS else "full_prefill"), "decode")
                or (self.prefill_mode == FULL_SINGLETON and rows[0][1] == rows[1][1])):
            raise ValueError("strict schedule needs explicit Prefill and Decode contracts")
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
        return self.prefill_mode in (FULL_SINGLETON, RAGGED_CHUNKS)

    @property
    def dynamic_width(self):
        """Runtime width domain, distinct from a list of frozen qualification arms."""
        return type(self.decode_widths) is range

    def permits_limits(self, max_active, max_batch_size):
        if any(type(n) is not int or n < 1 for n in (max_active, max_batch_size)):
            return False
        upper = self.decode_widths[-1]
        return (max_batch_size <= min(max_active, upper) if self.dynamic_width
                else max_active == max_batch_size == upper)

    def width_report(self):
        return ({"min": 1, "max": self.decode_widths[-1], "policy": "contiguous_research"}
                if self.dynamic_width else list(self.decode_widths))

    def choose(self, needs_prefill, limit, prefill_streak):
        """Select by position; caller rotates winners and owns all execution."""
        if not self.phase_separated:
            return tuple(range(min(limit, len(needs_prefill)))), 0
        pending = next((index for index, needed in enumerate(needs_prefill) if needed), None)
        ready = tuple(index for index, needed in enumerate(needs_prefill) if not needed)
        if pending is not None and (not ready or prefill_streak < self.max_consecutive_prefills):
            if self.prefill_mode == RAGGED_CHUNKS:
                return tuple(i for i, needed in enumerate(needs_prefill) if needed)[:limit], prefill_streak + 1
            return (pending,), prefill_streak + 1
        upper = min(limit, len(ready))
        width = (min(upper, self.decode_widths[-1]) if self.dynamic_width else
                 max((value for value in self.decode_widths if value <= upper), default=0))
        return ready[:width], 0


def pack_prefill_chunks(starts, remaining, *, chunk, step_tokens, page_size, writable_pages=None):
    """Positive homogeneous Prefill slices; prefix offsets count boundary-crossing writes."""
    if len(starts) != len(remaining) or not starts or any(type(x) is not int or x < 0 for x in starts):
        raise ValueError("invalid Prefill owner offsets")
    if any(type(x) is not int or x < 1 for x in (*remaining, chunk, step_tokens, page_size)):
        raise ValueError("invalid Prefill token budget")
    if step_tokens < len(starts) or (writable_pages is not None and
            (type(writable_pages) is not int or writable_pages < len(starts))):
        raise ValueError("selected owners cannot each write one token")
    lengths=[]
    for i,(start,left) in enumerate(zip(starts,remaining)):
        # Protect one token+one page for each later owner. Source rows need not
        # share Q, remainder or alignment, nor be padded to the longest row.
        later=len(starts)-i-1
        q=min(left,chunk,step_tokens-later)
        if writable_pages is not None:
            q=min(q,(writable_pages-later)*page_size-start%page_size)
            writable_pages -= (start%page_size+q+page_size-1)//page_size
        lengths.append(q)
        step_tokens -= q
    return tuple(lengths)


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

    # Some stores have fewer physical (hot + cold) slots than logical pages.
    # None preserves historical allocator-only scheduling.
    total_reservation_pages: int | None = None

    @property
    def control_limits(self):
        return (self.max_queued, self.max_active, self.max_batch_size, self.prefill_chunk_tokens,
                self.max_context_tokens, self.max_work_item_tokens, self.max_work_item_requests)


@dataclass(frozen=True)
class WorkItemMeta:
    """Host snapshot for one homogeneous local step; not a capability or a KV lease."""
    phase: str
    request_ids: tuple
    starts: tuple
    query_lengths: tuple
    # Bind the live allocation; the KV ABI still checks physical page generations.
    generations: tuple

    @classmethod
    def capture(cls, phase, states, lengths, positions=None):
        states, lengths = tuple(states), tuple(lengths)
        starts = tuple(s.sequence_length for s in states)
        ids = tuple(s.request_id for s in states)
        if (phase not in ("prefill", "decode") or not states or len(lengths) != len(states)
                or len(set(ids)) != len(ids) or any(type(n) is not int or n < 1 for n in lengths)
                or any(type(n) is not int or n < 0 for n in starts)
                or any(getattr(s, "pending_append", None) is not None for s in states)):
            raise ValueError("invalid phase, pending append, request order or query lengths")
        if phase == "decode" and (any(n != 1 for n in lengths) or not all(starts)):
            raise ValueError("Decode requires one query and nonempty history per request")
        meta = cls(phase, ids, starts, lengths,
                   tuple((getattr(s, "_generation", id(s)), getattr(s, "version", None)) for s in states))
        if positions is not None:
            meta.check_positions(positions)
        return meta

    def check_positions(self, rows):
        if len(rows) != len(self.starts):
            raise ValueError("absolute position row count changed before dispatch")
        for row, start, length in zip(rows, self.starts, self.query_lengths):
            if len(row) != length or any(type(v) is not int or v != start + i for i, v in enumerate(row)):
                raise ValueError("absolute positions disagree with request progress")

    def check_owners(self, states):
        if (tuple(s.request_id for s in states) != self.request_ids
                or tuple(getattr(s, "_generation", id(s)) for s in states) != tuple(g[0] for g in self.generations)):
            raise ValueError("work item request ownership changed during execution")

    def check_live(self, states):
        if type(self).capture(self.phase, states, self.query_lengths) != self:
            raise ValueError("stale work item: request order, generation or length changed")

    @property
    def width(self):
        return len(self.request_ids)

    @property
    def sequence_lengths(self):
        return tuple(s + q for s, q in zip(self.starts, self.query_lengths))

    def physical_rows(self, requestwise):
        return self.query_lengths if requestwise and self.width > 1 else (sum(self.query_lengths),)
