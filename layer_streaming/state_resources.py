"""Atomic accounting and ownership for the shared scheduler's hybrid requests.

Amounts describe logical reservations, not measured physical traffic or RSS.
Only ownership leases are pooled; tensor allocation belongs to the adapter.
"""
from collections import Counter
from dataclasses import dataclass
from threading import RLock
from types import MappingProxyType


def _nat(v, name, minimum=0):
    if type(v) is not int or v < minimum:
        raise ValueError("invalid " + name)
    return v


@dataclass(frozen=True)
class StateSpec:
    """Reserve fixed + per_unit * ceil(tokens/unit_tokens); units named by kind."""
    kind: str
    fixed: int = 0
    per_unit: int = 0
    unit_tokens: int = 1

    def __post_init__(self):
        if type(self.kind) is not str or not self.kind.strip():
            raise ValueError("missing state resource kind")
        _nat(self.fixed, "fixed")
        _nat(self.per_unit, "per_unit")
        _nat(self.unit_tokens, "unit_tokens", 1)

    def units(self, tokens):
        n = _nat(tokens, "token capacity", 1)
        return self.fixed + self.per_unit * ((n + self.unit_tokens - 1) // self.unit_tokens)


def resource_demand(specs, tokens):
    totals = Counter()
    for spec in specs:
        if type(spec) is not StateSpec:
            raise TypeError("invalid state specification")
        totals[spec.kind] += spec.units(tokens)
    return dict(totals)


@dataclass(eq=False, frozen=True)
class Lease:
    request_id: int
    generation: int


@dataclass(eq=False, frozen=True)
class Step:
    lease: Lease
    start: int
    stop: int


@dataclass
class _Entry:
    lease: Lease
    limit: int
    amounts: dict
    payload: object = None
    position: int = 0
    pending: object = None
    submitted: bool = False
    publishing: bool = False
    quarantine: str | None = None
    retained: tuple = ()


@dataclass(frozen=True)
class BudgetGroup:
    """Optional shared byte envelope over declared byte resources in one tier.

    Fixed shared allocation is charged once, never once per active request.
    Do not put page/slot counts in a byte group.
    """
    name: str
    resources: tuple[str, ...]
    limit: int
    shared: int = 0

    def __post_init__(self):
        if (not self.name or type(self.resources) is not tuple or not self.resources
                or len(set(self.resources)) != len(self.resources)):
            raise ValueError("invalid group")
        if _nat(self.shared, "shared allocation") > _nat(self.limit, "group limit"):
            raise ValueError("shared allocation exceeds group limit")


class StateCoordinator:
    """All-or-none joint reservation; foreign generations cannot be recycled."""
    def __init__(self, specs, capacity, *, groups=()):
        self.specs = tuple(specs)
        if not self.specs:
            raise ValueError("no state requirements")
        kinds = set(resource_demand(self.specs, 1))
        if set(capacity) != kinds:
            raise ValueError("capacity must cover exactly the declared resource kinds")
        self.capacity = MappingProxyType({k: _nat(v, k) for k, v in capacity.items()})
        self.groups = tuple(groups)
        if (any(type(g) is not BudgetGroup or not set(g.resources) <= kinds for g in self.groups)
                or len({g.name for g in self.groups}) != len(self.groups)):
            raise ValueError("invalid aggregate resource budget")
        self._used = {k: 0 for k in kinds}
        self._live = {}
        self._serial = 0
        self._lock = RLock()

    def snapshot(self):
        with self._lock:
            return {"used": dict(self._used), "owners": len(self._live),
                    "quarantined": {k: v.quarantine for k, v in self._live.items()
                                    if v.quarantine is not None}}

    def can_fit(self, tokens, *, total=False):
        needed = resource_demand(self.specs, tokens)
        with self._lock:
            if any(v.quarantine is not None for v in self._live.values()):
                raise RuntimeError("hybrid admission suspended: completion unproven")
            amount = {k: n + (0 if total else self._used[k]) for k, n in needed.items()}
            return all(n <= self.capacity[k] for k, n in amount.items()) and all(
                g.shared + sum(amount[k] for k in g.resources) <= g.limit for g in self.groups
            )

    def reserve(self, request_id, tokens):
        _nat(request_id, "request ID")
        with self._lock:
            if request_id in self._live:
                raise ValueError("duplicate hybrid owner")
            if not self.can_fit(tokens):
                raise BufferError("insufficient hybrid state budget")
            needed = resource_demand(self.specs, tokens)
            updated = {k: n + needed[k] for k, n in self._used.items()}
            self._serial += 1
            handle = Lease(request_id, self._serial)
            entry = _Entry(handle, tokens, needed)
            self._live[request_id] = entry
            self._used = updated
            return handle

    def _entry(self, lease):
        entry = self._live.get(lease.request_id) if type(lease) is Lease else None
        if entry is None or entry.lease is not lease:
            raise ValueError("stale or foreign hybrid lease")
        if entry.quarantine is not None:
            raise RuntimeError("hybrid resource quarantined: " + entry.quarantine)
        return entry

    def position(self, lease):
        with self._lock:
            return self._entry(lease).position

    def begin(self, lease, position, count):
        _nat(position, "position")
        _nat(count, "step tokens", 1)
        with self._lock:
            e = self._entry(lease)
            if e.pending is not None or position != e.position or position + count > e.limit:
                raise ValueError("stale, overlapping, or over-capacity hybrid step")
            e.pending = Step(lease, position, position + count)
            return e.pending, e.payload

    def _pending(self, step):
        if type(step) is not Step:
            raise ValueError("invalid hybrid step")
        e = self._entry(step.lease)
        if e.publishing:
            raise RuntimeError("hybrid publication already in progress")
        if e.pending is not step:
            raise ValueError("stale hybrid step")
        return e

    def mark_submitted(self, step):
        """Call before the first device operation; unresolved work is never abortable."""
        with self._lock:
            e = self._pending(step)
            if e.submitted:
                raise RuntimeError("step already submitted")
            e.submitted = True

    def abort_staged(self, step):
        """Only for out-of-place CPU work or proved pre-submission failures."""
        with self._lock:
            e = self._pending(step)
            if e.submitted:
                raise RuntimeError("cannot abort a submitted hybrid step")
            e.pending = None

    def quarantine(self, step, error, *retained):
        with self._lock:
            e = self._pending(step)
            e.quarantine = str(error) or type(error).__name__
            e.retained = retained

    def publish(self, step, payload, *, wait):
        """wait belongs to the submitting adapter. Return proves completion."""
        with self._lock:
            e = self._pending(step)
            e.publishing = True
        # A completion notification may need our lock. Do not wait while holding
        # it, nor permit a reentrant callback to abort or recycle this generation.
        try:
            wait()
        except BaseException as error:
            with self._lock:
                e.quarantine = str(error) or type(error).__name__
                e.retained = (payload, wait)
                e.publishing = False
            raise
        with self._lock:
            if self._entry(step.lease) is not e or e.pending is not step or not e.publishing:
                e.quarantine = "pending publication identity changed"
                e.retained = (payload, wait)
                raise RuntimeError(e.quarantine)
            e.payload, e.position, e.pending, e.publishing, e.submitted = payload, step.stop, None, False, False

    def validate_release(self, lease):
        with self._lock:
            if self._entry(lease).pending is not None:
                raise RuntimeError("cannot recycle in-flight hybrid state")

    def release(self, lease):
        with self._lock:
            e = self._entry(lease)
            if e.pending is not None:
                raise RuntimeError("cannot recycle in-flight hybrid state")
            remaining = {k: v - e.amounts[k] for k, v in self._used.items()}
            del self._live[lease.request_id]
            self._used = remaining


@dataclass(frozen=True)
class ResourceAdmission:
    admitted: bool
