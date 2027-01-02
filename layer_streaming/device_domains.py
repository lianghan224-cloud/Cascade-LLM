"""One catalog of hardware facts, operator domains and entry policy, not qualification.

Rows are independent declarations. Discovering a device never opts it into an
operator or entry. Do not add a device here based on its commercial name.
"""
from dataclasses import dataclass
import re

def sm_components(label):
    """Parse a possible SM label. Syntax is NOT detection, support or qualification."""
    m=re.fullmatch(r"sm([1-9][0-9]*)([0-9])",label) if type(label) is str else None
    if m is None:
        raise ValueError("invalid CUDA architecture label: {!r}".format(label))
    return int(m[1]),int(m[2])

@dataclass(frozen=True)
class DeviceDomain:
    paged_operator: bool
    dense_research: bool
    torch_legacy: bool

# In particular, sm80 and sm90 can run a paged-operator probe but are not
# admitted by the Dense manifest. This is a policy difference, not an alias.
_DOMAINS = {
    "sm75": DeviceDomain(False, False, True),
    "sm80": DeviceDomain(True, False, True),
    "sm86": DeviceDomain(True, True, True),
    "sm89": DeviceDomain(True, True, True),
    "sm90": DeviceDomain(True, False, True),
}
KNOWN_SMS = tuple(_DOMAINS)
def declared(scope):
    if scope not in ("paged_operator", "dense_research", "torch_legacy"):
        raise ValueError("unknown capability scope: " + str(scope))
    return tuple(sm for sm, row in _DOMAINS.items() if getattr(row, scope))
PAGED_SMS = declared("paged_operator")
DENSE_ENTRY_SMS = declared("dense_research")
TORCH_LEGACY_SMS = declared("torch_legacy")

@dataclass(frozen=True)
class DeviceDecision:
    scope: str
    allowed: bool
    reason: str

def device_decision(sm, scope):
    if type(sm) is not str or sm not in _DOMAINS:
        return DeviceDecision(scope, False, "unknown target")
    if scope == "detect":
        return DeviceDecision(scope, True, "recognized device")
    if scope == "release":
        # Never authorize by architecture alone (even when physical and entry pass).
        return DeviceDecision(scope, False, "missing qualified execution identity")
    if scope == "d2_probe":
        ok = _DOMAINS[sm].paged_operator
    elif scope in ("paged_operator", "dense_research", "torch_legacy"):
        ok = getattr(_DOMAINS[sm], scope)
    else:
        raise ValueError("unknown capability scope: " + str(scope))
    return DeviceDecision(scope, ok, ("research scope permitted" if ok else
        "outside current entry policy" if scope == "dense_research" else "unsupported implementation"))
