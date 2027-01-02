"""Bounded Qwen4 CPU router index packing. No device copies, scheduling or events.

The two payload halves are (slot, token). Within each expert the iteration order
is lexicographic (slot, token), exactly torch.where(router_ids.T == expert).
Caller owns any supplied workspace: do NOT reuse while its copy is outstanding.
"""
from array import array
from dataclasses import dataclass
import torch


def _positive(value, name):
    if type(value) is not int or not (0 < value <= 2**63-1):
        raise ValueError(f"{name} must be a positive int64-range integer")
    return value


@dataclass(frozen=True)
class PackedDispatchIndices:
    """Views alias payload, which may in turn alias the caller's output buffer."""
    expert_ids: tuple
    offsets: tuple
    query_tokens: int
    top_k: int
    payload: torch.Tensor

    def group(self, ordinal):
        """Return the two int64 slices for the ordinal in sorted expert_ids."""
        if type(ordinal) is not int or not 0<=ordinal<len(self.expert_ids):
            raise ValueError("out-of-range group ordinal")
        start,end=self.offsets[ordinal:ordinal+2];n=self.query_tokens*self.top_k
        return self.payload[start:end],self.payload[n+start:n+end]


def pack_dispatch_indices(router_ids, *, num_experts, top_k, max_query_tokens, out=None):
    """Pack a single nonempty CPU B1 step; preserve per-token top-k slot identity.

    Input is an int64 strided CPU tensor [query_tokens, top_k], not an expert
    union; arbitrary input strides are supported. Repeated expert selections
    across tokens are retained; duplicate IDs for a single top-k row reject.
    Output is exactly 2*Q*K int64 entries, not padded. A larger, nonaliased
    contiguous CPU output buffer can be passed; tail elements remain untouched.
    """
    emax=_positive(num_experts,"num_experts");k=_positive(top_k,"top_k")
    qmax=_positive(max_query_tokens,"max_query_tokens")
    if type(router_ids) is not torch.Tensor or router_ids.device.type!="cpu":
        raise ValueError("an ordinary CPU route tensor is required")
    if router_ids.layout!=torch.strided or router_ids.dtype!=torch.int64 or router_ids.ndim!=2:
        raise ValueError("router_ids must be dense int64 [Q,K]")
    q,actual_k=router_ids.shape
    if actual_k!=k or k>emax or not 1<=q<=qmax:raise ValueError("invalid request geometry")
    n=q*k
    if out is not None:
        if (type(out) is not torch.Tensor or out.device.type!="cpu" or out.layout!=torch.strided
                or out.dtype!=torch.int64 or out.ndim!=1 or not out.is_contiguous() or out.numel()<2*n):
            raise ValueError("invalid contiguous int64 CPU output capacity")
        # Distinct Storage wrappers over the same external buffer can have
        # different storage starting pointers. Reject intersecting active byte
        # spans too; for strided inputs this is deliberately conservative.
        start=router_ids.data_ptr()
        stop=start+router_ids.element_size()*(1+sum((d-1)*s for d,s in zip(router_ids.shape,router_ids.stride())))
        dst=out.data_ptr()
        if (out.untyped_storage().data_ptr()==router_ids.untyped_storage().data_ptr() or
                max(start,dst)<min(stop,dst+2*n*out.element_size())):
            raise ValueError("source and destination cannot share underlying storage")

    # All validation precedes caller workspace writes. No E-sized allocation for
    # sparse ID spaces; rows, counts, cursors and the scratch payload are O(Q*K).
    rows=router_ids.tolist()
    counts={}
    for row in rows:
        if any(eid<0 or eid>=emax for eid in row) or len(set(row))!=k:
            raise ValueError("out-of-range or duplicate row-local expert ID")
        for eid in row:counts[eid]=counts.get(eid,0)+1
    experts=tuple(sorted(counts));offsets=[0];cursor={}
    for eid in experts:
        cursor[eid]=offsets[-1];offsets.append(offsets[-1]+counts[eid])
    # Two actual slots/selectors are needed even if different tokens agree on
    # the same expert. Never deduplicate the slot/token lists.
    buf=array("q",[0])*(2*n)
    if buf.itemsize!=8:raise RuntimeError("platform int64 backing unavailable")
    for slot in range(k):
        for token,row in enumerate(rows):
            eid=row[slot];at=cursor[eid];buf[at]=slot;buf[n+at]=token;cursor[eid]=at+1
    raw=torch.frombuffer(buf,dtype=torch.int64)
    if out is None:payload=raw
    else:
        payload=out[:2*n]
        payload.copy_(raw)
    return PackedDispatchIndices(experts,tuple(offsets),q,k,payload)
