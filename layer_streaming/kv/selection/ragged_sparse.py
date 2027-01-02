"""Explicit request-private sparse tier probes. No public profile is qualified.

Quest bounds are for tokenwise head-mean K; relevance budget excludes forced
recent pages. RGKV summarizes K independently by KV head and constrains the
total selected pages. Both use the same request/epoch/append transaction.
"""
from itertools import accumulate

import torch

from .rgkv import RGKVSelectionPolicy
from .rgkv_index import RGKVBudget
from ..page_view import SelectedPageView
from ..errors import KVLifecycleError


class UnboundQuest:
    """No Dense/RGKV substitution for a research policy awaiting its explicit plan."""
    name = "quest_headmean_unbound"
    def __getattr__(self,name):
        if name in ("select","build_request_layer","stage_append_layer"):
            raise KVLifecycleError("unbound Quest policy has no executable selection")
        raise AttributeError(name)


def signature(provider):
    if type(provider) not in (QuestHeadMeanBounds,RaggedRGKV):
        return None
    b=provider.budget
    return type(provider),provider.name,provider.mode,provider.scorer,b.total_page_budget,b.recent_pages


class QuestHeadMeanBounds(RGKVSelectionPolicy):
    name = "quest_headmean_research"

    def stage_append_layer(self, runtime, state, layer, key_tokens, transaction, query_lengths=None):
        # Quest flat score uses extrema AFTER averaging KV heads for each token.
        return super().stage_append_layer(runtime, state, layer,
            key_tokens.float().mean(dim=1,keepdim=True),transaction,query_lengths)


class RaggedRGKV(RGKVSelectionPolicy):
    name = "rgkv_ragged_research"


def selector(runtime, strategy):
    policy=runtime.policy
    if policy.page_budget < 1 or policy.recent_window < 1 or policy.rgkv_scorer!="cpu_reference" or policy.rgkv_tiered_decode:
        raise ValueError("private ragged sparse scope requires explicit positive page/recent budgets and host index")
    recent=(policy.recent_window+runtime.page_size-1)//runtime.page_size
    if strategy=="quest_headmean_research" and policy.selection.value=="quest_headmean_research":
        return QuestHeadMeanBounds(RGKVBudget(policy.page_budget+recent,recent_pages=recent))
    if strategy=="rgkv_ragged_research" and policy.selection.value=="rgkv":
        return RaggedRGKV(RGKVBudget(policy.page_budget,recent_pages=min(policy.page_budget,recent)))
    raise ValueError("sparse strategy disagrees with requested policy")


def select_owners(runtime, owners, layer, query, batch, phase):
    """One index lookup per owner; do not infer one-token Prefill from row shape."""
    sel=runtime.selection
    lengths=batch.host_query_lengths; device=query.device
    counts=[]; logical=[]; physical=[]; valid=[]; manifest=[]
    start=0
    for st,size,seq in zip(owners,lengths,batch.host_sequence_lengths):
        positions=batch.query_positions[start:start+size]
        row=runtime.prepare_batch((st,), (size,), layer, query_positions=(positions,))
        if phase=="decode":
            if size!=1: raise ValueError("sparse Decode requires one query per owner")
            part=sel.select((st,),layer,query[start:start+size],row)
        elif phase=="prefill":
            part=sel._select_exact_prefill(row)
        else:
            raise ValueError("unknown sparse execution phase")
        start+=size
        entries=part.resolve_entries((st,),runtime.page_pool)
        ids=[int(e.logical_block_id) for e in entries]
        if not ids or ids!=sorted(set(ids)):
            raise KVLifecycleError("invalid sparse logical selection")
        # Immutable receipt bound to request identity, generation, current data epoch and actual tail.
        snapshots=tuple((i, e.handle.identity(), runtime.page_pool.descriptor(e.handle).data_version,
                         int(e.valid_tokens)) for i,e in zip(ids,entries))
        manifest.append((st.request_id,layer,seq,snapshots)); counts.append(len(ids))
        logical.append(part.logical_block_ids); physical.append(part.flat_page_ids); valid.append(part.page_valid_tokens)
    return SelectedPageView(torch.cat(physical),torch.tensor((0,*accumulate(counts)),dtype=torch.int64,device=device),
            torch.cat(logical),torch.cat(valid),sel.name,phase=="prefill",
            {"request_pages":tuple(manifest),"phase":phase,"algorithm":sel.name})


def validate_receipt(runtime, selected, owners, layer, lengths, entries, *, expected_phase=None):
    snaps=selected.metadata.get("request_pages",())
    phase = selected.metadata.get("phase")
    if (selected.selection_name != runtime.selection.name
            or selected.metadata.get("algorithm") != runtime.selection.name
            or phase not in ("prefill", "decode")
            or (expected_phase is not None and phase != expected_phase)
            or len(snaps) != len(owners) or selected.exact is not (phase == "prefill")):
        raise KVLifecycleError("sparse selection receipt identity changed")
    counts=[]; seen=set(); offset=0
    for snap,owner,seq in zip(snaps,owners,lengths):
        if snap[:3]!=(owner.request_id,layer,seq):
            raise KVLifecycleError("sparse owner, layer or length changed")
        ids=[]
        for item in snap[3]:
            if offset>=len(entries): raise KVLifecycleError("sparse page receipt length changed")
            entry=entries[offset]; offset+=1
            i,identity,epoch,tail=item
            if (i != entry.logical_block_id or not 0<=i<(seq+runtime.page_size-1)//runtime.page_size
                    or entry.handle!=owner.block_table.handles[i] or entry.handle.identity()!=identity
                    or identity in seen or runtime.page_pool.descriptor(entry.handle).data_version!=epoch
                    or tail!=entry.valid_tokens or tail!=min(runtime.page_size,seq-i*runtime.page_size)):
                raise KVLifecycleError("sparse owner, page generation, epoch or tail changed")
            seen.add(identity);ids.append(i)
        if not ids or ids!=sorted(set(ids)) or (selected.exact and ids!=list(range((seq+runtime.page_size-1)//runtime.page_size))):
            raise KVLifecycleError("invalid sparse logical page sequence")
        if phase == "decode":
            n_pages = (seq + runtime.page_size - 1) // runtime.page_size
            total, recent, _ = runtime.selection.budget.resolve(n_pages)
            if len(ids) != total or (recent and ids[-recent:] != list(range(n_pages - recent, n_pages))):
                raise KVLifecycleError("sparse Decode violates bound recent or total-page budget")
        counts.append(len(ids))
    if offset!=len(entries):
        raise KVLifecycleError("sparse page receipt length changed")
    return tuple(counts)
