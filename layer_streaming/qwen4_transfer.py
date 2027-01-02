"""Bounded, ordered Qwen4 research transport. Only explicit cuda:N allocates CUDA.

Slot lifetimes: host overwrite waits the last H2D; device overwrite waits last
consumer's compute event. Submission and completion are distinct. The CPU
simulator uses the same schedule, slices, buffers, cache, and math.
"""
from collections import Counter, OrderedDict
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass
from math import prod
from threading import RLock
from types import SimpleNamespace, MappingProxyType
import torch

from .model_inspection import weight_bindings
from .qwen4_text_weights import Qwen4TextTensorStore, qwen4_text_weight_specs

P = "model.language_model."

def _layer(key):
    return int(key.split(".layers.", 1)[1].split(".", 1)[0]) if ".layers." in key else -1

def _common(key):
    return ("mlp.experts." not in key and ".ple_embedding." not in key
            and key not in ("lm_head.weight", P + "embed_tokens.weight"))

@dataclass(frozen=True)
class TransferPlan:
    slots: int
    slot_bytes: int
    expert_bytes: int
    head_rows: int
    max_prefill_tokens: int
    expert_cache_entries: int
    prefetch: bool
    # (layer, common bytes); layer -1 denotes the final residual mixer.
    common_bytes: tuple
    route_no_hits_one_token: int
    resident_head_tiles: int = 0
    resident_head_bytes: int = 0
    dispatch_buffer_bytes: int = 0
    max_batch_requests: int = 1
    max_batch_tokens: int | None = None

    @property
    def step_token_capacity(self):
        return self.max_batch_tokens if self.max_batch_tokens is not None else self.max_prefill_tokens

    @property
    def pack_dispatch_indices(self):
        return self.dispatch_buffer_bytes != 0

    @property
    def dispatch_host_scratch_estimate(self):
        # CPython bounded O(Q*K) temporary lists, dicts, offsets and raw array.
        # Conservative planning allowance, not measured RSS.
        return (4096+1024*(self.dispatch_buffer_bytes//16)) if self.pack_dispatch_indices else 0

    @property
    def pinned_bytes(self):
        return self.slots * self.slot_bytes + self.dispatch_buffer_bytes

    @property
    def device_slot_bytes(self):
        return self.slots * self.slot_bytes

    @property
    def cache_bytes(self):
        return self.expert_cache_entries * self.expert_bytes

    def as_dict(self):
        fields=asdict(self)
        if self.max_batch_requests==1 and self.max_batch_tokens is None:
            del fields["max_batch_requests"],fields["max_batch_tokens"]
        if not self.resident_head_tiles:
            del fields["resident_head_tiles"],fields["resident_head_bytes"]
        if not self.pack_dispatch_indices:
            fields.pop('dispatch_buffer_bytes')  # retain existing disabled serialization
        else:
            fields.update(pack_dispatch_indices=True,dispatch_host_scratch_estimate=self.dispatch_host_scratch_estimate)
        return dict(fields, pinned_bytes=self.pinned_bytes,
                    device_slot_bytes=self.device_slot_bytes, cache_bytes=self.cache_bytes)

def plan_transfer(config, *, slots=2, head_rows=4096, max_prefill_tokens=32,
                  expert_cache_entries=0, prefetch=True,resident_head_tiles=0,pack_dispatch_indices=False,
                  max_batch_requests=1,max_batch_tokens=None):
    if (type(pack_dispatch_indices) is not bool or type(slots) is not int or slots not in (1,2) or type(prefetch) is not bool or
            type(expert_cache_entries) is not int or expert_cache_entries < 0 or
            any(type(x) is not int or x < 1 for x in (head_rows, max_prefill_tokens))):
        raise ValueError("invalid bounded Qwen4 transfer controls")
    if type(max_batch_requests) is not int or max_batch_requests < 1:
        raise ValueError("invalid Qwen4 batch width")
    if max_batch_tokens is None:
        if max_batch_requests != 1:
            raise ValueError("multi-request transfer requires an explicit total token budget")
        step_tokens = max_prefill_tokens
    else:
        if (type(max_batch_tokens) is not int or
                not max(max_prefill_tokens,max_batch_requests) <= max_batch_tokens <= max_batch_requests*max_prefill_tokens):
            raise ValueError("invalid Qwen4 total tick token budget")
        step_tokens = max_batch_tokens
    specs = qwen4_text_weight_specs(config)
    c = config["text_config"]
    b = dict(float32=4,bfloat16=2)[specs["lm_head.weight"][1]]
    if (type(resident_head_tiles) is not int or not
            0<=resident_head_tiles<=(c["vocab_size"]+head_rows-1)//head_rows):
        raise ValueError("resident_head_tiles must be an exact count within the existing head tiling")
    resident=b*c["hidden_size"]*min(c["vocab_size"],resident_head_tiles*head_rows)
    common = Counter()
    for key,(shape,_) in specs.items():
        if _common(key):
            common[_layer(key)] += b*prod(shape)
    ebytes = 3*b*c["hidden_size"]*c["moe_intermediate_size"]
    # Embedding/PLE demand packs contain only gathered rows; never a full table.
    size = max(max(common.values()), ebytes,
               b*c["hidden_size"]*min(head_rows,c["vocab_size"]),
               b*step_tokens*max(c["hidden_size"],c["ple_embed_dim"]))
    return TransferPlan(slots,size,ebytes,head_rows,max_prefill_tokens,expert_cache_entries,
                        prefetch,tuple(sorted(common.items())),
                        len(c["layer_types"])*c["num_experts_per_tok"]*ebytes,resident_head_tiles,resident,
                        16*step_tokens*c["num_experts_per_tok"] if pack_dispatch_indices else 0,
                        max_batch_requests,max_batch_tokens)

class IndexedWeights:
    """Order of axes is checked *before* selecting a single physical expert."""
    def __init__(self, store, config):
        self.store = store
        self.identity = store._stack if type(store) is Qwen4TextTensorStore else None
        self.specs = qwen4_text_weight_specs(config)
        if set(store) != set(self.specs):
            raise ValueError("missing, duplicate or unexpected physical text keys")
        self.common = {}
        self.experts = {}
        from .model_registry import resolve_model
        spec = resolve_model(config)
        for w in weight_bindings(spec):
            if w.expert is None:
                if _common(w.source):
                    self.common.setdefault(_layer(w.source),[]).append(w.source)
                continue
            target=(w.layer,w.expert,w.target)
            if target in self.experts:
                raise ValueError("duplicate logical expert target")
            if w.axis_order != (1,2) or len(w.source_slice)!=3 or w.source_slice[0]!=(w.expert,w.expert+1):
                raise ValueError("invalid expert axis order")
            self.experts[target] = w
        self.experts = MappingProxyType(self.experts)
        self.common = MappingProxyType({k: tuple(v) for k,v in self.common.items()})

    def verify(self):
        if type(self.store) is Qwen4TextTensorStore and (
                not self.store._active or self.store._stack is not self.identity):
            raise RuntimeError("Qwen4 mapping was closed or replaced")

    def view(self,key):
        self.verify()
        t = self.store[key]
        shape,dtype = self.specs[key]
        if tuple(t.shape)!=tuple(shape) or t.device.type!='cpu' or t.dtype!=getattr(torch,dtype):
            raise ValueError("wrong mapped tensor: "+key)
        return t

    def expert(self,layer,eid):
        result=[]
        for role in ("gate","up","down"):
            w = self.experts[layer,eid,"expert."+role]
            tensor=self.view(w.source)
            if any(not 0<=a<b<=dim for (a,b),dim in zip(w.source_slice,tensor.shape)):
                raise ValueError("expert slice outside physical checkpoint")
            t=tensor[eid, slice(*w.source_slice[1]), slice(*w.source_slice[2])]
            if tuple(t.shape)!=w.shape or not t.is_contiguous():
                raise ValueError("expert projection layout mismatch")
            result.append((role,t))
        return result

class _Proof:
    def __init__(self, *events, on_done=None):
        self.on_done=on_done
        self.events=tuple(e for e in events if e is not None)
        self.done=False
    def wait(self):
        if not self.done:
            for event in self.events:
                event.synchronize()
            self.done=True
            if self.on_done is not None: self.on_done("step_fences_waited")

@dataclass(frozen=True,eq=False)
class _Ticket:
    owner: object
    slot: object
    generation: int
    layout: tuple
    record: object = None
    destination: object = None
    ownership: object = None


from .transfer_owner import TransferSlotOwner


class _Transport:
    def __init__(self, plan, device):
        self.plan=plan
        self.mode="sim" if device=="sim" else "cuda"
        self.device=torch.device("cpu" if device=="sim" else device)
        if self.mode=="cuda" and (self.device.type!="cuda" or self.device.index is None):
            raise ValueError("Qwen4 transport requires explicit sim or cuda:N")
        self.counters=Counter()
        self.by_layer={}
        self.ledger=None  # explicitly attached only by the private research runner
        self.cache=OrderedDict()
        self.seen=set()
        self.checkpoint=None
        self.quarantined=False
        self.closed=False
        self._lock=RLock()
        self._cursor=0
        self._slots=[]
        n=plan.slot_bytes
        real=self.mode=="cuda"
        self.compute=torch.cuda.Stream(device=self.device) if real else None
        self.copy=torch.cuda.Stream(device=self.device) if real else None
        self._dispatch_busy=False
        self._dispatch=None
        if plan.pack_dispatch_indices:
            nidx=plan.dispatch_buffer_bytes//8
            host=torch.empty(nidx,device='cpu',dtype=torch.int64,pin_memory=real)
            dev=torch.empty(nidx,device=self.device,dtype=torch.int64)
            if real and not host.is_pinned():
                raise RuntimeError('dispatch host storage is not pinned')
            if dev.device!=self.device or (not real and host.data_ptr()==dev.data_ptr()):
                raise RuntimeError('incorrect dispatch buffer allocation')
            self._dispatch=(host,dev)
        for _ in range(plan.slots):
            self._slots.append(SimpleNamespace(
                host=torch.empty(n,dtype=torch.uint8,device='cpu',pin_memory=real),
                dev=torch.empty(n,dtype=torch.uint8,device=self.device),
                ready=None,reuse=None,busy=False,generation=0,ticket=None,consuming=False))
        self._owners = tuple(TransferSlotOwner(s.dev,synchronous=not real) for s in self._slots)
        # Fixed backing prevents cache eviction from growing the live set.
        self.cache_buffers=[torch.empty(plan.expert_bytes,dtype=torch.uint8,device=self.device)
                            for _ in range(plan.expert_cache_entries)]
        self.free=list(range(len(self.cache_buffers)))
        # One precharged device allocation, never a second copy through a device slot.
        self._head_slab=(torch.empty(plan.resident_head_bytes,dtype=torch.uint8,device=self.device)
                         if plan.resident_head_tiles else None)
        self._head_bound=None
        self._head_states={}
        self._head_readers=0
        self._head_unknown_on_release=0
        if real:
            # The caching allocator can return storage whose preceding default
            # stream consumer is unfinished even for newly empty tensors.
            origin=torch.cuda.current_stream(self.device)
            self.copy.wait_stream(origin)
            self.compute.wait_stream(origin)

    def computing(self):
        return torch.cuda.stream(self.compute) if self.compute is not None else nullcontext()

    def fence(self,stream):
        if stream is None: return None
        e=torch.cuda.Event()
        e.record(stream)
        return e

    def _mark_heads_ready(self, immutable_starts):
        # A later successful non-ambiguous stream proof can settle a previously
        # fenced copy. Quarantine still prevents consuming any of its data.
        for start in immutable_starts:
            state=self._head_states.get(start)
            if state and state[0]=='submitted':
                self._head_states[start]=('ready',state[1])
                self.counters['resident_head_init_completed_bytes']+=state[1]

    def proof(self):
        observed=self.ledger.witness() if self.ledger is not None else None
        starts=tuple(k for k,v in self._head_states.items() if v[0]=='submitted')
        def completed(proof):
            if observed is not None: observed(proof)
            self._mark_heads_ready(starts)
        return _Proof(self.fence(self.copy),self.fence(self.compute),
                      on_done=completed if starts or observed is not None else None)

    def synchronize(self):
        if self.compute is not None:
            self.copy.synchronize()
            if self.ledger is not None: self.ledger.witness('copy')('copy_stream_waited')
            self.compute.synchronize()
            self._mark_heads_ready(tuple(self._head_states))
            if self.ledger is not None: self.ledger.witness('compute')('compute_stream_waited')

    def close(self):
        with self._lock:
            if self.closed: return
            if self._dispatch_busy or self._head_readers or any(s.consuming or (s.busy and not self.quarantined) for s in self._slots):
                raise RuntimeError('cannot close while transfer tickets are active')
            self.synchronize()   # no release if either stream has unknown completion
            self.closed=True
            self._owners=()
            self.cache.clear(); self._slots.clear(); self.cache_buffers.clear()
            if self.quarantined:
                self._head_unknown_on_release=sum(n for status,n in self._head_states.values()
                                                   if status in ('attempted','unfenced','submitted'))
            self._head_states.clear(); self._head_slab=None; self._head_bound=None; self._dispatch=None

    def _ensure(self):
        if self.closed or self.quarantined:
            raise RuntimeError("transfer engine closed or quarantined")

    def data_copy(self, group, direction, tensor, call, *, cpu_alias=False, blocking=False, expert=None):
        if self.ledger is None:
            return call()
        rec=self.ledger.op(group,direction,tensor.numel()*tensor.element_size(),'compute',
                           cpu_alias=cpu_alias,expert=expert)
        return self.ledger.copy(rec,call,blocking=blocking)

    @contextmanager
    def packed_routing(self, idx, *, num_experts, top_k, row_lengths=None):
        """Consume only inside scope, on our compute stream.

        Existing blocking router D2H proves prior same-stream consumers and H2D
        finished before CPU overwrites pinned source. No new event or host wait.
        """
        from .qwen4_dispatch import pack_dispatch_indices, PackedDispatchIndices
        with self._lock:
            self._ensure()
            if self._dispatch is None or self._dispatch_busy:
                raise RuntimeError("packed dispatch not enabled or already in use")
            self._dispatch_busy=True
        try:
            if (type(idx) is not torch.Tensor or idx.device!=self.device or
                self.compute is not None and torch.cuda.current_stream(self.device)!=self.compute):
                raise RuntimeError("router must use bound compute stream/device")
            host_idx=self.data_copy("router_ids","D2H",idx,
                lambda:idx.detach().to("cpu",non_blocking=False),cpu_alias=True,blocking=True)
            if row_lengths is not None:
                if (type(row_lengths) is not tuple or not 1<=len(row_lengths)<=self.plan.max_batch_requests
                        or any(type(t) is not int or t<1 for t in row_lengths)
                        or sum(row_lengths)!=len(idx) or num_experts*len(row_lengths)>2**63-1):
                    raise ValueError("invalid packed expert/owner groups")
                # Encode a pair (expert ID, request ordinal) only on CPU. The
                # physical router D2H remains an exact copy of the raw device IDs.
                host_idx=host_idx*len(row_lengths)
                for row,slice_ in enumerate(host_idx.split(row_lengths)): slice_.add_(row)
                num_experts*=len(row_lengths)
            host,dev=self._dispatch
            plan=pack_dispatch_indices(host_idx,num_experts=num_experts,top_k=top_k,
                                       max_query_tokens=self.plan.step_token_capacity,out=host)
            v=dev[:plan.payload.numel()]
            self.data_copy("dispatch_indices_packed","H2D",plan.payload,
                           lambda:v.copy_(plan.payload,non_blocking=self.compute is not None))
            self.counters["dispatch_indices_packed_copies"]+=1
            self.counters["dispatch_index_h2d_bytes"]+=plan.payload.numel()*8
            yield PackedDispatchIndices(plan.expert_ids,plan.offsets,plan.query_tokens,plan.top_k,v)
        except BaseException:
            self.quarantined=True
            raise
        finally:
            with self._lock: self._dispatch_busy=False

    def submit(self, items, group, *, prefetch=False, expert=None):
        return self._submit(items,group,prefetch=prefetch,expert=expert)

    def _submit(self, items, group, *, prefetch=False, expert=None, head_start=None):
        self._ensure()
        items=list(items)
        if not items or len(dict(items))!=len(items): raise ValueError("empty or duplicate pack")
        # All public packs are homogeneous; avoid misaligned typed offsets
        # and mixed host metadata/math operands. Validate before claiming slot.
        dtype=items[0][1].dtype
        if any(t.device.type!="cpu" or not t.is_contiguous() or t.dtype!=dtype for _,t in items):
            raise ValueError("noncontiguous, non-CPU or mixed-dtype weight pack")
        n=sum(t.numel()*t.element_size() for _,t in items)
        if not n or n>self.plan.slot_bytes: raise ValueError("weight pack exceeds slot")
        # A slot held by a prefetched pack must never be overwritten.
        with self._lock:
            for j in range(len(self._slots)):
                idx=(self._cursor+j)%len(self._slots); s=self._slots[idx]
                if not s.busy: break
            else: raise RuntimeError("no free transfer slot")
            owner=self._owners[idx]
            try:
                ownership=owner.begin(s.dev,s.reuse)
            except BaseException:
                self.quarantined=True
                raise
            self._cursor=(idx+1)%len(self._slots); s.busy=True; s.generation=ownership.generation
        offset=0; layout=[]
        try:
            target=s.dev if head_start is None else self._head_destination(head_start,items,n)
            tag=group if head_start is None else 'lm_head_resident_init'
            record=(self.ledger.op(tag,'H2D',n,'copy',slot=idx,generation=s.generation,
                                   prefetch=prefetch,expert=expert) if self.ledger is not None else None)
            if record is not None and head_start is not None: record["head_start"]=head_start
            if s.ready is not None:
                s.ready.synchronize()  # pre-existing host-slot safety wait
                if self.ledger is not None:
                    self.ledger.prove(getattr(s,'ready_record',None),'slot_copy_event_waited')
            for name,t in items:
                if t.device.type!="cpu" or not t.is_contiguous(): raise ValueError("noncontiguous or non-CPU mapped slice")
                raw=t.detach().reshape(-1).view(torch.uint8)
                s.host[offset:offset+raw.numel()].copy_(raw)
                layout.append((name,offset,raw.numel(),tuple(t.shape),t.dtype))
                offset+=raw.numel()
            def enqueue(async_copy):
                if head_start is not None:
                    self._head_states[head_start]=('attempted',n)
                def issue():
                    return target[:n].copy_(s.host[:n],non_blocking=async_copy)
                if record is None: issue()
                else: self.ledger.copy(record,issue)
                if head_start is not None:
                    self.counters['resident_head_init_submitted_bytes']+=n
                    self._head_states[head_start]=('unfenced' if async_copy else 'submitted',n)
            if self.copy is not None:
                with torch.cuda.stream(self.copy):
                    if s.reuse is not None: self.copy.wait_event(s.reuse)
                    enqueue(True)
                    s.ready=self.fence(self.copy)
                    if head_start is not None:
                        if s.ready is None: raise RuntimeError('missing fixed-head copy event')
                        self._head_states[head_start]=('submitted',n)
                    s.ready_record=record
            else: enqueue(False)
            self.counters[group+"_planned_bytes"]+=n
            self.counters["h2d_submitted_bytes" if self.copy else "simulated_copy_bytes"]+=n
            owner.submitted(ownership,s.ready)
            ticket=_Ticket(self,s,s.generation,tuple(layout),record,target if head_start is not None else None,ownership)
            s.ticket=ticket
            return ticket
        except BaseException:
            owner.quarantine(ownership)
            self.quarantined=True
            raise

    @contextmanager
    def consume(self, ticket):
        self._ensure()
        with self._lock:
            if type(ticket) is not _Ticket or ticket.owner is not self:
                raise RuntimeError("foreign or invalid transfer ticket")
            s=ticket.slot; layout=ticket.layout
            if not s.busy or s.ticket is not ticket or s.generation!=ticket.generation or s.consuming:
                raise RuntimeError("stale or consumed transfer ticket")
            owner=next((o for slot,o in zip(self._slots,self._owners) if slot is s),None)
            if owner is None:
                raise RuntimeError("foreign transfer slot")
            try:
                owner.consume(ticket.ownership,s.dev,s.ready)
            except BaseException:
                self.quarantined=True
                owner.quarantine(ticket.ownership)
                raise
            s.consuming=True
        try:
            if self.compute is not None: self.compute.wait_event(s.ready)
            # Callers perform all work on compute stream until release.
            data=s.dev if ticket.destination is None else ticket.destination
            views={key:data[o:o+n].view(dt).reshape(shape) for key,o,n,shape,dt in layout}
            if ticket.record is not None: self.ledger.use(ticket.record)
            yield views
            s.reuse=self.fence(self.compute)
            owner.release(ticket.ownership,s.reuse)
            with self._lock:
                s.busy=False; s.ticket=None; s.consuming=False
        except BaseException:
            owner.quarantine(ticket.ownership)
            s.consuming=False
            self.quarantined=True
            raise

    def pack(self,items,group):
        return self.consume(self.submit(items,group))

    def bind_head(self,executor,head):
        if (not self.plan.resident_head_tiles or self._head_bound is not None or
                executor is not self.checkpoint or not head.is_contiguous() or head.device.type!='cpu'):
            raise ValueError('invalid or repeated fixed-head binding')
        # A synthetic dictionary is mutable: bind the exact tensor and mutation version.
        # A production mmap is identified by the checked store/handle+lifetime and file extent;
        # safe_open may return a new Tensor wrapper for the same immutable file slice.
        # The private runner owns mapped weights as immutable for this instance.
        # An unrelated in-process writer to a MAP_PRIVATE tensor alias need not
        # advance the original wrapper version or alter the backing file. This
        # contract is not a content-integrity proof against such a writer.
        store=executor.index.store
        if type(store) is dict:
            marker=head._version
        else:
            marker=store._tensors['lm_head.weight']
        self._head_bound=(executor,store,marker,head,self._head_slab,self.device,self._head_slab.data_ptr(),
                          head.data_ptr(),tuple(head.shape),tuple(head.stride()))

    def check_head(self,head):
        executor,store,marker,original,slab,device,address,src,shape,strides=self._head_bound
        executor.index.verify()
        if (executor is not self.checkpoint or store is not executor.index.store or
                self.device!=device or self._head_slab is not slab or slab.device!=device or
                tuple(slab.shape)!=(self.plan.resident_head_bytes,) or tuple(slab.stride())!=(1,) or
                slab.dtype!=torch.uint8 or slab.data_ptr()!=address or head.data_ptr()!=src or
                original.data_ptr()!=src or tuple(original.shape)!=shape or tuple(original.stride())!=strides or
                tuple(head.shape)!=tuple(original.shape) or head.dtype!=original.dtype or
                head.device.type!='cpu' or not head.is_contiguous() or
                (type(store) is dict and (store.get('lm_head.weight') is not original or head is not original or head._version!=marker)) or
                (type(store) is not dict and store._tensors['lm_head.weight'] is not marker)):
            raise RuntimeError('resident LM head source/layout/owner/device changed')

    def _head_destination(self,start,items,n):
        # This method only accepts the configured prefix of the identity-bound head.
        head=self._head_bound[3]
        end=min(start+self.plan.head_rows,head.shape[0])
        row=head.shape[1]*head.element_size()
        if (self._head_states.get(start)!=('loading',n) or type(start) is not int or
                not 0<=start<self.plan.resident_head_tiles*self.plan.head_rows or
                start%self.plan.head_rows or n!=(end-start)*row or
                len(items)!=1 or items[0][0]!='head' or items[0][1].dtype!=head.dtype or
                tuple(items[0][1].shape)!=(end-start,head.shape[1]) or items[0][1].data_ptr()!=head[start:].data_ptr() or
                start*row+n>self._head_slab.numel()):
            raise RuntimeError('invalid or duplicate fixed-head destination')
        return self._head_slab[start*row:start*row+n]

    @contextmanager
    def head_pack(self,head,start):
        self._ensure()
        self.check_head(head)
        # Always slice the original bound storage; the checked view above proves the
        # backing has not changed. There is no change in tile width, tail or dtype.
        head=self._head_bound[3]
        tile=head[start:start+self.plan.head_rows]
        size=tile.numel()*tile.element_size()
        if type(start) is not int or not 0<=start<head.shape[0] or start%self.plan.head_rows:
            raise ValueError('unaligned or out-of-bounds head tile')
        if start>=self.plan.resident_head_tiles*self.plan.head_rows:
            with self.pack([('head',tile)],'lm_head') as pack: yield pack
            return
        with self._lock:
            self._ensure()
            state=self._head_states.get(start)
            if state is None:
                self._head_states[start]=('loading',size)
            elif state!=('ready',size):
                raise RuntimeError('fixed-head copy has no completion proof')
            self._head_readers+=1
        try:
            if state is None:
                ticket=self._submit([('head',tile)],'lm_head',head_start=start)
                if self.compute is None: self._mark_heads_ready((start,))
                with self.consume(ticket) as pack: yield pack
            else:
                offset=start*head.shape[1]*head.element_size()
                view=self._head_slab[offset:offset+size].view(tile.dtype).reshape(tile.shape)
                self.counters['resident_head_hit_bytes']+=size
                if self.ledger is not None: self.ledger.resident_hit(start,size)
                yield {'head':view}
        except BaseException:
            self.quarantined=True
            raise
        finally:
            with self._lock: self._head_readers-=1

    def head_snapshot(self):
        unconfirmed=sum(n for status,n in self._head_states.values() if status in ('attempted','unfenced','submitted'))
        return dict(mode=self.mode,configured_tiles=self.plan.resident_head_tiles,
                    source_contract="immutable checkpoint payload for the instance; in-process alias writes are unsupported",
                    budget_bytes=self.plan.resident_head_bytes,
                    live_payload_bytes=self._head_slab.numel() if self._head_slab is not None else 0,
                    peak_payload_allocation_bytes=self.plan.resident_head_bytes, # not allocator/card peak
                    init_submitted_bytes=self.counters['resident_head_init_submitted_bytes'],
                    init_completed_bytes=self.counters['resident_head_init_completed_bytes'],
                    hits_bytes=self.counters['resident_head_hit_bytes'],awaiting_proof_bytes=unconfirmed,
                    unknown_bytes=max(unconfirmed,self._head_unknown_on_release) if self.quarantined else 0)

    def expert_groups(self,weights,layer,ids,*,logical_count=None):
        """Yield packs in routing order. Prefetch next miss before current math."""
        ids=tuple(ids); plan=self.plan
        if len(set(ids))!=len(ids): raise ValueError("expert union not deduplicated")
        detail=self.ledger
        route=detail.route(layer,ids,logical_count if logical_count is not None else len(ids),
                           plan.expert_bytes) if detail is not None else None
        ledger=self.by_layer.setdefault(layer,Counter())
        ledger["unique_routed_experts"]+=len(ids)
        ledger["unique_routed_bytes"]+=len(ids)*plan.expert_bytes
        self.counters["requested_unique_expert_bytes"]+=len(ids)*plan.expert_bytes
        def submit(i,prefetch=False):
            key=layer,ids[i]
            if key in self.cache: return None
            if detail is not None:
                detail.access(route,ids[i],False)
                return self.submit(weights.expert(*key),"routed_expert",prefetch=prefetch,expert=ids[i])
            return self.submit(weights.expert(*key),"routed_expert")
        ticket=None
        for i,eid in enumerate(ids):
            key=(layer,eid)
            if ticket is None and key in self.cache:
                slot,views=self.cache.pop(key); self.cache[key]=(slot,views)
                if detail is not None: detail.access(route,eid,True)
                ledger["cache_hit_bytes"]+=plan.expert_bytes
                self.counters["cache_hit_bytes"]+=plan.expert_bytes
                yield eid,views
                continue
            if ticket is None: ticket=submit(i)
            with self.consume(ticket) as views:
                ledger["transferred_expert_bytes"]+=plan.expert_bytes
                if key in self.seen:
                    self.counters["expert_reloads"]+=1
                    ledger["expert_reloads"]+=1
                    if detail is not None: detail.reload(route)
                self.seen.add(key)
                if self.cache_buffers:
                    ci=self.free.pop() if self.free else self.cache.popitem(last=False)[1][0]
                    cached={}; offset=0
                    for role,t in views.items():
                        byte=t.reshape(-1).view(torch.uint8)
                        z=self.cache_buffers[ci][offset:offset+byte.numel()]
                        if detail is None: z.copy_(byte)
                        else: self.data_copy("expert_cache_fill","D2D",byte,lambda:z.copy_(byte),expert=eid)
                        cached[role]=z.view(t.dtype).reshape(t.shape)
                        offset+=byte.numel()
                    views=cached
                    self.cache[key]=(ci,views)
                ticket=None
                if plan.prefetch and plan.slots>1 and i+1<len(ids) and (layer,ids[i+1]) not in self.cache:
                    ticket=submit(i+1,prefetch=True)
                yield eid,views

def make_transport(plan, *, device):
    if not isinstance(plan, TransferPlan): raise TypeError("expected immutable transfer plan")
    return _Transport(plan, device)
