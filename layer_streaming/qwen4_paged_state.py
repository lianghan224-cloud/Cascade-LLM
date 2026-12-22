"""Transaction-owned physical QSA K/V pages for explicit B1 research."""
from dataclasses import dataclass
from threading import RLock
from weakref import WeakSet

import torch
from .state_resources import BatchStep, Lease, Step


@dataclass(frozen=True)
class PageRef:
    slot: int
    generation: int


class QSAPagePool:
    def __init__(self, layer_types, *, pages, page_size, kv_heads, head_dim, dtype, device):
        kinds = tuple(layer_types)
        if (not all(type(n) is int and n > 0 for n in (pages,page_size,kv_heads,head_dim))
                or not kinds or set(kinds)-{"indexed_attention","linear_attention","full_attention"}
                or dtype not in (torch.float32,torch.bfloat16)):
            raise ValueError("invalid QSA page geometry")
        self.layers = {i:n for n,i in enumerate(i for i,k in enumerate(kinds) if k!="linear_attention")}
        if not self.layers:
            raise ValueError("no indexed attention layers")
        self.page_size,self.kv_heads,self.head_dim=page_size,kv_heads,head_dim
        self._lock=RLock()
        self._slab=torch.empty((pages,len(self.layers),2,page_size,kv_heads,head_dim),device=device,dtype=dtype)
        self.generation=[0]*pages
        self._owner=[None]*pages
        self._logical=[None]*pages
        self._sealed={}
        self._free=list(range(pages-1,-1,-1))
        self._live,self._pending,self._quarantine={},{},{}
        self._retired=WeakSet()

    @property
    def device(self):
        return self._slab.device

    @property
    def dtype(self):
        return self._slab.dtype

    def snapshot(self):
        with self._lock:
            free={i for i,owner in enumerate(self._owner) if owner is None}
            if len(self._free)!=len(free) or set(self._free)!=free:
                raise RuntimeError("physical free-list ownership mismatch")
            return {"capacity_pages":len(self._owner),"allocated_pages":len(self._owner)-len(self._free),
                    "slab_bytes":0 if self._slab is None else self._slab.numel()*self._slab.element_size(),"owners":len(self._live),
                    "pending":len(self._pending),"quarantined":{k:v[0] for k,v in self._quarantine.items()}}

    def begin(self,step):
        if (type(step) is not Step or type(step.lease) is not Lease or type(step.start) is not int
                or type(step.stop) is not int or not 0<=step.start<step.stop):
            raise ValueError("invalid physical step")
        key=step.lease.request_id
        with self._lock:
            if self._slab is None:
                raise RuntimeError("page pool closed")
            if self._quarantine:
                raise RuntimeError("page admission suspended: unproven completion")
            if step.lease in self._retired or key in self._pending:
                raise ValueError("retired or in-flight page lease")
            lease,pos,refs=self._live.get(key,(step.lease,0,()))
            if lease is not step.lease or pos!=step.start:
                raise ValueError("stale page lease or logical position")
            need=(step.stop+self.page_size-1)//self.page_size-len(refs)
            if need>len(self._free):
                raise BufferError("insufficient physical pages")
            # Allocate Python descriptors before taking any physical slots.
            # The existing owner record is left untouched on staging failure.
            selected=tuple(reversed(self._free[-need:])) if need else ()
            new=tuple(PageRef(slot,self.generation[slot]+1) for slot in selected)
            tx=PageTransaction(self,step,refs+new,len(refs))
            prior=self._live.get(key)
            popped=0
            try:
                for i,ref in enumerate(new):
                    slot=self._free.pop()
                    popped+=1
                    if slot!=ref.slot:
                        raise RuntimeError("physical free list changed")
                    self.generation[slot]=ref.generation
                    self._owner[slot]=lease
                    self._logical[slot]=len(refs)+i
                self._live[key]=lease,pos,refs
                self._pending[key]=tx
                self._sealed[tx]=(step,tx.refs,len(refs))
            except BaseException:
                self._sealed.pop(tx,None)
                if self._pending.get(key) is tx:
                    del self._pending[key]
                if prior is None:
                    self._live.pop(key,None)
                else:
                    self._live[key]=prior
                for ref in reversed(new[:popped]):
                    self._owner[ref.slot]=self._logical[ref.slot]=None
                    self._free.append(ref.slot)
                raise
            return tx

    def begin_batch(self, batch):
        """Reserve all physical page extensions before any row is submitted."""
        if type(batch) is not BatchStep or not batch.steps:
            raise ValueError("invalid physical batch")
        with self._lock:
            if self._slab is None or self._quarantine:
                raise RuntimeError("page pool unavailable")
            need = 0
            seen = set()
            for step in batch.steps:
                if (type(step) is not Step or type(step.lease) is not Lease
                        or type(step.start) is not int or type(step.stop) is not int
                        or not 0 <= step.start < step.stop):
                    raise ValueError("invalid physical step")
                key = step.lease.request_id
                if key in seen or key in self._pending or step.lease in self._retired:
                    raise ValueError("duplicate, retired or in-flight batch lease")
                seen.add(key)
                lease, pos, refs = self._live.get(key, (step.lease, 0, ()))
                if lease is not step.lease or pos != step.start:
                    raise ValueError("stale page lease or logical position")
                for j, ref in enumerate(refs):
                    self._check(ref, lease, j)
                need += (step.stop + self.page_size - 1) // self.page_size - len(refs)
            if need > len(self._free):
                raise BufferError("insufficient physical pages for batch")
            old_owners = {step.lease.request_id for step in batch.steps
                          if step.lease.request_id in self._live}
            txs = []
            try:
                for step in batch.steps:
                    txs.append(self.begin(step))
                group = BatchPageTransaction(self, batch, tuple(txs))
            except BaseException:
                for tx in reversed(txs):
                    tx.abort()
                    key = tx.step.lease.request_id
                    if key not in old_owners:
                        owner, pos, refs = self._live[key]
                        if owner is not tx.step.lease or pos or refs or key in self._pending:
                            raise RuntimeError("unexpected live page state during rollback")
                        del self._live[key]
                raise
            for tx in txs:
                tx._group = group
            return group

    def _check(self,ref,lease,logical=None):
        if (type(ref) is not PageRef or not 0<=ref.slot<len(self._owner)
                or self._owner[ref.slot] is not lease or self.generation[ref.slot]!=ref.generation
                or (logical is not None and self._logical[ref.slot]!=logical)):
            raise ValueError("foreign or stale physical page generation")

    def _free_refs(self,refs,lease,first=0):
        if len(set(r.slot for r in refs))!=len(refs):
            raise ValueError('duplicate physical page in release')
        for i,ref in enumerate(refs,first):
            self._check(ref,lease,i)
        for ref in refs:
            self._owner[ref.slot]=self._logical[ref.slot]=None
            self._free.append(ref.slot)

    def release(self,lease):
        if type(lease) is not Lease:
            raise ValueError("invalid page lease")
        key=lease.request_id
        with self._lock:
            if lease in self._retired:
                return
            if key in self._pending or key in self._quarantine:
                raise RuntimeError("outstanding or unknown page completion")
            e=self._live.get(key)
            if e is not None:
                if e[0] is not lease:
                    raise ValueError("foreign page lease")
                self._free_refs(e[2],lease)
                del self._live[key]
            self._retired.add(lease)

    def validate_release(self,lease):
        if type(lease) is not Lease:
            raise ValueError("invalid page lease")
        with self._lock:
            if lease in self._retired:
                return
            key=lease.request_id
            if key in self._pending or key in self._quarantine:
                raise RuntimeError("outstanding or unknown page completion")
            e=self._live.get(key)
            if e is not None:
                if e[0] is not lease:
                    raise ValueError("foreign page lease")
                for i,ref in enumerate(e[2]):
                    self._check(ref,lease,i)

    def close(self):
        with self._lock:
            if self._live or self._pending or self._quarantine:
                raise RuntimeError("page owners remain")
            self._slab=None


class PageTransaction:
    def __init__(self,pool,step,refs,old_pages):
        self.pool,self._step,self._refs=pool,step,refs
        self._old_pages=old_pages
        self._phase,self._written="prepared",set()
        self._retained=()
        self._group=None

    @property
    def refs(self):
        return self._refs

    @property
    def step(self):
        return self._step

    def _expect(self,*phase):
        p,s=self.pool,self.step
        if p._pending.get(s.lease.request_id) is not self or self._phase not in phase:
            raise RuntimeError("stale, quarantined or invalid page transaction phase")
        sealed=p._sealed.get(self)
        if sealed is None or sealed[0] is not s or sealed[1] is not self._refs or sealed[2]!=self._old_pages:
            raise ValueError("physical page plan identity changed")
        for i,r in enumerate(self.refs):
            p._check(r,s.lease,i)

    def _require_single_owner(self):
        if self._group is not None:
            raise RuntimeError("batch-owned page transaction")

    def mark_submitted(self):
        with self.pool._lock:
            self._require_single_owner()
            self._expect("prepared")
            self._phase="submitted"

    def append(self,layer_idx,k,v):
        p,s=self.pool,self.step
        with p._lock:
            self._expect("submitted")
            shape=(1,s.stop-s.start,p.kv_heads,p.head_dim)
            if (type(layer_idx) is not int or layer_idx not in p.layers or layer_idx in self._written
                    or any(not isinstance(t,torch.Tensor) or tuple(t.shape)!=shape or
                           t.device!=p.device or t.dtype!=p.dtype for t in (k,v))):
                raise ValueError("invalid or duplicate physical K/V append")
            layer=p.layers[layer_idx]
            pos=s.start
            while pos<s.stop:
                page,offset=divmod(pos,p.page_size)
                count=min(s.stop-pos,p.page_size-offset)
                slab=p._slab[self.refs[page].slot,layer,:,offset:offset+count]
                for side,t in enumerate((k,v)):
                    slab[side].copy_(t[0,pos-s.start:pos-s.start+count])
                pos+=count
            self._written.add(layer_idx)

    def read(self,layer_idx,positions=None):
        p,s=self.pool,self.step
        with p._lock:
            self._expect("submitted")
            if layer_idx not in self._written:
                raise ValueError("cannot read an unwritten QSA layer")
            layer=p.layers[layer_idx]
            if positions is None:
                def collect(side):
                    parts=[p._slab[r.slot,layer,side,:min(p.page_size,s.stop-i*p.page_size)]
                           for i,r in enumerate(self.refs)]
                    return torch.cat(parts,0).unsqueeze(0)
                return collect(0),collect(1)
            ix=torch.as_tensor(positions,device=p.device)
            if ix.dtype!=torch.long or ix.ndim!=1 or bool(((ix<0)|(ix>=s.stop)).any()):
                raise ValueError("invalid absolute physical read position")
            table=torch.tensor([r.slot for r in self.refs],dtype=torch.long,device=p.device)
            slot,off=table[ix//p.page_size],ix%p.page_size
            return tuple(p._slab[slot,layer,j,off].unsqueeze(0) for j in (0,1))
    def abort(self):
        with self.pool._lock:
            self._require_single_owner()
            self._expect("prepared")
            self.pool._free_refs(self.refs[self._old_pages:],self.step.lease,self._old_pages)
            del self.pool._sealed[self]
            del self.pool._pending[self.step.lease.request_id]
            self._phase="aborted"

    def quarantine(self,error,*refs):
        with self.pool._lock:
            self._require_single_owner()
            if self._phase=="quarantined":
                return
            self._expect("submitted")
            self._retain(error,refs)

    def _retain(self,error,refs):
        self._phase="quarantined"
        self._retained=tuple(refs)
        self.pool._quarantine[self.step.lease.request_id]=(str(error) or type(error).__name__,self)

    def commit(self,wait):
        if not callable(wait):
            raise TypeError("missing completion proof")
        p,s=self.pool,self.step
        with p._lock:
            self._require_single_owner()
            self._expect("submitted")
            if self._written!=p.layers.keys():
                raise ValueError("incomplete QSA layer publication")
            self._phase="waiting"
        try:
            wait()
        except BaseException as error:
            with p._lock:
                self._retain(error,(wait,))
            raise
        with p._lock:
            self._expect("waiting")
            p._live[s.lease.request_id]=(s.lease,s.stop,self.refs)
            del p._pending[s.lease.request_id]
            del p._sealed[self]
            self._phase="committed"


class BatchPageTransaction:
    """One fence and one commit for a ragged group of physical page owners."""

    def __init__(self, pool, batch, transactions):
        self._pool, self._batch, self._transactions = pool, batch, transactions

    @property
    def transactions(self):
        return self._transactions

    def _check(self, *phases):
        if len(self.transactions) != len(self._batch.steps):
            raise ValueError("batch page transaction count changed")
        for tx, step in zip(self.transactions, self._batch.steps):
            if tx._group is not self or tx.step is not step:
                raise ValueError("batch page plan identity changed")
            tx._expect(*phases)

    def mark_submitted(self):
        with self._pool._lock:
            self._check("prepared")
            for tx in self.transactions:
                tx._phase = "submitted"

    def abort(self):
        p = self._pool
        with p._lock:
            self._check("prepared")
            for tx in reversed(self.transactions):
                p._free_refs(tx.refs[tx._old_pages:], tx.step.lease, tx._old_pages)
                del p._sealed[tx]
                del p._pending[tx.step.lease.request_id]
                tx._phase = "aborted"

    def quarantine(self, error, *retained):
        with self._pool._lock:
            if all(tx._phase == "quarantined" for tx in self.transactions):
                return
            # Coordinator submission may have occurred before page-side marking;
            # an uncertain failure between both marks must retain these slots.
            self._check("prepared", "submitted")
            for tx in self.transactions:
                tx._retain(error, retained)

    def commit(self, wait):
        if not callable(wait):
            raise TypeError("missing batch completion proof")
        p = self._pool
        with p._lock:
            self._check("submitted")
            if any(tx._written != p.layers.keys() for tx in self.transactions):
                raise ValueError("incomplete QSA batch layer publication")
            for tx in self.transactions:
                tx._phase = "waiting"
        try:
            wait()
            with p._lock:
                self._check("waiting")
                for tx in self.transactions:
                    s = tx.step
                    p._live[s.lease.request_id] = (s.lease, s.stop, tx.refs)
                    del p._pending[s.lease.request_id]
                    del p._sealed[tx]
                    tx._phase = "committed"
        except BaseException as error:
            with p._lock:
                for tx in self.transactions:
                    tx._retain(error, (wait, self))
            raise
