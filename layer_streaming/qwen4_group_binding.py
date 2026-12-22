"""Explicit Qwen4 group research path. No public production enrollment."""
import torch
from .backend_plan import BackendPlan
from .batch_schedule import BatchSchedule, BatchScheduleCapability, WorkItemMeta, FULL_SINGLETON
from .qwen4_streaming_binding import _StreamingBinding


class _GroupBinding(_StreamingBinding):
    _group_mode=True

    def __init__(self,config,store,budget,*,backend_plan,device,top_k=10,logits_sink=None):
        if type(backend_plan) is not BackendPlan:
            raise ValueError("missing hybrid backend plan")
        backend_plan.require_hybrid_budget(config,budget,device)
        if backend_plan.factory() is not type(self):
            raise ValueError("hybrid backend factory mismatch")
        self._group_plan=backend_plan
        super().__init__(config,store,budget,device=device,top_k=top_k,logits_sink=logits_sink)
        self._bound_group_plan=backend_plan
        self.last_group=None
        self.completed_groups=0
        self.diagnostic_error=None

    def check_contract(self):
        super().check_contract()
        if self._group_plan is not self._bound_group_plan:
            raise ValueError("hybrid group binding changed")
        self._group_plan.require()

    def build_schedule(self,kv,executor,runtime,*,max_queued,max_active,max_batch_size,
                       prefill_chunk_tokens,max_context_tokens,binding):
        self.check_contract()
        b=self.budget
        context=b.max_context if max_context_tokens is None else max_context_tokens
        if (self._claimed or kv is not None or binding is not None or executor is not self or runtime is not self
                or any(type(x) is not int or x<1 for x in
                       (max_queued,max_active,max_batch_size,context,prefill_chunk_tokens))
                or context<2 or context>b.max_context or max_active>b.max_live_requests
                or max_batch_size>min(max_active,b.max_batch_requests)
                or prefill_chunk_tokens>min(b.max_prefill,context)):
            raise ValueError("outside sealed hybrid group capacity")
        cap=BatchScheduleCapability(FULL_SINGLETON,range(1,max_batch_size+1),prefill_chunk_tokens,
                                    context,context,2,b.page_size,b.page_count,
                                    (("full_prefill","qwen4_hybrid_group_prefill"),("decode","qwen4_hybrid_group_decode")),
                                    "full prompt exceeds group prefill limit; no silent chunking")
        self._claimed=True
        self._group_limits=(max_batch_size,prefill_chunk_tokens,context)
        return BatchSchedule(cap,max_queued,max_active,max_batch_size,prefill_chunk_tokens,
                             context,b.max_batch_tokens,max_batch_size)

    def require_diagnostics(self):
        if self.diagnostic_error is not None:
            raise RuntimeError("incomplete post-commit group evidence: "+self.diagnostic_error)
        if self._transport.ledger is not None: self._transport.ledger.require_valid()

    def run_hybrid_work_item(self,*args,**kwargs):
        raise ValueError("group hybrid work must carry scheduler WorkItemMeta")

    @torch.inference_mode()
    def run_group_work_item(self,meta,chosen,tokens,positions):
        self.check_contract()
        if type(meta) is not WorkItemMeta or not self._claimed:
            raise ValueError("missing scheduler metadata or owner")
        states=tuple(item.state for item in chosen)
        if (len(chosen)!=len(tokens) or len(positions)!=len(tokens) or not tokens
                or meta.request_ids!=tuple(item.request_id for item in chosen)
                or len(tokens)>self._group_limits[0] or max(meta.sequence_lengths,default=0)>self._group_limits[2]
                or tuple(map(len,tokens))!=meta.query_lengths or sum(meta.query_lengths)>self.budget.max_batch_tokens):
            raise ValueError("hybrid rows, request order or token budget invalid")
        meta.check_live(states)
        meta.check_positions(positions)
        for item in chosen:
            self.verify_request(item.state,item.request_id)
        intents=tuple("prefill" if item.prefill_cursor<len(item.prompt) else "decode" for item in chosen)
        if (any(phase!=meta.phase for phase in intents)
                or (meta.phase=="prefill" and (meta.width!=1 or meta.starts!=(0,)
                    or meta.query_lengths!=(len(chosen[0].prompt),) or meta.query_lengths[0]>self._group_limits[1]))):
            raise ValueError("wrong request phase or incomplete full prefill")
        for item,row in zip(chosen,tokens):
            expected=item.prompt if meta.phase=="prefill" else (item.pending_token,)
            if tuple(expected)!=tuple(row) or any(type(t) is not int or t<0 or t>=self.config.vocab_size
                                                  or t in self._c["forbidden_ids"] for t in row):
                raise ValueError("invalid or substituted group tokens")
        ids=tuple(torch.tensor([row],dtype=torch.long,device="cpu") for row in tokens)
        ledger=self._transport.ledger
        if ledger is not None and not callable(getattr(ledger,"begin_batch",None)):
            raise ValueError("grouped calls need a group-level transfer ledger")
        tracked=False
        batch,prior=self.coordinator.begin_batch(tuple((s.lease,start,n)
                                       for s,start,n in zip(states,meta.starts,meta.query_lengths)))
        try:
            pg=self.pool.begin_batch(batch)
        except BaseException:
            self.coordinator.abort_batch_staged(batch)
            raise
        logits=payloads=done=None
        result={}
        submitted=False
        diagnostics=[]

        def finish():
            done.wait()
            # Shape/position ownership and every actual payload are checked before either store publishes.
            for payload,stop in zip(payloads,meta.sequence_lengths):
                self._executor._check_state(payload,stop)
            pending=[]
            for rid,pos,n,row in zip(meta.request_ids,meta.starts,meta.query_lengths,logits):
                if (not torch.is_tensor(row) or row.dtype!=self._executor.dtype or row.device!=self.device
                        or tuple(row.shape)!=(1,n,self.config.vocab_size)):
                    raise ValueError("group logits have wrong request shape/device")
                pending.append((rid,pos,row,row[0,-1].topk(self.top_k)))
            for rid,pos,row,top in pending:
                result[rid]=top
                if self._logits_sink is not None and self.diagnostic_error is None:
                    diagnostics.append((rid,pos,row.detach().to(device="cpu",copy=True)))
            if self.device.type=="cuda":
                torch.cuda.current_stream(self.device).synchronize()
            self._executor.synchronize()

        try:
            if ledger is not None:
                ledger.begin_batch(meta.request_ids,meta.phase,meta.starts,meta.query_lengths)
                tracked=True
            self.coordinator.mark_batch_submitted(batch)
            submitted=True
            pg.mark_submitted()
            logits,payloads,done=self._executor.step_batch(ids,positions=meta.starts,
                     previous_states=tuple({} if value is None else value for value in prior),
                     pages=pg.transactions,request_ids=meta.request_ids)
            if (not isinstance(logits,(list,tuple)) or len(logits)!=meta.width
                    or not isinstance(payloads,(list,tuple)) or len(payloads)!=meta.width
                    or any(not isinstance(value,dict) for value in payloads)
                    or not callable(getattr(done,"wait",None))):
                raise ValueError("incomplete group outputs, hybrid states or completion proof")
            self.coordinator.publish_batch(batch,payloads,wait=lambda:pg.commit(wait=finish))
        except BaseException as error:
            if tracked:
                try: ledger.finish(False)
                except Exception as detail:
                    if hasattr(error,"add_note"): error.add_note("group transfer evidence: "+str(detail))
            if not submitted:
                pg.abort()
                self.coordinator.abort_batch_staged(batch)
            else:
                refs=(pg,logits,payloads,done,self._executor)
                self._quarantined.append(refs)
                if self.budget.transfer.resident_head_tiles:
                    self._transport.quarantined=True
                # commit / publish may already have placed the same group in quarantine.
                try:
                    pg.quarantine(error,*refs)
                except BaseException as cleanup:
                    if hasattr(error,"add_note"): error.add_note("page quarantine: "+str(cleanup))
                if not self.coordinator.snapshot()["quarantined"]:
                    self.coordinator.quarantine_batch(batch,error,*refs)
            raise
        self.completed_groups+=1
        self.last_group=meta
        # No external callbacks inside a state/page transaction. A partially written
        # diagnostics artifact is invalid; a committed model tick must never be replayed.
        if tracked:
            try: ledger.finish(True)
            except Exception as error:
                self.diagnostic_error=f"group {self.completed_groups} transfer ledger: {type(error).__name__}: {error}"
                self._transport.ledger=None
        if self.diagnostic_error is None:
            try:
                for row in diagnostics: self._logits_sink(*row)
            except Exception as error:
                self.diagnostic_error=f"group {self.completed_groups} logits sink: {type(error).__name__}: {error}"
        return result


class Qwen4GroupResearchCUDA(_GroupBinding):
    _mode="cuda"


class Qwen4GroupResearchSim(_GroupBinding):
    _mode="sim"
