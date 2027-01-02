"""Isolated diagnostics. Intercept one real finish call; never re-execute a submitted model step."""
from contextlib import ExitStack, nullcontext
from unittest.mock import patch

from .release_d2_evidence import case_check, demand

def hf_layer_stack(stack,hf,cache):
    """Trace real official decoder blocks separately, not a sum assigned after the fact."""
    import torch
    layers=hf.model.layers
    demand(len(layers)==hf.config.num_hidden_layers,"HF decoder-layer identity")
    for i,layer in enumerate(layers):
        att=layer.self_attn; real=att.forward
        def traced(*args,_i=i,_real=real,**kwargs):
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
                result=_real(*args,**kwargs)
            leaf={e.key:int(e.count) for e in prof.key_averages() if e.key.startswith("aten::_scaled_dot_product")}
            demand(leaf=={"aten::_scaled_dot_product_flash_attention":1},"HF unqualified physical attention leaf")
            cache.append({"layer":_i,"ops":leaf})
            return result
        stack.enter_context(patch.object(att,"forward",new=traced))

def hf_capture(hf, case, device, *, cuda=False, offloaded=False, diagnostic=None):
    """Official Transformers separately executes both trajectories and its own KV cache."""
    import inspect
    from pathlib import Path
    import torch
    from .qualify_generic_decode import digest
    rs=case_check(case,hf.config.vocab_size)
    demand(next(hf.parameters()).device==torch.device("meta" if offloaded else device) and not hf.training,"HF device/eval")
    ans={"producer":"transformers.independent.cache","class":type(hf).__qualname__,
         "hf_source":digest(Path(inspect.getfile(type(hf)))),"teacher":{},"free":{}}
    recorded=[]
    with ExitStack() as stack,torch.inference_mode():
        if diagnostic is not None:
            demand(cuda and not offloaded, "device evidence requires resident CUDA HF")
            stack.enter_context(diagnostic.session())
            point = diagnostic.hf_hooks(stack, hf)
        elif cuda:hf_layer_stack(stack,hf,recorded)
        for arm in ("teacher","free"):
            for rid,r in enumerate(rs,1):
                inputs=[]; positions=[]; raw=[]; generated=[];ops=[]; seq=list(r["prompt_ids"]); past=None
                for j in range(1+len(r["forced_ids"])):
                    ctx = nullcontext() if diagnostic is None else diagnostic.step(
                        phase="decode" if j else "prefill", track=arm, owners=[rid], labels=[r["id"]],
                        inputs=[seq], start_positions=[len(inputs)])
                    with ctx as observed:
                        ids=torch.tensor([seq],dtype=torch.long,device=device)
                        pp=torch.arange(len(inputs),len(inputs)+len(seq),device=device)[None]
                        recorded.clear()
                        o=hf(input_ids=ids,position_ids=pp,past_key_values=past,use_cache=True)
                        if diagnostic is not None:
                            ops.append([])  # populated from the complete, correlated trace
                            point("logits", o.logits[0], None, "TH")
                        elif cuda:
                            demand([r["layer"] for r in recorded]==list(range(hf.config.num_hidden_layers)),"HF layer order/missing")
                            ops.append(list(recorded))
                        past=o.past_key_values;demand(past is not None,"HF cache missing")
                        demand(o.logits.device==torch.device(device),"HF logits on wrong device")
                        logits=o.logits[0].detach().float().cpu().clone()
                        demand(tuple(logits.shape)==(len(seq),hf.config.vocab_size),"HF truncated logits")
                        raw.append(logits);inputs.extend(ids[0].tolist());positions.extend(pp[0].tolist());generated.append(int(logits[-1].argmax()))
                        if diagnostic is not None:
                            diagnostic.logit_rows(o.logits[0], logits)
                            observed.update(ordinal=j, selected=[generated[-1]])
                    if j<len(r["forced_ids"]):seq=[r["forced_ids"][j] if arm=="teacher" else generated[-1]]
                ans[arm][r["id"]]=dict(inputs=inputs,positions=positions,logits=torch.cat(raw),tokens=generated,ops=ops,stop="fixed_trajectory" if arm=="teacher" else "max_new_tokens_eos_disabled")
        if diagnostic is not None:
            diagnostic.finish(reference=ans)
    return ans

class ActualCapture:
    """Only installed for explicit qualification. Caller owns a fresh private service/scheduler."""
    def __init__(self,s,rs,*,cuda,selected_only=False,diagnostic=None):
        self.diagnostic=diagnostic
        self.s=s; self.rs=rs;self.cuda=cuda;self.selected_only=selected_only;self.calls=[];self.rows={r["id"]:[] for r in rs}
        self.map={i+1:r["id"] for i,r in enumerate(rs)};self.current=None;self.gens={};self.raw=None
        self.events=[];self.hist={};self.pending={};self.probes={};self.tick=0

    def observe(self,x):
        import torch
        demand(self.current is not None and self.raw is None and x.ndim==3 and x.shape[0]==1
               and x.shape[-1]==self.s.executor.config.vocab_size and x.is_cuda==self.cuda,"unexpected observer")
        self.raw=x.detach().to(device="cpu",dtype=torch.float32).clone()
        if self.diagnostic is not None:
            self.diagnostic.logit_rows(x[0], self.raw[0])

    def attach(self,stack):
        import torch
        from layer_streaming import batch_scheduler
        from layer_streaming.dense_fusion import enabled
        s=self.s;e=s.executor;orig_finish=e.finish;orig_work=batch_scheduler.run_batch_work_item
        demand(getattr(s.model_runtime,"run_batch_work_item",None) is None and s._hybrid is None,"need actual local Dense work item")
        all_fused = not self.selected_only and enabled("final_head")
        if all_fused:
            # The cooperative head binds its input and row selection in begin.
            # Ask it for all rows there, without editing that immutable binding
            # later. Preserve the scheduler's endpoints for the one output gather.
            original_begin = e.begin
            def all_rows(input_ids, position_ids=None, output_positions=None):
                c = self.current
                endpoints = tuple(sum(map(len,c["ids"][:i+1]))-1 for i in c["output_indices"])
                demand(type(output_positions) is tuple and output_positions == endpoints
                       and "endpoints" not in c, "invalid all-position selection")
                c["endpoints"] = list(endpoints)
                return original_begin(input_ids, position_ids=position_ids)
            stack.enter_context(patch.object(e,"return_full_logits",True))
            stack.enter_context(patch.object(e,"begin",new=all_rows))
        def finish(st):
            orig=st.output_positions
            if all_fused:
                from layer_streaming.vocab import ordered_vocab_topk
                c = self.current
                demand(orig is None and c is not None and "endpoints" in c, "lost all-row head binding")
                result = orig_finish(st)
                n = sum(map(len, c["ids"]))
                demand(result is st and self.raw is not None and st.logits is not None
                       and st.logits.shape == self.raw.shape == (1,n,e.config.vocab_size),
                       "missing all-position cooperative projection")
                chosen = torch.tensor(c.pop("endpoints"),device=st.logits.device,dtype=torch.long)
                st.logits = st.logits.index_select(1, chosen)
                st.topk_values, st.topk_indices = ordered_vocab_topk(st.logits,min(e.top_k,e.config.vocab_size))
                return st
            demand(orig is not None and self.current is not None,"no actual packed finish")
            lengths=[len(x) for x in self.current["ids"]];n=sum(lengths)
            required = self.current["output_indices"] if "output_indices" in self.current else range(len(lengths))
            demand(orig.tolist()==[sum(lengths[:j+1])-1 for j in required],"last-row mapping changed")
            st.output_positions=torch.arange(n,device=orig.device)
            try:
                result=orig_finish(st)
                demand(result is st and self.raw is not None and tuple(self.raw.shape[:2])==(1,n),"missing all-position projection")
                st.topk_indices=st.topk_indices.index_select(1,orig);st.topk_values=st.topk_values.index_select(1,orig)
                if st.logits is not None:st.logits=st.logits.index_select(1,orig)
            finally:st.output_positions=orig
            return st
        def work(ex,rt,ids,tokens,pp):
            demand(e is ex and rt is s.model_runtime and self.current is None,"unexpected model invocation")
            meta=ex.kv_cache.work_item_meta;meta.check_live(ex.kv_cache.states);meta.check_positions(pp)
            demand(tuple(ids)==meta.request_ids and tuple(map(len,tokens))==meta.query_lengths,"packed owners")
            c={"tick":self.tick,"phase":meta.phase,"owners":[self.map[i] for i in ids],
               "request_ids":list(ids),"ids":list(map(list,tokens)),"positions":list(map(list,pp)),
               "gens":[[self.gens.setdefault(x,len(self.gens)+1),v] for x,v in meta.generations],
               # Snapshot all admitted owners, including those not selected by this work item.
               "active":[[self.map[x.request_id], x.request_id,
                          self.gens.setdefault(x.state._generation,len(self.gens)+1), x.state.version]
                         for x in s.active],
               "decode_ready":[self.map[x.request_id] for x in s.active if x.prefill_cursor==len(x.prompt) and x.pending_token is not None]}
            if getattr(ex.kv_cache,"use_sdpa_projection",False):
                prompts={r["id"]:len(r["prompt_ids"]) for r in self.rs}
                c["output_indices"]=[i for i,(o,pos) in enumerate(zip(c["owners"],pp))
                                     if meta.phase=="decode" or pos[-1]+1==prompts[o]]
            self.current=c;self.raw=None
            if self.cuda:self.physical.begin(self.tick)
            try:
                d = self.diagnostic
                ctx = nullcontext() if d is None else d.step(
                    phase=c["phase"], track="free" if d.role.startswith("free") else "teacher",
                    owners=c["request_ids"], labels=c["owners"], inputs=c["ids"],
                    start_positions=[p[0] for p in c["positions"]])
                with ctx as observed:
                    out=orig_work(ex,rt,ids,tokens,pp)
                    if self.cuda:self.physical.finish()
                    if d is not None:
                        if self.monitor is not None:
                            self.monitor.finish()
                        ledger = self.physical.rows[-1]["transfers"]
                        observed["transfers"] = ledger
                        observed["weight_copies"] = [
                            dict(unit=x["unit"], slot=x["slot"], commands=x["commands"],
                                 payload_bytes=x["payload_bytes"],
                                 fragments=([x["payload_bytes"]] if x["commands"] == 1
                                            else [p[3] for p in x["shards"]]))
                            for x in ledger["entries"]]
                        observed["selected"] = [
                            int(out[rid][1].reshape(-1)[0]) if out[rid] is not None else None
                            for rid in ids]
            finally:self.current=None
            demand(self.raw is not None,"missed diagnostic projection");off=0;c["selected"]=[]
            for idx,rid in enumerate(ids):
                selected=idx in c.get("output_indices",range(len(ids)))
                demand(selected==(out[rid] is not None),"projection owner mismatch")
                n=int(selected) if self.selected_only else len(tokens[idx]); rows=self.raw[0,off:off+n];self.rows[self.map[rid]].append(rows.clone())
                c["selected"].append(int(out[rid][1].reshape(-1)[0]) if selected else None)
                off+=n
            demand(off==self.raw.shape[1],"unexpected selected/full projection width")
            if self.diagnostic is not None:
                demand(observed["selected"] == c["selected"], "observed selection changed")
            self.calls.append(c);self.raw=None;return out
        if not self.selected_only:stack.enter_context(patch.object(e,"finish",new=finish))
        stack.enter_context(patch.object(e,"logits_observer",new=self.observe))
        stack.enter_context(patch.object(batch_scheduler,"run_batch_work_item",new=work))
        if self.cuda:self.cuda_hooks(stack)

    def cuda_hooks(self,stack):
        import torch
        from .native_d2_identity import NativeWorkCapture
        self.physical=NativeWorkCapture(self,stack)
        from .native_varlen_http_capture import RouteSink
        from .native_varlen_evidence import VARLEN_OP
        kv=self.s.kv_runtime;sink=RouteSink();self.events=sink.events;kv.enable_attention_route_events(sink)
        from .release_d2_routes import SDPA
        practical = kv.dispatcher.provider_name == SDPA
        self.monitor = None
        self.attention_mode = "requestwise"
        demand(self.diagnostic is None or practical, "device proof is limited to explicit practical SDPA")
        if practical:
            from .d3_operand_proof import attach
            from .d3_capture import diagnostic_profiler, physical_witness
            self.attention_mode = kv.attention_backend.plan.attention_mode
            if self.diagnostic is not None:
                self.diagnostic.bind_executor(self.s)
            if self.attention_mode == "bucketed_sdpa":
                from .t05_capture import OperandMonitor
                demand(self.diagnostic is not None, "bucketed formal capture needs correlated device evidence")
                self.monitor = OperandMonitor(stack, kv, lambda:self.diagnostic.current,
                                              torch.device(self.s.model_runtime.device))
            else:
                # This wraps the real layer inside the per-layer profiler below.
                attach(stack, kv, lambda: self.dispatch, torch.device(self.s.model_runtime.device))
        record=kv._metrics.record_attention_execution;att=kv.attend
        def receipts(**kw):
            f=kw.get("completion_fence");key=getattr(f,"operation_id",None)
            demand(self.current is not None and key and key not in self.pending and
                   isinstance(getattr(f,"cuda_event",None),torch.cuda.Event),"real event not recorded")
            # Metrics can consume the event. Capture its identity before publication.
            event_type=type(f.cuda_event)
            record(**kw); self.pending[key]={"tick":self.tick,"binding":list(kw["native_phase_binding"]),
                "cuda_event_observed":True,"event_class":event_type.__module__+"."+event_type.__qualname__}
        def layer(req,idx,q,*args,**kwargs):
            demand(q.is_cuda and self.current is not None and (self.tick,idx) not in self.probes,"repeated/foreign layer")
            c = self.current
            proof = {}
            if practical:
                self.dispatch = dict(phase=c["phase"], request_ids=c["request_ids"],
                                     selected_width=len(c["owners"]), input_lengths=list(map(len, c["ids"])),
                                     sequence_lengths=[p[-1]+1 for p in c["positions"]], operands=[], leaf_events=[])
                with (diagnostic_profiler("cuda") if self.diagnostic is None else nullcontext()) as prof:
                    out = att(req,idx,q,*args,**kwargs)
                for event in prof.function_events if prof is not None else ():
                    seen = physical_witness(event, prof.function_events, self.dispatch)
                    if seen is not None:
                        self.dispatch["leaf_events"].append(seen)
                proof.update(operands=self.dispatch["operands"], leaf_events=self.dispatch["leaf_events"])
                self.dispatch = None
            else:
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
                    out=att(req,idx,q,*args,**kwargs)
            if prof is not None:
                proof["ops"] = {e.key:int(e.count) for e in prof.key_averages()
                                if e.key==VARLEN_OP or e.key.startswith("aten::_scaled_dot_product_")}
            self.probes[self.tick,idx] = proof
            return out
        stack.enter_context(patch.object(kv._metrics,"record_attention_execution",new=receipts))
        stack.enter_context(patch.object(kv,"attend",new=layer))

    def finalize(self,terminal):
        import torch
        from .release_d2_routes import validate_routes
        kv=self.s.kv_runtime;kv.quiesce();kv.confirm_attention_execution();stats=kv.profile_stats()
        demand(not stats["kv_pool_allocated_pages"] and not stats["active_requests"],"KV not released")
        if self.cuda:
            if self.diagnostic is not None:
                self.diagnostic.finish(probes=self.probes)
            for e in self.events:
                meta=self.pending.pop(e["completion_fence_id"])
                e.update(meta, **self.probes.pop((meta["tick"],e["layer"])))
            demand(not self.pending and not self.probes,"unmatched event/profiler evidence")
            from .release_d2_routes import SDPA, validate_sdpa_operands
            if kv.dispatcher.provider_name == SDPA:
                geometry = (kv.num_query_heads, kv.num_kv_heads, kv.head_dim)
                validate_sdpa_operands(self.calls, self.events, kv.layer_count, geometry,
                                       attention_mode=self.attention_mode, page_size=kv.page_size)
            else:
                validate_routes(self.calls,self.events,kv.layer_count,provider=kv.dispatcher.provider_name)
        return {"calls":self.calls,"raw":{k:torch.cat(v) for k,v in self.rows.items()},"events":self.events,
                "placement":self.physical.placement if self.cuda else None,
                "physical_work":self.physical.rows if self.cuda else None,
                "projection":"ordinary_selected" if self.selected_only else "diagnostic_all",
                "terminal":terminal,"kv_allocated_at_end":stats["kv_pool_allocated_pages"],"layers":kv.layer_count}

def run_scheduler(s,case,arm,*,cuda=False,selected_only=False,diagnostic=None):
    """Teacher forcing replaces only the already-selected NEXT input; never replay or inject logits."""
    import torch
    from layer_streaming.chat import SamplingConfig
    rs=case_check(case,s.executor.config.vocab_size);demand(arm in ("teacher","serial","free"),"arm")
    cap=ActualCapture(s,rs,cuda=cuda,selected_only=selected_only,diagnostic=diagnostic);terminal={};submitted=set();ticks=0
    def submit(i,r):
        s.submit(i,r["prompt_ids"],SamplingConfig(temperature=0.,top_k=1,max_new_tokens=len(r["forced_ids"])+1),eos_token_ids=())
        submitted.add(i)
    def step():
        nonlocal ticks
        cap.tick=ticks; prior=len(cap.calls);out=s.step();demand(len(cap.calls)==prior+1,"no step or replay");ticks+=1
        cap.calls[-1]["remaining"] = [x.request_id for x in s.active]
        for i,tok in out.items():
            item=s.requests[i];r=rs[i-1]
            if tok is not None and arm!="free" and item.status=="active":
                j=len(item.generated)-1;demand(0<=j<len(r["forced_ids"]) and item.pending_token==tok,"forced input index")
                item.pending_token=r["forced_ids"][j]
    with ExitStack() as stack,torch.inference_mode():
        cap.attach(stack)
        if arm=="serial":
            for i,r in enumerate(rs,1):
                submit(i,r)
                while s.active or s.queued: step()
        else:
            limit=sum(len(r["prompt_ids"])+len(r["forced_ids"])+2 for r in rs)+max(r.get("admit_tick",0) for r in rs)
            while ticks<=limit:
                for i,r in enumerate(rs,1):
                    if r.get("admit_tick",0)==ticks:submit(i,r)
                    if r.get("cancel_tick")==ticks:
                        demand(s.requests[i].status=="active","cancel without active work");s.cancel(i)
                if not s.active and not s.queued:
                    if len(submitted)==len(rs):break
                    raise ValueError("no live work from which to count delayed admission tick")
                step()
            else:raise RuntimeError("finite step budget exhausted")
        for i,r in enumerate(rs,1):
            item=s.requests[i];terminal[r["id"]]={"tokens":list(item.generated),"status":item.status}
            s.retire(i)
        return cap.finalize(terminal)
