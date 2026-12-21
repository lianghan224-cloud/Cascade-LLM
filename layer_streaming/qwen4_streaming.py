"""Explicit B1 streaming research executor. Never selected by production.

Compute follows the frozen Qwen4 text operators, with physical QSA KV pages,
bounded transfer slots and checkpoint row/axis slicing. CPU simulation replaces
transport/events only. Step output is not published until its fence is waited.
"""
from copy import deepcopy
from collections import Counter
from .benchmarking import comparison_fingerprint
from contextlib import nullcontext
import torch
import torch.nn.functional as F

from .qwen4_text_cpu import _config, _norm, _hc, _delta, _qsa, _ple, _ple_rows
from .qwen4_text_weights import Qwen4TextTensorStore
from .qwen4_transfer import P, IndexedWeights, plan_transfer, _Transport

class Qwen4StreamingExecutor:
    def __init__(self,store,config,*,transport,dtype=torch.bfloat16,max_context=128,
                 head_rows=4096,trace=None):
        self.c=_config(config)
        if (type(transport) is not _Transport or dtype not in (torch.bfloat16,torch.float32)
                or not 1<=max_context<=min(4096,self.c["max_position_embeddings"])
                or trace is not None and not callable(trace)):
            raise ValueError("invalid research executor or unsupported geometry")
        if not (transport.mode=="sim" and type(store) is dict):
            if type(store) is not Qwen4TextTensorStore or not store._active or store.config!=config:
                raise ValueError("requires active identity-bound checkpoint store")
        elif (len(store)>4096 or any(not isinstance(t,torch.Tensor) or t.device.type!="cpu"
                                      for t in store.values())
              or sum(t.numel()*t.element_size() for t in store.values())>16*1024**2):
            raise ValueError("use an audited mapped store for full-size checkpoint")
        self.index=IndexedWeights(store,config)
        p=transport.plan
        if plan_transfer(config,slots=p.slots,head_rows=head_rows,max_prefill_tokens=p.max_prefill_tokens,
                         expert_cache_entries=p.expert_cache_entries,prefetch=p.prefetch,
                         resident_head_tiles=p.resident_head_tiles,pack_dispatch_indices=p.pack_dispatch_indices)!=p:
            raise ValueError("Qwen4 transfer plan mismatch")
        if getattr(torch,self.index.specs["lm_head.weight"][1])!=dtype:
            raise ValueError("streaming run must use native checkpoint dtype")
        if transport.mode=="cuda" and dtype!=torch.bfloat16:
            raise ValueError("only BF16 research CUDA is implemented")
        # Bind cache and slot identities to one checkpoint lifetime, not a path.
        if transport.checkpoint is not None:
            raise ValueError("transport already bound")
        transport.checkpoint=self
        self.store=store; self.config_dict=deepcopy(config)
        self.transport=transport; self.dtype=dtype; self.max_context=max_context
        self.head_rows=head_rows; self.trace=trace; self.device=transport.device
        self._identity=(self.store,self.index,self.transport,self.c,self.transport.plan,
                        self.dtype,self.device,self.max_context,self.head_rows)
        self._sealed_config=comparison_fingerprint(config)
        if p.resident_head_tiles: transport.bind_head(self,self.index.view("lm_head.weight"))
        self._closed=False

    def check_contract(self):
        if (self._closed or self.index.store is not self.store or self.transport.checkpoint is not self
                or self.transport.device!=self.device or self.c!=_config(self.config_dict)
                or comparison_fingerprint(self.config_dict)!=self._sealed_config
                or any(a is not b for a,b in zip(self._identity[:5],
                    (self.store,self.index,self.transport,self.c,self.transport.plan)))
                or self._identity[5:]!=(self.dtype,self.device,self.max_context,self.head_rows)):
            raise RuntimeError("streaming execution identity changed")
        self.index.verify(); self.transport._ensure()
        if self.transport.plan.resident_head_tiles:
            self.transport.check_head(self.index.view("lm_head.weight"))

    def synchronize(self):
        self.transport.synchronize()

    def close(self):
        self.transport.close()
        self._closed=True

    def _record(self,name,value):
        if self.trace is not None:
            self.trace(name,value)

    def _check_state(self,state,position):
        c=self.c
        def require(value,shape,dtype,device):
            if (not isinstance(value,torch.Tensor) or tuple(value.shape)!=tuple(shape)
                    or value.dtype!=dtype or value.device!=torch.device(device)):
                raise ValueError("wrong previous-state shape, device or dtype")
        for i,kind in enumerate(c["layer_types"]):
            v=state[i,"attention"]
            if kind=="linear_attention":
                kh,vh,kd,vd=(c[n] for n in ("linear_num_key_heads","linear_num_value_heads",
                                              "linear_key_head_dim","linear_value_head_dim"))
                if not isinstance(v,tuple) or len(v)!=2: raise ValueError("missing DeltaNet state")
                require(v[0],(1,c["linear_conv_kernel_dim"]-1,2*kh*kd+vh*vd),self.dtype,self.device)
                require(v[1],(1,vh,kd,vd),torch.float32,self.device)
            else:
                g,di=c["indexer_compress_ratio"],c["indexer_head_dim"]
                if not isinstance(v,tuple) or len(v)!=4 or v[0] is not None or v[1] is not None:
                    raise ValueError("stale QSA KV backing or missing index")
                require(v[2],(1,position//g,di),self.dtype,self.device)
                require(v[3],(1,position%g,di),self.dtype,self.device)
            if i+1 in c["ple_layer_ids"]:
                v=state[i,"ple"]
                if not isinstance(v,tuple) or len(v)!=2: raise ValueError("missing PLE history")
                n=c["ngram_size"]
                require(v[0],(1,n-1),torch.long,"cpu")
                require(v[1],(1,c["hidden_size"]*c["hc_count"],(c["ple_conv_kernel_size"]-1)*n),
                        self.dtype,self.device)

    @torch.inference_mode()
    def step(self,ids_cpu,*,position,previous_state,pages):
        self.check_contract()
        c=self.c; w=self.index; tr=self.transport
        if (not isinstance(ids_cpu,torch.Tensor) or ids_cpu.device.type!="cpu" or
                ids_cpu.dtype!=torch.long or ids_cpu.ndim!=2 or ids_cpu.shape[0]!=1 or
                not 1<=ids_cpu.shape[1]<=tr.plan.max_prefill_tokens or
                type(position) is not int or position<0 or position+ids_cpu.shape[1]>self.max_context or
                int(ids_cpu.min())<0 or int(ids_cpu.max())>=c["vocab_size"] or
                any((ids_cpu==i).any() for i in c["forbidden_ids"])):
            raise ValueError("invalid B1 position, token, dtype, length, or batch")
        if not isinstance(previous_state,dict): raise ValueError("expected previous state dict")
        expected={(i,"attention") for i in range(len(c["layer_types"]))}
        expected.update((i-1,"ple") for i in c["ple_layer_ids"])
        if set(previous_state)!=(expected if position else set()):
            raise ValueError("missing, excess, or stale layer state")
        if pages is None or not callable(getattr(pages,'append',None)) or not callable(getattr(pages,'read',None)):
            raise ValueError("bound QSA page transaction required")
        if position:
            self._check_state(previous_state,position)
        new={}
        try:
            if tr.compute is not None:
                # Pool slabs and externally-owned dependencies are created on
                # the scheduler caller stream. Establish readiness before use.
                tr.compute.wait_stream(torch.cuda.current_stream(self.device))
            with tr.computing():
                emb=w.view(P+"embed_tokens.weight")[ids_cpu]
                with tr.pack([("embedding",emb)],"embedding_rows") as pack:
                    h=pack["embedding"].repeat(1,1,c["hc_count"])
                for i,kind in enumerate(c["layer_types"]):
                    if tr.ledger is not None: tr.ledger.layer=i
                    base=P+f"layers.{i}."
                    layer_stats=tr.by_layer.setdefault(i,Counter())
                    ple=None
                    if i+1 in c["ple_layer_ids"]:
                        key=(i,"ple"); old=previous_state.get(key)
                        # Hash map and lookup are explicit host work on token IDs;
                        # only demanded embedding values cross to the math device.
                        rows,hist=_ple_rows(ids_cpu,lambda k:w.view(base+"ple."+k),c,
                                            None if old is None else old[0],self.dtype)
                        layer_stats["ple_rows_bytes"]+=rows.numel()*rows.element_size()
                        with tr.pack([("rows",rows.contiguous())],"ple_rows") as z:
                            ple=(z["rows"].clone(),hist)
                    layer_stats["common_bytes"]+=dict(tr.plan.common_bytes)[i]
                    with tr.pack(((k,w.view(k)) for k in w.common[i]),"common") as common:
                        def get(group):
                            return lambda k: common[base+group+k]
                        if ple is not None:
                            mix,new[key]=_ple(h,ids_cpu,get("ple."),None,c,old,prepared=ple)
                            h=h+mix
                        x,gain=_hc(h,get("attn_hyper_connection."),c)
                        key=(i,"attention"); old=previous_state.get(key)
                        if kind=="linear_attention":
                            y,new[key]=_delta(x,get("linear_attn."),c,old)
                            self._record(f"layer.{i}.recurrent",new[key][1])
                        else:
                            y,new[key]=_qsa(x,get("self_attn."),c,old,position,
                                            pages=pages,layer=i,trace=self.trace)
                        self._record(f"layer.{i}.attn_out",y)
                        h=h+(y.unsqueeze(-2)*gain).flatten(-2)
                        x,gain=_hc(h,get("mlp_hyper_connection."),c)
                        src=x.flatten(0,1); mw=get("mlp.")
                        prob,idx=F.linear(src,mw("gate.weight")).softmax(-1,dtype=torch.float32).topk(
                            c["num_experts_per_tok"],dim=-1)
                        if c.get("norm_topk_prob",True): prob=prob/prob.sum(-1,keepdim=True)
                        prob=prob.to(self.dtype)
                        self._record(f"layer.{i}.router_ids",idx)
                        self._record(f"layer.{i}.router_weights",prob)
                        gate=F.silu(F.linear(src,mw("shared_expert.gate_proj.weight")))
                        up=F.linear(src,mw("shared_expert.up_proj.weight"))
                        shared=F.linear(gate*up,mw("shared_expert.down_proj.weight"))
                        shared=shared*F.linear(src,mw("shared_expert_gate.weight")).sigmoid()
                    # This explicit D2H synchronization chooses only the experts
                    # needed by this step. No weight or hidden state is computed on CPU.
                    with (tr.packed_routing(idx,num_experts=c["num_experts"],top_k=c["num_experts_per_tok"])
                          if tr.plan.pack_dispatch_indices else nullcontext(None)) as packed:
                        if packed is not None:
                            eids=packed.expert_ids
                        else:
                            host_idx=tr.data_copy("router_ids","D2H",idx,lambda:idx.detach().to("cpu"),
                                                  cpu_alias=True,blocking=True)
                            eids=sorted(set(host_idx.flatten().tolist()))
                        tr.counters["route_ids_host_waits"]+=int(tr.mode=="cuda")
                        tr.counters["route_ids_host_bytes"]+=idx.numel()*idx.element_size()
                        counts=idx.numel()
                        layer_stats["logical_routed_expert_bytes"]+=counts*tr.plan.expert_bytes
                        tr.counters["routed_expert_logical_bytes"]+=counts*tr.plan.expert_bytes
                        total=torch.zeros_like(src)
                        for ordinal,(eid,z) in enumerate(tr.expert_groups(w,i,eids,logical_count=counts)):
                            # bounded group contains gate/up selected on axis 0, then
                            # split by rows. Compute with fused view if physically adjacent.
                            gate,up,down=z["gate"],z["up"],z["down"]
                            all_rows=gate.as_strided((gate.size(0)+up.size(0),gate.size(1)),
                                                      gate.stride(),gate.storage_offset())
                            # Host-selected positions, copied explicitly, avoid
                            # torch.where CUDA nonzero shape readback per expert.
                            if packed is not None:
                                if eid!=packed.expert_ids[ordinal]: raise RuntimeError("expert order differs")
                                slot,token=packed.group(ordinal)
                            else:
                                slot,token=torch.where(host_idx.T==eid)
                                tr.counters["dispatch_index_h2d_bytes"]+=(slot.numel()+token.numel())*8
                                slot=tr.data_copy("dispatch_indices","H2D",slot,lambda:slot.to(self.device),cpu_alias=True,expert=eid)
                                token=tr.data_copy("dispatch_indices","H2D",token,lambda:token.to(self.device),cpu_alias=True,expert=eid)
                            a,b=F.linear(src[token],all_rows).chunk(2,-1)
                            y=F.linear(F.silu(a)*b,down)
                            total.index_add_(0,token,y*prob[token,slot,None])
                    y=(total+shared).reshape_as(x)
                    self._record(f"layer.{i}.moe_out",y)
                    h=h+(y.unsqueeze(-2)*gain).flatten(-2)
                    self._record(f"layer.{i}.out",h)
                if tr.ledger is not None: tr.ledger.layer=-1
                with tr.pack(((k,w.view(k)) for k in w.common[-1]),"final_mixer") as common:
                    x=_hc(h,lambda k:common[P+"hyper_connection_mixer."+k],c,final=True)
                # Preallocate once; never concatenate a second full logits tensor.
                head=w.view("lm_head.weight")
                logits=x.new_empty((*x.shape[:-1],head.size(0)))
                for start in range(0,head.size(0),self.head_rows):
                    tile=head[start:start+self.head_rows]
                    source=(tr.head_pack(head,start) if tr.plan.resident_head_tiles else
                            tr.pack([("head",tile)],"lm_head"))
                    with source as pack:
                        logits[...,start:start+len(tile)]=F.linear(x,pack["head"])
                return logits,new,tr.proof()
        except BaseException:
            tr.quarantined=True
            raise
