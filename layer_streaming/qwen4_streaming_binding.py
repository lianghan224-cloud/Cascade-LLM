"""Explicit B1 streaming research binding; never a production default.

Static allowance is deliberately distinct from measured CUDA allocator usage.
Real CUDA is invoked only by the explicit constructor, never by planning.
"""
from dataclasses import dataclass
from math import prod
from types import MappingProxyType, SimpleNamespace
import re

import torch

from .batch_schedule import BatchSchedule, BatchScheduleCapability
from .benchmarking import comparison_fingerprint
from .qwen4_state_adapter import qwen4_cpu_persistent_specs
from .qwen4_text_cpu import _config
from .qwen4_text_weights import qwen4_text_weight_specs
from .state_resources import BudgetGroup, StateCoordinator, StateSpec, resource_demand

MIB = 1024**2


def require_cuda_research_build():
    """First proposed GPU test build; this string check does not touch CUDA."""
    if torch.__version__.split('+')[0]!='2.8.0' or torch.version.cuda!='12.6':
        raise ValueError('Qwen4 CUDA research requires PyTorch 2.8.0 CUDA 12.6; GPU_NOT_RUN')


@dataclass(frozen=True)
class StreamingBudget:
    max_context: int
    page_size: int
    page_count: int
    max_prefill: int
    head_rows: int
    model_bytes: int
    physical_kv_bytes: int
    state_specs: tuple
    state_capacity: tuple
    transfer: object
    workspace_min: int
    workspace_bytes: int
    host_budget: int
    pinned_budget: int
    device_budget: int
    host_required: int
    raw_diagnostic_bytes: int
    trace_step_bytes: int
    device_required: int
    safety_bytes: int
    config_identity: str
    group_execution: bool = False
    max_live_requests: int = 1
    max_batch_requests: int = 1
    max_batch_tokens: int = 1

    @property
    def simulation_host_required(self):
        # Host staging and pack scratch are already counted in host_required.
        # In simulation only, both optional device slabs allocate separate host storage.
        extra=self.transfer.resident_head_bytes+self.transfer.dispatch_buffer_bytes
        if self.group_execution:
            # The CPU simulator allocates both transport slot sides, expert buffers, live physical
            # pages and actual hybrid payload. Never count CPU-aliased weights as GPU traffic.
            extra+=(self.transfer.device_slot_bytes+self.transfer.cache_bytes+self.physical_kv_bytes+
                    sum(n for k,n in self.state_capacity if k!="physical_pages"))
        return self.host_required+extra

    def group_budget(self):
        return self.group_execution

    def check_host_capacity(self, *, simulate, available=None):
        required=self.simulation_host_required if simulate else self.host_required
        limit=self.host_budget if available is None else min(self.host_budget,available)
        if required>limit:
            label='simulation resident host budget' if simulate else 'host budget'
            raise ValueError(f'{label} insufficient: required {required}, available {limit}')
        return required

    def as_dict(self):
        return {
            'status': 'GPU_NOT_RUN',
            **({'max_live_requests':self.max_live_requests, 'max_batch_requests':self.max_batch_requests,
                'max_batch_tokens':self.max_batch_tokens} if self.group_execution else {}),
            'model_text_weight_bytes': self.model_bytes,
            'max_context': self.max_context, 'max_prefill_chunk': self.max_prefill,
            'page_size': self.page_size, 'physical_pages': self.page_count,
            'physical_kv_bytes': self.physical_kv_bytes,
            'state_capacity': dict(self.state_capacity),
            'transfer': self.transfer.as_dict(),
            'workspace_min_estimate_bytes': self.workspace_min,
            'workspace_allowance_bytes': self.workspace_bytes,
            'workspace_is_measured': False,
            'host_budget_bytes': self.host_budget, 'host_required_bytes': self.host_required,
            **({'simulation_host_required_bytes':self.simulation_host_required}
               if self.group_execution or self.transfer.pack_dispatch_indices or self.transfer.resident_head_bytes else {}),
            'raw_diagnostic_host_allowance_bytes':self.raw_diagnostic_bytes,
            'trace_step_host_allowance_bytes':self.trace_step_bytes,
            'pinned_budget_bytes': self.pinned_budget,
            'device_budget_bytes': self.device_budget, 'device_required_bytes': self.device_required,
            'device_remaining_bytes': self.device_budget-self.device_required,
            'safety_bytes': self.safety_bytes,
            'config_identity': self.config_identity,
        }


def plan_streaming(config, *, max_context=128, page_size=16, max_prefill=32,
                   head_rows=4096, slots=2, expert_cache_entries=0, prefetch=True,resident_head_tiles=0,pack_dispatch_indices=False,
                   host_budget=128*1024**3, pinned_budget=512*MIB,
                   device_budget=24*1024**3, workspace_bytes=1024*MIB,
                   safety_bytes=1024*MIB, max_batch_requests=None,
                   max_live_requests=None, max_batch_tokens=None):
    from .qwen4_transfer import plan_transfer
    grouped=any(v is not None for v in (max_batch_requests,max_live_requests,max_batch_tokens))
    max_batch_requests=1 if max_batch_requests is None else max_batch_requests
    max_live_requests = max_batch_requests if max_live_requests is None else max_live_requests
    max_batch_tokens = max(max_prefill,max_batch_requests) if max_batch_tokens is None else max_batch_tokens
    args = (max_live_requests,max_batch_requests,max_batch_tokens,max_context, page_size, max_prefill, head_rows, host_budget, pinned_budget,
            device_budget, workspace_bytes, safety_bytes)
    if any(type(n) is not int or n < 1 for n in args):
        raise ValueError('positive integer research budget/geometry required')
    c = _config(config)
    if c.get('dtype', config.get('dtype')) != 'bfloat16':
        raise ValueError('streaming research candidate is BF16 only')
    if not 2 <= max_context <= min(4096, c['max_position_embeddings']):
        raise ValueError('research context outside explicit bounded range')
    if max_batch_requests>max_live_requests or max(max_prefill,max_batch_requests)>max_batch_tokens:
        raise ValueError('insufficient live request or packed token capacity')
    if max_prefill > max_context or page_size > 256:
        raise ValueError('invalid prefill/page limits')
    if not grouped and max_batch_tokens!=max_prefill:
        raise ValueError('B1 token budget must match prefill limit')
    group_args=dict(max_batch_requests=max_batch_requests,max_batch_tokens=max_batch_tokens) if grouped else {}
    transfer = plan_transfer(config, slots=slots, head_rows=head_rows,
                             max_prefill_tokens=max_prefill, **group_args,
                             expert_cache_entries=expert_cache_entries, prefetch=prefetch,resident_head_tiles=resident_head_tiles,
                             pack_dispatch_indices=pack_dispatch_indices)
    weights = qwen4_text_weight_specs(config)
    sizes = {'bfloat16': 2, 'float32': 4, 'int64': 8}
    weight_bytes = sum(prod(shape)*sizes[dtype] for shape,dtype in weights.values())
    nq = len(c['layer_types'])-c['layer_types'].count('linear_attention')
    pages = max_live_requests*((max_context+page_size-1)//page_size)
    if not nq:
        raise ValueError('hybrid research requires at least one QSA layer')
    physical = pages*nq*2*page_size*c['num_key_value_heads']*c['head_dim']*2
    specs = tuple(s for s in qwen4_cpu_persistent_specs(config,dtype=torch.bfloat16,
                                                       page_size=page_size)
                  if s.kind not in ('paged_kv','kv_backing'))
    specs += (StateSpec('physical_pages',per_unit=1,unit_tokens=page_size,unit='pages'),)
    state = {kind:n*max_live_requests for kind,n in resource_demand(specs,max_context).items()}
    persistent = sum(v for k,v in state.items() if k!='physical_pages')
    # Conservative explicit tensor allowance, not a bound on vendor workspace.
    # Full logits and scoring, block64 recurrences, and one gathered QSA layer.
    logits = max_prefill*c['vocab_size']*8
    gather = max_context*(c['num_key_value_heads']+c['num_attention_heads'])*c['head_dim']*2*2
    scores = max_prefill*c['num_attention_heads']*max_context*8
    delta = c['linear_num_value_heads']*max(64,max_prefill)*(
        max(64,max_prefill)+c['linear_key_head_dim']+c['linear_value_head_dim'])*16
    acts = max_prefill*c['hc_count']*c['hidden_size']*64
    workspace_min = logits + gather + scores + delta + acts
    if grouped:
        # Per-owner scratch, proposed states and output rows may overlap before the shared fence.
        # Count old state in persistent; add a second provisional payload per executing row.
        workspace_min = workspace_min*max_batch_requests + persistent//max_live_requests*max_batch_requests
    if workspace_bytes < workspace_min:
        raise ValueError('workspace allowance below explicit tensor estimate')
    if transfer.pinned_bytes > pinned_budget:
        raise ValueError('pinned staging exceeds budget')
    # Mapped weights are counted once as a conservative host work-set ceiling.
    # Separately charge staging and temporary CPU conversion/lookup allowance.
    # Raw logits for independent verification: BF16 chunks and final concatenation.
    raw_diagnostic = max_live_requests*4*max_context*c['vocab_size']
    # Trace spool keeps at most a single step, including recurrent state and layer outputs.
    trace_step = persistent+max_batch_requests*max_prefill*c['hc_count']*c['hidden_size']*len(c['layer_types'])*16
    host_required = (weight_bytes+transfer.pinned_bytes+workspace_bytes+safety_bytes+
                     raw_diagnostic+trace_step+transfer.dispatch_host_scratch_estimate)
    device_required = (transfer.device_slot_bytes+transfer.dispatch_buffer_bytes+transfer.cache_bytes+transfer.resident_head_bytes+physical+
                       persistent+workspace_bytes+safety_bytes)
    if host_required > host_budget:
        raise ValueError('aggregate host budget insufficient')
    if device_required > device_budget:
        raise ValueError(f'aggregate device budget insufficient: required {device_required}, available {device_budget}')
    return StreamingBudget(max_context,page_size,pages,max_prefill,head_rows,weight_bytes,
                           physical,specs,tuple(sorted(state.items())),transfer,
                           workspace_min,workspace_bytes,host_budget,pinned_budget,device_budget,
                           host_required,raw_diagnostic,trace_step,device_required,safety_bytes,
                           comparison_fingerprint(config),grouped,max_live_requests,max_batch_requests,max_batch_tokens)


@dataclass(frozen=True)
class _StreamingRequest:
    owner: object
    lease: object

    @property
    def request_id(self):
        return self.lease.request_id

    @property
    def _generation(self):
        return self.lease.generation

    @property
    def sequence_length(self):
        return self.owner.position(self.lease)


class _StreamingBinding:
    _mode = None
    _group_mode = False

    state_layout_abi = 1

    def __init__(self, config, store, budget, *, device, top_k=10, trace=None,
                 logits_sink=None):
        from .qwen4_streaming import Qwen4StreamingExecutor
        from .qwen4_transfer import make_transport
        from .qwen4_paged_state import QSAPagePool
        c = _config(config)
        if type(budget) is not StreamingBudget or budget.config_identity != comparison_fingerprint(config):
            raise ValueError('budget/checkpoint config mismatch')
        if budget.group_budget() != self._group_mode:
            raise ValueError('group budgets require the separately bound private group route')
        t=budget.transfer
        group_args=dict(max_batch_requests=budget.max_batch_requests,max_live_requests=budget.max_live_requests,
                        max_batch_tokens=budget.max_batch_tokens) if self._group_mode else {}
        expected=plan_streaming(config,max_context=budget.max_context,page_size=budget.page_size,
                     max_prefill=budget.max_prefill,head_rows=budget.head_rows,slots=t.slots,
                     expert_cache_entries=t.expert_cache_entries,prefetch=t.prefetch,resident_head_tiles=t.resident_head_tiles,
                     pack_dispatch_indices=t.pack_dispatch_indices,
                     host_budget=budget.host_budget,pinned_budget=budget.pinned_budget,
                     device_budget=budget.device_budget,workspace_bytes=budget.workspace_bytes,
                     safety_bytes=budget.safety_bytes,**group_args)
        if expected != budget:
            raise ValueError('research budget does not match recomputed geometry')
        budget.check_host_capacity(simulate=self._mode=='sim')
        if not 1 <= top_k <= c['vocab_size'] or type(top_k) is not int:
            raise ValueError('invalid research sampling top_k')
        if self._mode == 'cuda':
            if not isinstance(device,str) or not re.fullmatch(r'cuda:[0-9]+',device):
                raise ValueError('explicit CUDA index required')
            require_cuda_research_build()
        elif self._mode == 'sim':
            if device != 'sim':
                raise ValueError('CPU simulator must be explicitly selected')
        else:
            raise ValueError('abstract research mode')
        self.budget = budget
        self._transport = make_transport(budget.transfer,device=device)
        try:
            self._executor = Qwen4StreamingExecutor(store,config,transport=self._transport,
                                dtype=torch.bfloat16,max_context=budget.max_context,
                                head_rows=budget.head_rows,trace=trace)
            self.device = self._executor.device
            if self.device != torch.device(device if self._mode=='cuda' else 'cpu'):
                raise RuntimeError('research device mismatch; no fallback permitted')
            self.pool = QSAPagePool(c['layer_types'], pages=budget.page_count,
                        page_size=budget.page_size,kv_heads=c['num_key_value_heads'],
                        head_dim=c['head_dim'],dtype=torch.bfloat16,device=self.device)
        except BaseException:
            # No model work has been submitted in construction.
            self._transport.close()
            raise
        self.coordinator = StateCoordinator(budget.state_specs,dict(budget.state_capacity),
                groups=(BudgetGroup('streaming_state',
                         tuple(k for k,_ in budget.state_capacity if k!='physical_pages'),
                         budget.device_budget,
                         shared=budget.device_required-sum(v for k,v in budget.state_capacity
                                                          if k!='physical_pages')),))
        self.config = SimpleNamespace(vocab_size=c['vocab_size'],
                                     max_position_embeddings=budget.max_context)
        self.top_k = top_k
        self._logits_sink = logits_sink
        self._c = c
        self._pool_layout = (self.pool._slab,self.pool.page_size,self.pool.kv_heads,
                             self.pool.head_dim,tuple(self.pool.layers.items()))
        self._claimed = self._closed = False
        self._quarantined = []
        self._bound = (self.budget,self._executor,self._transport,self.pool,self.coordinator,
                       self.coordinator.capacity,self.coordinator.specs,self.coordinator.groups,self.device,self.top_k,
                       self.config.vocab_size,self.config.max_position_embeddings)

    def check_contract(self):
        live = (self.budget,self._executor,self._transport,self.pool,self.coordinator,
                self.coordinator.capacity,self.coordinator.specs,self.coordinator.groups,self.device,self.top_k,
                self.config.vocab_size,self.config.max_position_embeddings)
        if (self._closed or self._quarantined or
                any(a is not b for a,b in zip(live[:8],self._bound[:8])) or
                live[8:] != self._bound[8:]):
            raise RuntimeError('research binding changed, closed or quarantined')
        self._executor.check_contract()
        if (self.pool._slab is not self._pool_layout[0] or
                (self.pool.page_size,self.pool.kv_heads,self.pool.head_dim,
                 tuple(self.pool.layers.items())) != self._pool_layout[1:] or
                self.pool.device!=self.device or self.pool.dtype!=torch.bfloat16 or
                self.pool.snapshot()['slab_bytes']!=self.budget.physical_kv_bytes):
            raise RuntimeError('physical page backing changed')

    def build_schedule(self,kv,executor,runtime,*,max_queued,max_active,max_batch_size,
                       prefill_chunk_tokens,max_context_tokens,binding):
        self.check_contract()
        if (self._claimed or kv is not None or binding is not None or executor is not self or
                runtime is not self or type(max_active) is not int or max_active!=1 or
                type(max_batch_size) is not int or max_batch_size!=1):
            raise ValueError('streaming research supports only bound B1')
        context = self.budget.max_context if max_context_tokens is None else max_context_tokens
        if (type(context) is not int or not 2 <= context <= self.budget.max_context or
                type(prefill_chunk_tokens) is not int or not 1 <= prefill_chunk_tokens <= self.budget.max_prefill or
                type(max_queued) is not int or max_queued < 1):
            raise ValueError('research schedule outside planned bounds')
        self._claimed = True
        return BatchSchedule(BatchScheduleCapability(),max_queued,1,1,prefill_chunk_tokens,
                             context,prefill_chunk_tokens,1)

    def create_request(self,limit,request_id):
        self.check_contract()
        return _StreamingRequest(self.coordinator,self.coordinator.reserve(request_id,limit))

    def verify_request(self,state,request_id):
        if (type(state) is not _StreamingRequest or state.owner is not self.coordinator or
                type(request_id) is not int or state.lease.request_id != request_id):
            raise ValueError('foreign streaming request')
        self.coordinator.position(state.lease)

    def quiesce(self):
        if self._quarantined or self.coordinator.snapshot()['quarantined']:
            raise RuntimeError('streaming completion unproven; resources retained')
        self._executor.synchronize()

    def release(self,state):
        self.verify_request(state,state.lease.request_id)
        self.pool.validate_release(state.lease)
        self.coordinator.validate_release(state.lease)
        self.pool.release(state.lease)
        self.coordinator.release(state.lease)

    @torch.inference_mode()
    def run_hybrid_work_item(self,chosen,tokens,positions):
        self.check_contract()
        if len(chosen)!=1 or len(tokens)!=1 or len(positions)!=1:
            raise ValueError('research width must be B1')
        item=chosen[0]
        self.verify_request(item.state,item.request_id)
        pos=item.state.sequence_length
        if (not tokens[0] or len(tokens[0])>self.budget.max_prefill or
                tuple(positions[0])!=tuple(range(pos,pos+len(tokens[0])))):
            raise ValueError('invalid research token/position span')
        ids=torch.tensor([tokens[0]],dtype=torch.long,device='cpu')
        if (int(ids.min())<0 or int(ids.max())>=self.config.vocab_size or
                any(bool((ids==i).any()) for i in self._c['forbidden_ids'])):
            raise ValueError('invalid text id before device submission')
        step,old=self.coordinator.begin(item.state.lease,pos,len(tokens[0]))
        try:
            txn=self.pool.begin(step)
        except BaseException:
            self.coordinator.abort_staged(step)
            raise
        submitted=False
        tracked=False
        ledger=self._transport.ledger
        logits=payload=done=None
        result=[]
        def finish():
            done.wait()
            result.append(logits[0,-1].topk(self.top_k))
            if self._logits_sink is not None:
                self._logits_sink(item.request_id,pos,logits.detach().cpu())
            # Top-k/default-stream and diagnostics must complete before publishing.
            if self.device.type=='cuda':
                torch.cuda.current_stream(self.device).synchronize()
            self._executor.synchronize()
        try:
            # From this point even a failed enqueue may have submitted operations.
            if ledger is not None:
                if hasattr(item,'prefill_cursor') and hasattr(item,'prompt'):
                    phase='prefill' if item.prefill_cursor<len(item.prompt) else 'decode'
                else:
                    phase=getattr(item,'transfer_phase','unspecified')
                ledger.begin(item.request_id,phase,pos,len(tokens[0]))
                tracked=True
            self.coordinator.mark_submitted(step)
            submitted=True
            txn.mark_submitted()
            logits,payload,done=self._executor.step(ids,position=pos,previous_state=old or {},pages=txn)
            self.coordinator.publish(step,payload,wait=lambda:txn.commit(wait=finish))
        except BaseException as error:
            if tracked:
                try: ledger.finish(False)
                except Exception as ledger_error:
                    if hasattr(error,'add_note'): error.add_note('transfer evidence: '+str(ledger_error))
            if not submitted:
                txn.abort()
                self.coordinator.abort_staged(step)
            else:
                if self.budget.transfer.resident_head_tiles: self._transport.quarantined=True
                refs=(txn,logits,payload,done,self._executor)
                self._quarantined.append(refs)
                try:
                    txn.quarantine(error,*refs)
                except BaseException as cleanup_error:
                    error.add_note('page quarantine: '+str(cleanup_error)) if hasattr(error,'add_note') else None
                if not self.coordinator.snapshot()['quarantined']:
                    self.coordinator.quarantine(step,error,*refs)
            raise
        if tracked: ledger.finish(True)
        return {item.request_id:result[0]}

    def close(self):
        if self._closed:
            return
        if self.coordinator.snapshot()['owners'] or self._quarantined:
            raise RuntimeError('live streaming owners at close')
        self.quiesce()
        self.pool.close()
        self._executor.close()
        self._pool_layout=()
        self._closed=True


class Qwen4ResearchCUDA(_StreamingBinding):
    _mode='cuda'


class Qwen4ResearchSim(_StreamingBinding):
    _mode='sim'
