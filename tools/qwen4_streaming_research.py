#!/usr/bin/env python3
"""Explicit Qwen4 text B1 research runner; no CUDA at import/plan time."""
import argparse
import hashlib
import json
from pathlib import Path
import resource
from types import SimpleNamespace
import time


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--plan-only',action='store_true')
    mode.add_argument('--simulate',action='store_true',help='CPU transport + physical-page simulation')
    mode.add_argument('--cuda',metavar='CUDA:N',help='explicit real device; never falls back')
    p.add_argument('--output',type=Path)
    p.add_argument('--input-ids',default='9419,1814')
    p.add_argument('--forced-continuation',help='comma-separated teacher-forced input suffix; bypasses sampling only')
    p.add_argument('--chunks',help='explicit teacher-forced chunk sizes covering prompt+suffix')
    p.add_argument('--max-new-tokens',type=int,default=2)
    p.add_argument('--eos-ids',default='')
    p.add_argument('--context',type=int,default=128)
    p.add_argument('--prefill-chunk',type=int,default=32)
    p.add_argument('--page-size',type=int,default=16)
    p.add_argument('--slots',choices=(1,2),type=int,default=2)
    p.add_argument('--pack-dispatch-indices',action='store_true',help='one bounded research index copy per MoE layer')
    p.add_argument('--no-prefetch',action='store_true')
    p.add_argument('--head-rows',type=int,default=4096)
    p.add_argument('--resident-head-tiles',type=int,default=0,
                   help='opt in to a fixed prefix of existing LM head tiles; zero disables')
    p.add_argument('--expert-cache-entries',type=int,default=0)
    p.add_argument('--host-budget-mib',type=int,default=131072)
    p.add_argument('--pinned-budget-mib',type=int,default=512)
    p.add_argument('--device-budget-mib',type=int,default=24576)
    p.add_argument('--workspace-mib',type=int,default=1024)
    p.add_argument('--safety-mib',type=int,default=1024)
    p.add_argument('--trace',action='store_true',help='capture layer diagnostics, not performance mode')
    p.add_argument('--transfer-ledger', action='store_true', help='attribute transfer payloads; timing retains aggregates only')
    p.add_argument('--timing', action='store_true', help='clean greedy scheduler timing; no raw logits or trace')
    return p


def _ids(text):
    return [int(t) for t in text.split(',')] if text else []


def _write_json(path,value):
    path.write_text(json.dumps(value,indent=2,sort_keys=True)+'\n')


def main(argv=None):
    a=parser().parse_args(argv)
    if a.timing and (a.plan_only or a.trace or a.forced_continuation is not None or a.chunks):
        raise ValueError('--timing requires untraced free-running generation')
    if a.transfer_ledger and a.plan_only:
        raise ValueError('--transfer-ledger requires an executed request')
    process_start=time.perf_counter()
    import torch
    from layer_streaming.qwen4_text_weights import Qwen4TextTensorStore,preflight_qwen4_text_checkpoint
    from layer_streaming.qwen4_streaming_binding import (plan_streaming,MIB,
                                                        Qwen4ResearchCUDA,Qwen4ResearchSim,
                                                        require_cuda_research_build)
    from layer_streaming.qwen4_text_cpu import _config
    root=a.checkpoint.resolve(strict=True)
    config_path=root/'config.json'
    cfg=json.loads(config_path.read_text())
    c=_config(cfg)
    from layer_streaming.backend_plan import resolve_backend_plan
    from tools.qwen4_artifact_identity import checkpoint_identity, sha256, qwen4_run_provenance
    identity=checkpoint_identity(root)
    decision=resolve_backend_plan(cfg,'qwen4_private_b1',device='sim' if a.simulate else (a.cuda or 'cuda:0'),
                 plan_only=a.plan_only,width=1,prefill='qwen4_hybrid_qsa_paged',decode='qwen4_hybrid_qsa_paged').require()
    ids=_ids(a.input_ids)
    suffix=_ids(a.forced_continuation)
    eos=_ids(a.eos_ids)
    if (not ids or any(t<0 or t>=c['vocab_size'] or t in c['forbidden_ids'] for t in ids+suffix) or
            any(t<0 or t>=c['vocab_size'] for t in eos) or a.max_new_tokens<1):
        raise ValueError('invalid research token input')
    if len(ids)+(len(suffix) if a.forced_continuation is not None else a.max_new_tokens)>a.context:
        raise ValueError('request exceeds planned context')
    explicit_chunks=_ids(a.chunks)
    if a.chunks is not None and (a.forced_continuation is None or not explicit_chunks or
            min(explicit_chunks)<1 or max(explicit_chunks)>a.prefill_chunk or
            sum(explicit_chunks)!=len(ids)+len(suffix)):
        raise ValueError('explicit chunks need teacher forcing and exact input coverage')
    if a.slots==1 and not a.no_prefetch:
        raise ValueError('one slot requires --no-prefetch')
    budget=plan_streaming(cfg,max_context=a.context,page_size=a.page_size,max_prefill=a.prefill_chunk,
                 head_rows=a.head_rows,slots=a.slots,expert_cache_entries=a.expert_cache_entries,resident_head_tiles=a.resident_head_tiles,
                 prefetch=not a.no_prefetch,pack_dispatch_indices=a.pack_dispatch_indices,host_budget=a.host_budget_mib*MIB,
                 pinned_budget=a.pinned_budget_mib*MIB,device_budget=a.device_budget_mib*MIB,
                 workspace_bytes=a.workspace_mib*MIB,safety_bytes=a.safety_mib*MIB)
    meta=preflight_qwen4_text_checkpoint(root,cfg)
    report={'budget':budget.as_dict(),'checkpoint':str(root),'metadata':meta,
            'config_sha256':hashlib.sha256(config_path.read_bytes()).hexdigest(),
            'identity':identity,'execution_binding':decision.executor,
            'prefill_route':decision.prefill,'decode_route':decision.decode,
            'input_ids':ids,'forced_continuation':suffix,'requested_cuda':a.cuda,
            'GPU':'GPU_NOT_RUN','numeric':'NOT_COMPARED','mode':'plan',
            'torch_version':torch.__version__,'torch_cuda_build':torch.version.cuda,
            'cpu_matched_HF_runtime':torch.__version__=='2.8.0+cpu',
            'cuda_research_build_required':'torch 2.8.0 CUDA 12.6 (GPU_NOT_RUN)'}
    if a.plan_only:
        if a.output:
            a.output.mkdir(parents=True,exist_ok=False)
            _write_json(a.output/'report.json',report)
        print(json.dumps(report,sort_keys=True))
        return 0
    if a.output is None:
        raise ValueError('execution requires new --output directory')
    a.output.mkdir(parents=True,exist_ok=False)
    # Host capacity is checked before opening tensor storage or allocating CUDA.
    available=next(int(line.split()[1])*1024 for line in Path('/proc/meminfo').read_text().splitlines()
                   if line.startswith('MemAvailable:'))
    report['host_memavailable_bytes']=available
    host_required=budget.host_required+(budget.transfer.resident_head_bytes if a.simulate else 0)
    if available<host_required or host_required>budget.host_budget:
        raise ValueError('available host memory below conservative declared budget')
    # No device inquiry in the plan or simulation branch.
    if a.cuda:
        require_cuda_research_build()
        import re
        if not re.fullmatch(r'cuda:[0-9]+',a.cuda):
            raise ValueError('explicit cuda:N required')
        free,total=torch.cuda.mem_get_info(torch.device(a.cuda))
        if min(free,total,budget.device_budget)<budget.device_required:
            raise ValueError('actual device capacity/free bytes below declared plan')
        # The configured 24 GiB allowance is an upper bound, not an assertion
        # that the driver exposes exactly 24 GiB. Leave declared safety unused.
        fraction=min(1.0,(min(free,total,budget.device_budget)-budget.safety_bytes)/total)
        torch.cuda.set_per_process_memory_fraction(fraction,device=torch.device(a.cuda))
        report['cuda_preflight']={'free_bytes':free,'total_bytes':total,
                'name':torch.cuda.get_device_name(a.cuda),'torch':torch.__version__,
                'cuda':torch.version.cuda}
        binding_cls=decision.factory()
        device=a.cuda
        torch.cuda.reset_peak_memory_stats(device)
    else:
        binding_cls=decision.factory()
        device='sim'
    raw=[]; pos=[]; times=[]; generated=[]; traces=[]; trace_files=[]; chunk_lengths=[]
    def record(rid,start,logits):
        if (logits.ndim!=3 or logits.shape[0]!=1 or logits.shape[-1]!=c['vocab_size']
                or not torch.isfinite(logits).all()):
            raise ValueError('nonfinite or malformed raw logits')
        raw.append(logits.clone())
        chunk_lengths.append(logits.shape[1])
        pos.extend(range(start,start+logits.shape[1]))
        times.append(time.perf_counter())
        if a.trace:
            path=a.output/('trace_step_%04d.pt'%len(trace_files))
            torch.save(traces,path)
            trace_files.append(path.name)
            traces.clear()
    def trace(name,tensor):
        # Independent inspection only; record copies, not borrowed buffers.
        traces.append((str(name),tensor.detach().cpu().clone()))
    generated_at=[]; sampling_start=None; completed_at=None
    t0=time.perf_counter()
    report['mode']='cuda_research' if a.cuda else 'cpu_simulation'
    provenance=qwen4_run_provenance(torch,report['mode'],device,decision.executor,decision.prefill,
                                    decision.decode,'tools/qwen4_streaming_research.py')
    report['provenance']=provenance
    binding=None
    try:
        with Qwen4TextTensorStore(root,cfg) as store:
            binding=binding_cls(cfg,store,budget,device=device,top_k=min(10,c['vocab_size']),
                               trace=trace if a.trace else None,logits_sink=None if a.timing else record)
            if a.transfer_ledger:
                from layer_streaming.qwen4_transfer_ledger import TransferLedger
                binding._transport.ledger=TransferLedger(binding._transport.mode,output=a.output,
                                                         detail=not a.timing)
            if a.forced_continuation is not None:
                # Same executor, page transactions and completion proofs as scheduler.
                # Teacher forcing alone bypasses scheduler sampling, reported explicitly.
                st=binding.create_request(len(ids)+len(suffix),1)
                item=SimpleNamespace(request_id=1,state=st)
                if explicit_chunks:
                    full=ids+suffix
                    cursor=0; sequence=[]
                    for n in explicit_chunks:
                        sequence.append(full[cursor:cursor+n]);cursor+=n
                else:
                    sequence=[ids[i:i+a.prefill_chunk] for i in range(0,len(ids),a.prefill_chunk)]
                    sequence.extend([t] for t in suffix)
                for span in sequence:
                    start=st.sequence_length
                    item.transfer_phase=('prefill' if start+len(span)<=len(ids) else
                                         'decode' if start>=len(ids) else 'mixed')
                    binding.run_hybrid_work_item([item],[span],[tuple(range(start,start+len(span)))])
                binding.release(st)
                binding.close()
                report['sampling']='teacher_forced_direct_same_binding'
            else:
                from layer_streaming.batch_scheduler import ContinuousBatchScheduler
                from layer_streaming.chat import SamplingConfig
                sched=ContinuousBatchScheduler(None,binding,binding,max_active=1,max_batch_size=1,
                                      prefill_chunk_tokens=a.prefill_chunk,max_context_tokens=a.context,
                                      hybrid_binding=binding,hybrid_mode='research')
                sampling_start=time.perf_counter()
                req=sched.submit(1,ids,SamplingConfig(max_new_tokens=a.max_new_tokens,top_k=1,
                                      temperature=0.0),eos_token_ids=eos)
                try:
                    while req.status not in ('finished','cancelled'):
                        previous=len(req.generated)
                        sched.step()
                        if len(req.generated)!=previous:
                            if len(req.generated)!=previous+1:
                                raise RuntimeError('expected one B1 token per emission')
                            generated_at.append(time.perf_counter())
                    if req.status!='finished':
                        raise RuntimeError('request did not finish')
                    generated=list(req.generated)
                    # Do not cut off elapsed time before the binding proves completion.
                    binding.quiesce()
                    completed_at=time.perf_counter()
                    sched.retire(1)
                finally:
                    sched.close()
                report['sampling']='greedy_scheduler_B1'
            report['resources']=binding.coordinator.snapshot()
            report['physical_pages']=binding.pool.snapshot()
            if binding._transport.ledger is not None:
                report['transfer_ledger']=binding._transport.ledger.summary()
            report['transfer_counters']=dict(binding._transport.counters)
            report['transfer_by_layer']={str(k):dict(v) for k,v in binding._transport.by_layer.items()}
        if budget.transfer.resident_head_tiles:
            report['head_residency']=binding._transport.head_snapshot()
        if binding._transport.ledger is not None:
            binding._transport.ledger.require_valid()
            if not a.timing:
                report["transfer_artifacts_sha256"]={name:sha256(a.output/name)
                    for name in ("transfers.jsonl","bytes_by_step.csv")}
        if checkpoint_identity(root)!=identity:
            raise RuntimeError('checkpoint identity changed during execution')
        if a.timing:
            if (not generated or len(generated)!=len(generated_at) or
                    report['resources']['owners'] or report['resources']['quarantined'] or
                    report['physical_pages']['allocated_pages'] or report['physical_pages']['owners'] or
                    report['physical_pages']['pending'] or any(report['resources']['used'].values()) or report['physical_pages']['quarantined']):
                raise RuntimeError('missing generation/completion/cleanup proof')
            intervals=[v-u for u,v in zip(generated_at,generated_at[1:])]
            report['timing']={'scope':'single_B1_request_after_instance_init',
                'cold_setup_seconds':sampling_start-process_start,
                'TTFT_seconds':generated_at[0]-sampling_start,
                'inter_token_seconds':intervals,
                'TPOT_seconds':sum(intervals)/len(intervals) if intervals else None,
                'request_to_complete_seconds':completed_at-sampling_start,
                'output_tokens':len(generated),'repeats':1,'stability':'insufficient_samples',
                'evidence':'cpu_simulation_only' if a.simulate else 'hardware_observation_unqualified'}
        else:
            if not raw or pos!=list(range(len(pos))):
                raise RuntimeError('missing, reordered or repeated output positions')
            trace_digests={name:sha256(a.output/name) for name in trace_files}
            torch.save({'logits':torch.cat(raw,dim=1),'input_ids':ids,'forced_continuation':suffix,
                        'generated_ids':generated,'positions':pos,'chunks':chunk_lengths,
                        'sampling':report['sampling'],'max_new_tokens':a.max_new_tokens,'eos_ids':eos,
                        'identity':identity,'trace_layer_types':list(c['layer_types']),
                        'trace_scope':'full' if a.trace else 'none',
                        'trace_digests':trace_digests,'provenance':provenance},a.output/'raw_logits.pt')
            if a.trace:
                report['trace_step_files']=trace_files
                report['trace_sha256']=trace_digests
            report['raw_rows']=len(pos)
            report['raw_sha256']=sha256(a.output/'raw_logits.pt')
            report['elapsed_seconds']=time.perf_counter()-t0
            report['elapsed_scope']='diagnostic_includes_artifact_IO_not_performance'
        report['generated_ids']=generated
        report['host_peak_rss_kib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        report['timing_includes_raw_logits_copy']=not a.timing
        report['GPU']='EXECUTED_UNQUALIFIED' if a.cuda else 'GPU_NOT_RUN'
        if a.cuda:
            report['allocator_peak_allocated_bytes']=torch.cuda.max_memory_allocated(device)
            report['allocator_peak_reserved_bytes']=torch.cuda.max_memory_reserved(device)
        _write_json(a.output/'report.json',report)
        return 0
    except BaseException as exc:
        report['error']=repr(exc)
        if binding is not None:
            if budget.transfer.resident_head_tiles:
                report['head_residency']=binding._transport.head_snapshot()
            if binding._transport.ledger is not None:
                report['transfer_ledger']=binding._transport.ledger.summary()
            report['transfer_counters']=dict(binding._transport.counters)
            report['resources']=binding.coordinator.snapshot()
            report['physical_pages']=binding.pool.snapshot()
        _write_json(a.output/'failed.json',report)
        raise


if __name__=='__main__':
    raise SystemExit(main())
