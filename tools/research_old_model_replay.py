#!/usr/bin/env python3
"""Re-run old Native model profiles with actual batch width and raw logits.

No CUDA in --plan-only or --reference-only; real execution is explicit.
Default inputs are deterministic NEW witnesses, not the unavailable old raw
receipt. Supply --samples for the original prompt IDs when available.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import threading
import time


PROFILES={
    'llama':('Llama-3.1-8B-Instruct','native_flash_sdpa_decode_b2_2k_serial_attention',2048,258,(2,)),
    'qwen3':('Qwen3-8B','native_flash_sdpa_decode_b4_short',64,16,(2,4)),
    'olmoe':('OLMoE-1B-7B-0924','native_flash_sdpa_decode_mha_serial_rows',64,8,(2,)),
}


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',choices=PROFILES,required=True)
    p.add_argument('--models-root',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    m=p.add_mutually_exclusive_group(required=True)
    m.add_argument('--plan-only',action='store_true')
    m.add_argument('--reference-only',action='store_true')
    m.add_argument('--cuda-execute',action='store_true')
    p.add_argument('--reference',type=Path,help='independent HF raw output')
    p.add_argument('--reference-gpu',action='store_true',help='explicitly run HF reference on cuda:0; only with --reference-only')
    p.add_argument('--reference-attn',choices=('eager','sdpa'),default='eager')
    p.add_argument('--samples',type=Path,help='JSON array with prompt ID arrays, length max required batch width')
    p.add_argument('--timeout',type=float,default=300)
    return p


def _check_returned_path(row, route, phase, provider):
    """Read the implementation's returned metrics, independently of dispatcher intent."""
    width = row.get('work_item_width')
    if (row.get('returned_provider') != provider or type(width) is not int or width < 1
            or row.get('returned_phase') != ('decode' if phase == 'decode' else 'prefill')):
        raise ValueError('missing or contradictory returned provider, phase or width')
    leaf = row.get('actual_attention_provider')
    if phase == 'full_prefill':
        if leaf != provider or width != 1:
            raise ValueError('unexpected G1 Prefill implementation or width')
        return
    from layer_streaming.attention.paged.native_flash_sdpa import (
        NATIVE_FLASH_SDPA_DECODE, NATIVE_FLASH_SDPA_DECODE_2K, NATIVE_FLASH_SDPA_MHA_DECODE, OP_NAME)
    from layer_streaming.attention.paged.native_flash_sdpa_b2 import NAME as B2, VARLEN_OP
    single = {PROFILES['llama'][1]: NATIVE_FLASH_SDPA_DECODE_2K,
              PROFILES['qwen3'][1]: NATIVE_FLASH_SDPA_DECODE,
              PROFILES['olmoe'][1]: NATIVE_FLASH_SDPA_MHA_DECODE}[route]
    if width == 1:
        wanted = (single, 'planned_native_singleton', OP_NAME, 1)
    elif route == PROFILES['qwen3'][1] and width in (2, 4):
        wanted = (B2 if width == 2 else route, f'native_packed_varlen_b{width}', VARLEN_OP, 1)
    elif width == 2 and route in (PROFILES['llama'][1], PROFILES['olmoe'][1]):
        tick = 'native_serial_attention_b2_2k' if route == PROFILES['llama'][1] else 'native_serial_rows_b2'
        wanted = (single, tick, OP_NAME, 2)
    else:
        raise ValueError('unadmitted G1 decode width')
    if (type(row.get('attention_operator_calls')) is not int
            or type(row.get('attention_batch_size')) is not int or row['attention_batch_size'] != width
            or (leaf, row.get('native_tick'), row.get('native_op'), row['attention_operator_calls']) != wanted):
        raise ValueError('unexpected physical decode provider, operator or call count')


def verify_route_ledger(stats, route, *, require_cuda=False, scheduled_calls=None, scheduled_widths=None):
    """Reconcile successful dispatch with independent completed calls, by phase."""
    from collections import Counter
    ledger = stats.get('actual_attention_execution_summary')
    routing = stats.get('provider_routing_summary')
    if not all(isinstance(x, dict) and x.get('schema_version') == 2 for x in (ledger, routing)):
        raise ValueError('missing or legacy actual provider ledger')
    if route not in {spec[1] for spec in PROFILES.values()}:
        raise ValueError('not a bound G1 Native replay profile')
    if any(ledger.get(k) != 0 for k in ('fallback_calls', 'failed_calls', 'pending_calls', 'unresolved_error_calls')):
        raise ValueError('fallback, failure or completion uncertainty in actual attention')
    if routing.get('fallback_calls') != 0 or routing.get('reference_fallback_calls') != 0:
        raise ValueError('unexpected provider fallback')

    # All three G1 replay profiles admit only full Prefill and Decode. Provider
    # names alone are insufficient: check workload, selected bundle, engine, mode.
    expected = {'full_prefill': ('gather_sdpa_prefill', 'configured_prefill'),
                'decode': (route, 'native_decode')}
    sources = ('cuda_event',) if require_cuda else ('cpu_return', 'cuda_event')

    def phase_counts(summary, rows_key, *, completed):
        rows = summary.get(rows_key)
        if not isinstance(rows, list) or not rows:
            raise ValueError('missing phase evidence: ' + rows_key)
        totals = Counter()
        for row in rows:
            if not isinstance(row, dict):
                raise ValueError('malformed route row')
            phase = row.get('workload')
            count = row.get('count')
            if (phase not in expected or type(count) is not int or count <= 0
                    or row.get('is_reference') is not False or row.get('requested') != route
                    or row.get('fallback_reason', 'missing') is not None):
                raise ValueError('missing, unplanned or reference phase')
            provider, selection = expected[phase]
            engine_key = 'engine' if completed else 'attention_backend'
            if (row.get('selected') != provider or row.get(engine_key) != provider
                    or row.get('selection_mode') != selection):
                raise ValueError('planned and observed phase providers differ')
            if completed:
                _check_returned_path(row, route, phase, provider)
            if completed and (row.get('status') != 'completed'
                    or row.get('execution_path') != 'paged_dispatcher'
                    or row.get('error', 'missing') is not None
                    or row.get('completion_source') not in sources):
                raise ValueError('missing completed phase receipt')
            totals[phase] += count
        if set(totals) != set(expected) or sum(totals.values()) != summary.get('total_calls'):
            raise ValueError('missing phase or inconsistent total')
        return totals

    routed = phase_counts(routing, 'decisions', completed=False)
    if routed != phase_counts(ledger, 'executions', completed=True):
        raise ValueError('route and completed call counts differ per phase')
    if scheduled_calls is not None and dict(routed) != scheduled_calls:
        raise ValueError('ledger differs from independently scheduled layer calls')
    if scheduled_widths is not None:
        widths = Counter()
        for row in ledger['executions']:
            widths[(row['workload'], row['work_item_width'])] += row['count']
        if dict(widths) != dict(scheduled_widths):
            raise ValueError('completed layer-call width distribution differs from schedule')
    return ledger, routing


def load_reference(path, *, model, prompts, count, identity, attention, vocab_size):
    import torch
    from tools.qwen4_artifact_identity import sha256
    ref=torch.load(path,map_location='cpu',weights_only=True)
    if (ref.get('producer')!='transformers.independent_greedy' or ref.get('model')!=model
            or ref.get('checkpoint_identity')!=identity or ref.get('prompts')!=prompts
            or ref.get('recorded_steps')!=count or ref.get('dtype')!='bfloat16'
            or ref.get('attn_implementation')!=attention or ref.get('device') not in ('cpu','cuda:0')
            or not isinstance(ref.get('torch'),str) or not ref['torch']
            or not isinstance(ref.get('transformers'),str) or not ref['transformers']
            or not isinstance(ref.get('reference'),list) or len(ref['reference'])!=len(prompts)):
        raise ValueError('reference input, checkpoint or producer mismatch')
    for r in ref['reference']:
        rows=r['logits']
        if (rows.dtype!=torch.float32 or rows.shape!=(count,vocab_size) or not rows.isfinite().all()
                or r['token_ids']!=rows.argmax(-1).tolist()):
            raise ValueError('reference lacks a complete finite free-greedy trajectory')
    return ref,sha256(path)


def main(argv=None):
    a=parser().parse_args(argv)
    if a.reference_gpu and not a.reference_only:
        raise ValueError('--reference-gpu requires --reference-only')
    name,route,cap,pages,widths=PROFILES[a.model]
    checkpoint=a.models_root/name
    from tools.qwen4_artifact_identity import checkpoint_identity
    identity=checkpoint_identity(checkpoint)
    vocab_size=json.loads((checkpoint/'config.json').read_text())['vocab_size']
    if a.samples:
        prompts=json.loads(a.samples.read_text())
        source='user_supplied_frozen_ids'
    else:
        lens=[2048,2047] if a.model=='llama' else ([11,12,13,14] if a.model=='qwen3' else [11,12])
        prompts=[[17+(i%23) for i in range(n)] for n in lens]
        source='new_deterministic_witness_not_historical'
    count=3 if a.model=='llama' else 8
    if len(prompts)!=max(widths) or any(not v or len(v)>cap or any(type(i) is not int or i<0 for i in v) for v in prompts):
        raise ValueError('incorrect prompt shape for selected Native profile')
    # Llama provider reservation ceiling 2051; short routes <=64 visible.
    if any(len(s)+count>(2051 if a.model=='llama' else 64) for s in prompts):
        raise ValueError('prompt+generation exceeds Native reservation')
    common=['--checkpoint',str(checkpoint),'--mode','single','--device','cuda',
            '--native-phased-decode',route,'--kv-prefill-backend','gather_sdpa_prefill',
            '--max-active',str(max(widths)),'--max-batch-size',str(max(widths)),
            '--prefill-chunk-tokens',str(cap),'--page-count',str(pages),
            '--safety-margin-mib','1024','--pinned-budget-mib','512',
            '--host-budget-mib','131072','--port','0']
    common+=['--gpu-memory-budget-mib','22528'] if a.model=='olmoe' else ['--gpu-weight-budget-mib','4096']
    a.output.mkdir(parents=True,exist_ok=False)
    receipt={'checkpoint_identity':identity,'model':a.model,'checkpoint':str(checkpoint),'samples':prompts,
             'input_source':source,'generation_tokens':count,'route':route,
             'widths_required':widths,'runtime_argv':common,'GPU':'GPU_NOT_RUN','numeric':'NOT_RUN'}
    def save():
        (a.output/'report.json').write_text(json.dumps(receipt,indent=2,sort_keys=True)+'\n')
    save()
    if a.plan_only:
        from contextlib import redirect_stdout
        from tools.serve_gloo_pp_cpu import main as serve
        with (a.output/'plan.json').open('w') as f,redirect_stdout(f):
            serve(common+['--plan-only'])
        return 0
    import torch
    if a.reference_only:
        # Independent Transformers CPU, never imports Cascade model math.
        import transformers
        from transformers import AutoModelForCausalLM
        ref_device='cuda:0' if a.reference_gpu else 'cpu'
        hf=AutoModelForCausalLM.from_pretrained(checkpoint,local_files_only=True,
                      torch_dtype=torch.bfloat16,attn_implementation=a.reference_attn,device_map=ref_device).eval()
        refs=[]
        with torch.inference_mode():
            for ids in prompts:
                seq=torch.tensor([ids],dtype=torch.long,device=ref_device)
                rows=[]; tokens=[]; past=None
                for _ in range(count):
                    out=hf(input_ids=seq,past_key_values=past,use_cache=True)
                    past=out.past_key_values
                    row=out.logits[0,-1].float().cpu()
                    rows.append(row)
                    token=int(row.argmax())
                    tokens.append(token)
                    seq=torch.tensor([[token]],dtype=torch.long,device=ref_device)
                refs.append({'token_ids':tokens,'logits':torch.stack(rows)})
        if checkpoint_identity(checkpoint)!=identity:
            raise ValueError('checkpoint changed during reference generation')
        torch.save({'producer':'transformers.independent_greedy','model':a.model,'checkpoint_identity':identity,
                    'recorded_steps':count,'dtype':'bfloat16','transformers':str(transformers.__version__),'prompts':prompts,'reference':refs,'device':ref_device,
                    'attn_implementation':a.reference_attn,'torch':str(torch.__version__)},a.output/'hf_reference.pt')
        receipt['numeric']='HF_INDEPENDENT_REFERENCE_ONLY'
        receipt['reference_device']=ref_device
        receipt['reference_attn']=a.reference_attn
        receipt['GPU']='REFERENCE_EXECUTED' if a.reference_gpu else 'GPU_NOT_RUN'
        save()
        return 0
    hf=None
    if a.reference:
        hf,receipt['reference_sha256']=load_reference(a.reference,model=a.model,prompts=prompts,count=count,
                            identity=identity,attention=a.reference_attn,vocab_size=vocab_size)
        receipt['reference_provenance']={k:hf[k] for k in ('producer','torch','transformers','device','attn_implementation','dtype')}
    from tools.serve_gloo_pp_cpu import main as serve
    from tools.replay_validation_service import replay_one
    from layer_streaming import batch_scheduler
    original=batch_scheduler.run_batch_work_item
    rows={}; calls=[]; current=[]; failures=[]; responses={}; thread=[]
    def observer(logits):
        current.append(logits.detach().float().cpu().clone())
    def wrapped(executor,runtime,request_ids,token_ids,positions):
        meta = getattr(executor.kv_cache, 'work_item_meta', None)
        if meta is None or meta.phase not in ('prefill', 'decode'):
            raise RuntimeError('missing scheduler phase at replay entry')
        current.clear()
        result=original(executor,runtime,request_ids,token_ids,positions)
        if len(current)!=1 or current[0].shape[0]!=1 or current[0].shape[1]!=len(request_ids):
            raise RuntimeError('unmapped raw selected-logits rows')
        for i,rid in enumerate(request_ids):
            rows.setdefault(rid,[]).append(current[0][0,i])
        calls.append({'phase':meta.phase,'request_ids':list(request_ids),'lengths':[len(t) for t in token_ids],
                      'positions':[list(p) for p in positions]})
        return result
    def listening(server,service):
        service.scheduler.executor.logits_observer=observer
        batch_scheduler.run_batch_work_item=wrapped
        def client():
            url='http://127.0.0.1:'+str(server.server_port)+'/v1/generate'
            def one(rid,i):
                return replay_one(url,{'id':i,'input_ids':prompts[i]},rid,seed=20261221,
                        max_new_tokens=count,eos_ids=[],timeout=a.timeout,cancel_after_first=False)
            try:
                groups=[]
                rid=0
                for i in range(len(prompts)):
                    rid+=1
                    responses[rid]=one(rid,i)
                groups.append(('serial',list(range(1,rid+1))))
                for width in widths:
                    start=rid+1
                    with ThreadPoolExecutor(max_workers=width) as pool:
                        fs=[pool.submit(one,start+i,i) for i in range(width)]
                        for i,f in enumerate(fs): responses[start+i]=f.result()
                    rid+=width
                    groups.append(('burst'+str(width),list(range(start,rid+1))))
                receipt['groups']=groups
                receipt['service_cleanup_errors']=list(service.cleanup_errors)
                receipt['service_peak_batch_width']=service.peak_batch_width
                kv=service.scheduler.kv_runtime
                kv.quiesce()
                stats=kv.profile_stats()
                receipt['actual_attention_ledger']=stats.get('actual_attention_execution_summary')
                receipt['actual_provider_routing']=stats.get('provider_routing_summary')
                from collections import Counter
                planned_widths = Counter()
                for call in calls:
                    phase = {'prefill': 'full_prefill', 'decode': 'decode'}[call['phase']]
                    planned_widths[(phase, len(call['request_ids']))] += kv.layer_count
                receipt['scheduled_attention_by_phase_width'] = [
                    {'workload': phase, 'work_item_width': width, 'layer_calls': n}
                    for (phase, width), n in sorted(planned_widths.items())]
                verify_route_ledger(stats, route, require_cuda=True, scheduled_widths=planned_widths)
                receipt['kv_pool_allocated_pages']=stats['kv_pool_allocated_pages']
                receipt['active_requests']=stats['active_requests']
                if stats['kv_pool_allocated_pages'] or stats['active_requests']:
                    raise RuntimeError('KV resources not released after replay')
            except BaseException as e: failures.append(repr(e))
            finally: server.shutdown()
        t=threading.Thread(target=client); thread.append(t); t.start()
    try:
        serve(common,on_listening=listening)
        for t in thread:t.join()
    finally:
        batch_scheduler.run_batch_work_item=original
        torch.save({'checkpoint_identity':identity,'model':a.model,'prompts':prompts,'responses':responses,'raw_rows':rows,'calls':calls},a.output/'raw_replay.pt')
        receipt['GPU']='EXECUTED_UNQUALIFIED'
        receipt['errors']=failures
        receipt['actual_decode_widths']=sorted(set(len(c['request_ids']) for c in calls
                                                   if c['phase'] == 'decode'))
        save()
    if failures or not responses or any(r['status']!='finished' or len(r['token_ids'])!=count for r in responses.values()):
        raise RuntimeError('incomplete real replay')
    if any(len(rows.get(rid,[]))!=count for rid in responses):
        raise RuntimeError('missing raw selected-logits steps')
    actual=set(receipt['actual_decode_widths'])
    if not set(widths)<=actual:
        raise RuntimeError('required actual decode widths not observed')
    serial={i:torch.stack(rows[i+1]) for i in range(len(prompts))}
    mismatches=[]
    for rid,r in responses.items():
        i=int(r['sample_id'])
        x=torch.stack(rows[rid])
        if not torch.equal(x,serial[i]):mismatches.append(rid)
    receipt['B1_bitwise_mismatched_requests']=mismatches
    if a.reference:
        if checkpoint_identity(checkpoint)!=identity:
            raise ValueError('checkpoint changed during Cascade execution')
        if hf['prompts']!=prompts or len(hf['reference'])!=len(prompts):
            raise ValueError('reference input mismatch')
        bad=[]
        for rid,r in responses.items():
            ref=hf['reference'][int(r['sample_id'])]
            y=ref['logits']; x=torch.stack(rows[rid])
            if (x.shape!=y.shape or not torch.isfinite(x).all() or not torch.isfinite(y).all()
                or not bool(((x-y).abs()<=.05+.05*y.abs()).all())
                or not torch.equal(x.topk(10).indices,y.topk(10).indices)
                or r['token_ids']!=ref['token_ids']): bad.append(rid)
        receipt['HF_failed_requests']=bad
        receipt['numeric']='PASS' if not bad and not mismatches else 'FAIL'
    else: receipt['numeric']='NO_INDEPENDENT_REFERENCE'
    save()
    if mismatches or receipt['numeric']!='PASS':
        raise RuntimeError('strict gate not passed; see retained report')
    return 0


if __name__=='__main__':
    raise SystemExit(main())
