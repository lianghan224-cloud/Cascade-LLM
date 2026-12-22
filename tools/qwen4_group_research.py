"""Offline-only Qwen4 group research runner. No production admission or implicit provider."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint",type=Path,required=True)
    ap.add_argument("--device",required=True,help="sim or explicit cuda:N (never substituted)")
    action=ap.add_mutually_exclusive_group(required=True)
    action.add_argument("--plan-only",action="store_true")
    action.add_argument("--execute",action="store_true")
    ap.add_argument("--width",type=int,required=True)
    ap.add_argument("--max-live",type=int)
    ap.add_argument("--max-batch-tokens",type=int)
    ap.add_argument("--prompt-ids",action="append",help="repeat for each request, comma-separated IDs")
    ap.add_argument("--max-new-tokens",type=int,default=3)
    ap.add_argument("--output",type=Path)
    ap.add_argument("--context",type=int,default=128)
    ap.add_argument("--prefill",type=int,default=32)
    ap.add_argument("--page-size",type=int,default=16)
    ap.add_argument("--head-rows",type=int,default=4096)
    ap.add_argument("--slots",type=int,choices=(1,2),default=2)
    ap.add_argument("--host-mib",type=int,default=131072)
    ap.add_argument("--pinned-mib",type=int,default=512)
    ap.add_argument("--device-mib",type=int,default=24576)
    ap.add_argument("--workspace-mib",type=int,default=1024)
    ap.add_argument("--safety-mib",type=int,default=1024)
    ap.add_argument("--transfer-ledger",action="store_true")
    a=ap.parse_args(argv)

    from layer_streaming.backend_plan import resolve_backend_plan
    from layer_streaming.qwen4_streaming_binding import plan_streaming,MIB,require_cuda_research_build
    from layer_streaming.qwen4_text_weights import Qwen4TextTensorStore,preflight_qwen4_text_checkpoint
    root=a.checkpoint.resolve(strict=True)
    cfg=json.loads((root/"config.json").read_text())
    route="qwen4_hybrid_qsa_paged"
    decision=resolve_backend_plan(cfg,"qwen4_private_group",device=a.device,plan_only=a.plan_only,
                                  width=a.width,prefill=route,decode=route).require()
    budget=plan_streaming(cfg,max_batch_requests=a.width,max_live_requests=a.max_live,
             max_batch_tokens=a.max_batch_tokens,max_context=a.context,max_prefill=a.prefill,
             page_size=a.page_size,head_rows=a.head_rows,slots=a.slots,prefetch=(a.slots==2),
             host_budget=a.host_mib*MIB,pinned_budget=a.pinned_mib*MIB,device_budget=a.device_mib*MIB,
             workspace_bytes=a.workspace_mib*MIB,safety_bytes=a.safety_mib*MIB)
    decision=decision.with_hybrid_budget(budget)
    meta=preflight_qwen4_text_checkpoint(root,cfg)
    report=dict(backend_plan=decision.as_dict(),budget=budget.as_dict(),metadata=meta,numeric="NOT_COMPARED",
                production_qualified=False,gpu="NOT_RUN",mode="plan_only")
    if a.execute:
        import torch
        from layer_streaming.batch_scheduler import ContinuousBatchScheduler
        from layer_streaming.chat import SamplingConfig
        from layer_streaming.qwen4_text_cpu import _config
        from layer_streaming.qwen4_transfer_ledger import TransferLedger
        rows=[tuple(int(x) for x in prompt.split(",")) for prompt in (a.prompt_ids or ())]
        c=_config(cfg)
        if (not rows or a.output is None or a.max_new_tokens<1 or any(not row or len(row)>a.prefill
            or len(row)+a.max_new_tokens>a.context or any(x<0 or x>=c["vocab_size"] or x in c["forbidden_ids"]
            for x in row) for row in rows)):
            raise ValueError("execution needs new output directory and valid full prompts within budgets")
        available=next(int(line.split()[1])*1024 for line in Path("/proc/meminfo").read_text().splitlines()
                       if line.startswith("MemAvailable:"))
        budget.check_host_capacity(simulate=a.device=="sim",available=available)
        if a.device!="sim":
            require_cuda_research_build()
            free,total=torch.cuda.mem_get_info(torch.device(a.device))
            ceiling=min(free,total,budget.device_budget)
            if ceiling<budget.device_required: raise ValueError("actual GPU memory below sealed plan")
            torch.cuda.set_per_process_memory_fraction((ceiling-budget.safety_bytes)/total,device=a.device)
        a.output.mkdir(parents=True,exist_ok=False)
        with Qwen4TextTensorStore(root,cfg) as store:
            b=decision.factory()(cfg,store,budget,device=a.device,backend_plan=decision,top_k=1)
            schedule=None
            try:
                schedule=ContinuousBatchScheduler(None,b,b,max_queued=len(rows),max_active=budget.max_live_requests,
                         max_batch_size=a.width,prefill_chunk_tokens=a.prefill,max_context_tokens=a.context,
                         hybrid_binding=b,hybrid_mode="research")
                if a.transfer_ledger: b._transport.ledger=TransferLedger(b._transport.mode,output=a.output,detail=True)
                sampling=SamplingConfig(max_new_tokens=a.max_new_tokens,top_k=1,temperature=0)
                reqs=[schedule.submit(i,row,sampling) for i,row in enumerate(rows)]
                with (a.output/"work_items.jsonl").open("x") as out:
                    while any(r.status!="finished" for r in reqs):
                        schedule.step()
                        out.write(json.dumps(asdict(b.last_group))+"\n")
                b.require_diagnostics()
                report.update(mode="cpu_sim" if a.device=="sim" else "cuda_research",
                              gpu="NOT_RUN" if a.device=="sim" else "EXECUTED_NOT_QUALIFIED",
                              completed_steps=b.completed_groups,generated=[list(r.generated) for r in reqs],
                              state=b.coordinator.snapshot(),pages=b.pool.snapshot())
                if b._transport.ledger is not None:
                    b._transport.ledger.require_valid()
                    report["ledger"]=b._transport.ledger.summary()
            finally:
                if schedule is not None: schedule.close()
                else: b.close()
        (a.output/"report.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,sort_keys=True))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
