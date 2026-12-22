"""Join an independent reference only under matched immutable inputs, actual tensors, hardware and timing."""
from .d3_capture import workload
from .d3_score import score,summarize,validate_trial,output

def compare(receipts,external):
    s=score(receipts); ident=s["identity"]; e=external; reasons=[]
    if e.get("status")!="executed":reasons.append("external failed/OOM; inspect raw error")
    if e.get("scope")!="http_sse_delivery_from_concurrent_clients":reasons.append("timing boundary differs")
    if e.get("device_mode")!=ident["device_type"] or e.get("card")!=ident["card"]:reasons.append("device/physical card differs")
    if e.get("manifest_sha256")!=ident["manifest_sha256"] or e.get("workload_sha256")!=s["workload_sha256"]:
        reasons.append("manifest or workload identity differs")
    if not ident["weights"].get("logical_content_sha256") or e.get("logical_content_sha256")!=ident["weights"].get("logical_content_sha256"):
        reasons.append("actual tensor/dtype binding is unverified or unequal")
    if not ident.get("torch") or e.get("torch")!=ident["torch"]:reasons.append("Torch versions differ")
    if len(set(e.get("independent_process_ids",[])))<3 or len(e.get("trials",[]))<3:reasons.append("independent repeats insufficient")
    if ident["device_type"]=="cuda":
        declared=(ident.get("entry_identity") or {}).get("configured_limits",{})
        if declared.get("gpu_weight_budget_mib")!=e.get("gpu_budget_mib") or declared.get("host_budget_mib")!=e.get("host_budget_mib"):
            reasons.append("different or unspecified GPU weight and host budgets")
    if not reasons:
        req=workload(receipts[0]["workload"]);ref=output(receipts[0]["trial"])
        for t in e["trials"]+e["warmups"]:
            try:validate_trial(t,req)
            except (ValueError,KeyError,TypeError) as err:reasons.append(str(err));break
            if output(t)!=ref:reasons.append("token trajectory differs");break
    if reasons:return {"status":"incomparable","reasons":reasons}
    return {"status":"matched_cpu_observation" if ident["device_type"]=="cpu" else "matched_card_observation",
      "scope":"same offered concurrent HTTP; external HF model admission serialized; placement reported separately",
      "external":summarize(e["trials"]),"cascade":s["by_arm"],"external_device_map":e["placement"],
      "note":"does not qualify independent full-logit correctness, PCIe or a batch speedup claim"}

