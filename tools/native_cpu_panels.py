"""Reproducible tiny BF16 controls. A CPU scheduler run gives no CUDA qualification."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
from types import SimpleNamespace

import torch
import transformers as hf
from tools.release_d2_capture import hf_capture, run_scheduler
from tools.release_d2_evidence import case_check, check_ordinary_projection, grade_numbers, demand

ARMS = ("hf", "teacher", "serial1", "serial2", "free")
MODELS = ("Llama", "Qwen3")
PROVIDER = "legacy_gather_sdpa_reference"


LAYER_KEYS = ("embedding", *(f"{i}.{name}" for i in range(2)
              for name in ("attention", "attention_hidden", "mlp", "hidden")), "final_norm")


class LayerRows:
    """Only the tiny diagnostic keeps detached copies. No model hook in normal service."""
    layer = None

    def __init__(self):
        self.rows = {}

    def row(self, name, tensor, layer=None):
        from tools.native_trace_io import snapshot
        key = name if layer is None else f"{layer}.{name}"
        self.rows.setdefault(key, []).append(snapshot(tensor))

    def cascade(self, name, layer, value):
        if name != "logits":
            self.row(name, value[0], layer)


def align_layers(stages, calls):
    """Join each actual packed model invocation to its request and absolute position."""
    demand(set(stages) == set(LAYER_KEYS) and calls, "incomplete layer inventory")
    result = {}
    for key, steps in stages.items():
        demand(len(steps) == len(calls), f"missing layer step {key}")
        for call, packed in zip(calls, steps):
            cursor = 0
            for owner, pos in zip(call["owners"], call["positions"], strict=True):
                rows = result.setdefault(owner, {}).setdefault(key, [])
                start = sum(len(x) for x in rows)
                demand(pos and pos == list(range(start, start+len(pos))), f"layer offset {owner} {key}")
                rows.append(packed[cursor:cursor+len(pos)])
                cursor += len(pos)
            demand(cursor == len(packed), f"layer width {key}")
    return {owner: {k: torch.cat(v) for k,v in stages.items()} for owner, stages in result.items()}


def compare_layers(reference, observed, *, differences=None):
    from tools.qualify_generic_decode import bitwise_equal
    demand(reference and reference.keys() == observed.keys(), "different layer owners")
    for owner, stages in reference.items():
        demand(stages.keys() == observed[owner].keys() == set(LAYER_KEYS), "missing layer")
        for key in LAYER_KEYS:
            x, y = stages[key], observed[owner][key]
            demand(x.shape == y.shape and x.dtype == y.dtype and len(x), "layer geometry")
            if not bitwise_equal(x,y):
                if differences is None:
                    raise ValueError(f"layer divergence {owner} {key}")
                diff = x.contiguous().view(torch.uint8) != y.contiguous().view(torch.uint8)
                rows = diff.reshape(len(x),-1).any(dim=1)
                differences.append(dict(owner=owner,stage=key,unequal_rows=int(rows.sum()),
                                        first_position=int(rows.nonzero()[0,0]),
                                        max_abs=float((x.float()-y.float()).abs().max())))
    return {owner: len(stages["embedding"]) for owner,stages in reference.items()}


def hf_layers(model, case, baseline):
    from contextlib import ExitStack
    from tools.native_trace_hf import hooks
    from tools.qualify_generic_decode import bitwise_equal
    layers = LayerRows()
    with ExitStack() as stack:
        hooks(stack, model, layers)
        hooked = hf_capture(model, case, "cpu")
    calls = []
    for row in case["requests"]:
        owner = row["id"]
        for arm in ("teacher", "free"):
            demand(bitwise_equal(baseline[arm][owner]["logits"],hooked[arm][owner]["logits"]),
                   "HF hook changed output")
        n = len(row["prompt_ids"])
        calls.append(dict(owners=[owner],positions=[list(range(n))]))
        for pos in range(n, n+len(row["forced_ids"])):
            calls.append(dict(owners=[owner],positions=[[pos]]))
    # HF captures the complete teacher trajectory first, followed by free.
    demand(all(len(v)==2*len(calls) for v in layers.rows.values()), "missing HF hook")
    return align_layers({k:v[:len(calls)] for k,v in layers.rows.items()},calls)


def panels():
    for name, lengths, forced, width, active, chunk, budget, seed in (
        ("primary", [16]*8, 32, 4, 4, 16, 64, 501),
        ("p128", [127,128,129], 3, 3, 3, 64, 192, 550),
        ("holdout", [65,97,130], 3, 3, 3, 64, 192, 91573),
        ("dynamic", [31,16,5,9,17,15,33,2], 12, 4, 6, 15, 24, 918),
    ):
        rng = random.Random(seed)
        requests = []
        for i, n in enumerate(lengths):
            prompt = [rng.randrange(1,82) for _ in range(n)]
            decode = [rng.randrange(1,82) for _ in range(forced)]
            if name == "p128":
                prompt = [(i*3+j*7+1)%81+1 for j in range(n)]
                decode = [15+i,29+i,12+i]
            requests.append(dict(id=str(i), prompt_ids=prompt, forced_ids=decode))
        assertions = dict(required_widths=[width], require_multi_prefill=True)
        if name == "dynamic":
            requests[0]["cancel_tick"] = 2
            requests[-1]["admit_tick"] = 3
            assertions.update(require_live_join=True, require_post_cancel=True, max_consecutive_prefills=6)
        if name in ("p128", "holdout"):
            assertions.update(require_q1_suffix=True, require_cross_page=True)
        case = dict(schema="cascade.d2.case.v1", case_id=name, panel="primary" if name=="primary" else "boundary",
                    limits=dict(max_active=active, max_batch_requests=width, max_batch_tokens=budget,
                                prefill_chunk_tokens=chunk, max_context_tokens=160, page_size=16, page_count=64),
                    requests=requests, assertions=assertions)
        case_check(case, 83)
        yield case


def create(path, name):
    torch.manual_seed(550)
    cfg = getattr(hf, name+"Config")(hidden_size=64, intermediate_size=128,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16, num_hidden_layers=2,
        vocab_size=83, max_position_embeddings=256, hidden_act="silu", tie_word_embeddings=False,
        sliding_window=None, use_sliding_window=False)
    getattr(hf, name+"ForCausalLM")(cfg).to(torch.bfloat16).eval().save_pretrained(path)


def candidate(model, case, arm, ordinary=False, *, provider=PROVIDER):
    from layer_streaming import ContinuousBatchScheduler
    from layer_streaming.llama31 import MATRIX_ORDER
    from layer_streaming.model_registry import resolve_model
    from layer_streaming.kv import PagedKVRuntime
    from layer_streaming.kv_policy import KVPolicy
    from tools.serve_gloo_pp_cpu import LocalBatchRuntime, Resident
    cfg = model.config
    lim = case["limits"]
    spec = resolve_model(cfg)
    declared = spec.adapter().declare_research_batch_model(cfg)
    cls = declared.dense_numerics.executor_type
    geometry = spec.family.dense_math.heads(cfg)
    weights = Resident(model.state_dict(), torch.device("cpu"))
    units = [SimpleNamespace(layer_index=i, operation=op)
             for i in range(cfg.num_hidden_layers) for op in MATRIX_ORDER]
    runtime = LocalBatchRuntime(SimpleNamespace(units=units), weights)
    runtime.max_work_item_requests = lim["max_batch_requests"]
    runtime.max_work_item_tokens = lim["max_batch_tokens"]
    with PagedKVRuntime(layer_count=cfg.num_hidden_layers, num_query_heads=geometry.query_heads,
            num_kv_heads=geometry.key_value_heads, head_dim=geometry.head_dim,
            page_count=lim["page_count"], page_size=lim["page_size"], device="cpu", dtype=torch.bfloat16,
            allow_reference=True, policy=KVPolicy(attention_backend=provider, page_size=lim["page_size"]),
            prefill_backend=provider) as kv:
        executor = cls(cfg, weights, kv_cache=kv, top_k=3, requestwise_linear=True)
        layers = None
        if not ordinary and arm in ("teacher","serial") and case["case_id"] in ("p128","holdout"):
            layers = LayerRows()
            executor.trace_callback = layers.cascade
        sched = ContinuousBatchScheduler.scheduled(kv, executor, runtime,
            max_active=lim["max_active"], max_batch_size=lim["max_batch_requests"],
            prefill_chunk_tokens=lim["prefill_chunk_tokens"], max_context_tokens=lim["max_context_tokens"])
        try:
            cap = run_scheduler(sched, case, arm, selected_only=ordinary)
            if layers is not None:
                cap["layer_rows"] = align_layers(layers.rows, cap["calls"])
            routes = kv.profile_stats()["actual_attention_execution_summary"]["executions"]
            demand(routes and all(x["engine"]==provider and x["status"]=="completed" for x in routes),
                   "unobserved or incorrect CPU attention route")
            cap["routes"] = routes
            return cap
        finally:
            sched.close()
            executor.close()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def worker(root, arm, provider):
    for name in MODELS:
        ckpt = root/name
        model = hf.AutoModelForCausalLM.from_pretrained(ckpt, local_files_only=True,
            torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cpu").eval()
        for c in json.loads((root/"cases.json").read_text()):
            key = name+"-"+c["case_id"]
            print(os.getpid(), arm, key, flush=True)
            if arm == "hf":
                cap = hf_capture(model, c, "cpu")
                if c["case_id"] in ("p128","holdout"):
                    cap["layer_rows"] = hf_layers(model,c,cap)
            else:
                cap = candidate(model,c,"serial" if arm.startswith("serial") else arm, provider=provider)
                if arm in ("teacher", "free"):
                    normal = candidate(model,c,arm,True,provider=provider)
                    cap["ordinary_rows"] = check_ordinary_projection(cap,normal)
                    cap["ordinary_control"] = normal
            torch.save(dict(data=cap, case=c, arm=arm, pid=os.getpid(), weights=sha(ckpt/"model.safetensors"),
                            config=sha(ckpt/"config.json")), root/(key+"-"+arm+".pt"))


def grade(root, provider):
    cases = json.loads((root/"cases.json").read_text())
    demand(cases == list(panels()),"frozen panel set changed")
    results = {}
    for name in MODELS:
        for case in cases:
            key = name+"-"+case["case_id"]
            data = {}
            pids = set()
            for arm in ARMS:
                r = torch.load(root/(key+"-"+arm+".pt"), weights_only=True, map_location="cpu")
                demand(r["arm"]==arm and r["case"]==case and r["weights"]==sha(root/name/"model.safetensors")
                       and r["config"]==sha(root/name/"config.json"),"arm or input identity")
                demand(type(r["pid"]) is int and r["pid"] > 0 and r["pid"] not in pids, "non-independent arm")
                pids.add(r["pid"])
                data[arm]=r["data"]
                if arm != "hf":
                    checks = [r["data"]]
                    if arm in ("teacher","free"):
                        checks.append(r["data"]["ordinary_control"])
                    for cap in checks:
                        routes=cap["routes"]
                        demand(cap["layers"]==2 and cap["kv_allocated_at_end"]==0 and
                               all(x["engine"]==provider and x["status"]=="completed" and
                                   x["fallback_reason"] is None and not x["error"] and
                                   type(x["count"]) is int and x["count"]>0 for x in routes)
                               and sum(x["count"] for x in routes)==2*len(cap["calls"]),
                               "missing CPU layer or foreign route")
            args = [data[a] for a in ("teacher","hf","serial1","serial2","free")]
            from tools.release_d2_evidence import independent_trajectory
            report = grade_numbers(case,*args)
            report["independent"] = independent_trajectory(case,*args,report)
            for arm in ("teacher","free"):
                control=data[arm]["ordinary_control"]
                check_ordinary_projection(data[arm], control)
            if case["case_id"] in ("p128","holdout"):
                diffs = {arm:[] for arm in ("teacher","serial1","serial2")}
                checks = {arm:compare_layers(data["hf"]["layer_rows"], data[arm]["layer_rows"],
                                             differences=diffs[arm]) for arm in diffs}
                report.update(hf_hook_parity=True, bitwise_layer_stages=LAYER_KEYS, layer_rows=checks,
                              layer_differences=diffs, layer_bitwise=not any(diffs.values()))
            report.update(scope="CPU_ONLY_TINY_BF16", provider=provider, torch=str(torch.__version__),
                          transformers=hf.__version__, cases_sha256=sha(root/"cases.json"))
            results[key] = report
            print(key,report["strict"],report["practical"],report["observations"]["teacher"],flush=True)
            (root/(key+".json")).write_text(json.dumps(report,indent=2,allow_nan=False))
    (root/"summary.json").write_text(json.dumps(results,indent=2,allow_nan=False))
    return all(x["strict"] and x["practical"] and x["independent"]["passed"] and x.get("layer_bitwise",True) for x in results.values())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--arm",choices=ARMS+("grade",))
    p.add_argument("--provider",choices=(PROVIDER,"reference_paged_exact"),default=PROVIDER)
    args=p.parse_args()
    if not __debug__ or torch.version.cuda is not None or torch.version.hip is not None:
        p.error("CPU-only torch with assertions required")
    root=args.output.resolve()
    if args.arm in ARMS:
        worker(root,args.arm,args.provider)
        return 0
    if args.arm is None:
        root.mkdir()
        (root/"cases.json").write_text(json.dumps(list(panels()),indent=2))
        for name in MODELS:
            create(root/name,name)
        for arm in ARMS:
            subprocess.run([sys.executable,"-B","-m","tools.native_cpu_panels","--output",str(root),"--arm",arm,
                            "--provider",args.provider],check=True)
    return 0 if grade(root,args.provider) else 1


if __name__ == "__main__":
    raise SystemExit(main())
