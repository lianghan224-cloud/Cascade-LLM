"""Replay a signed group of four long T08 studies at one prefetch depth.

The optional single-client study reports latency only. Never rank a partial
group, infer PCIe traffic from wall time, or turn a replay into permission.
"""
import argparse
from pathlib import Path

from .practical_device import require
from .t08_protocol import load
from .t07_selection import POLICY, digest as pin
from .t08_campaign import atomic, lock, study
from .t08_client import _groups, _indexed, _stages
from .t08_deployment import attest
from .t08_plan import budget_policy, residency
from .t08_profiles import long_case
from .t08_protocol import PERFORMANCE as PERF
from .t08_topology import normalize


def _controls(kind, row):
    p = row["profile"]
    latency = kind == "latency"
    single = latency or kind == "single-natural"
    split = kind in ("pp-split", "pp-pipeline")
    pipelined = kind == "pp-pipeline"
    width = 1 if latency else 4
    batch = 2 if split else width
    lanes = 2 if pipelined else 1
    require(p["scope"] == "diagnostic" and p["arm"] == "D" and p["fusions"] == []
            and p["roles"] == ["free-ordinary"] and p["performance"] is True
            and p["joint"] is pipelined and type(p["max_inflight"]) is int and p["max_inflight"] == lanes
            and type(p["depth"]) is int and p["depth"] in PERF["depths"]
            and row["identity"]["precision"] == POLICY, "not a matched long control")
    counts = p["layer_counts"]
    require((len(counts) == 1) == single and all(type(k) is int and k > 0 for k in counts)
            and sum(counts) == row["layers"], "wrong logical cuts")
    layers, _ = residency(row["layers"], p.get("resident_prefix_layers", 0), p.get("resident_layer_ids"))
    case, = p["cases"]
    prompts = [r["prompt_ids"] for r in case["requests"]]
    expected = long_case(prompts)
    expected["limits"].update(max_batch_requests=batch, max_batch_tokens=PERF["prompt_tokens"] * batch)
    require(len(prompts) == width and pin(case) == pin(expected), "different arrivals, outputs or batch policy")
    widths = [batch] * (width // batch)
    timing = row["timing"]
    n = PERF["output_tokens"]
    clients = [dict(prompt=t, max_new_tokens=n) for t in prompts]
    require(pin(clients) == timing["workload"] and len(timing["samples"]) == PERF["repetitions"]
            and len(timing["warmups"]) == PERF["warmups"], "missing or unrelated repetitions")
    for warm, key in ((True, "warmups"), (False, "samples")):
        for sample in timing[key]:
            delivered = [request["delivered_ids"] for request in sample["requests"]]
            require(sample["warmup"] is warm and sample["prefill_widths"] == widths
                    and sample["decode_widths"] == widths * (n - 1) and sample["peak_inflight"] == lanes
                    and pin(delivered) == timing["output"] and len(delivered) == width
                    and all(len(tokens) == n for tokens in delivered), "unmatched physical shape or delivery")
    grouping = row.get("grouping")
    require(type(grouping) is list and len(grouping) == PERF["warmups"] + PERF["repetitions"],
            "missing raw timing groups")
    for groups in grouping:
        require(type(groups) is list and len(groups) == len(widths) * n and
                all(type(group) is list and len(group) == batch and all(type(i) is int for i in group)
                    for group in groups), "invalid timed microbatch grouping")
        for offset in range(0, len(groups), len(widths)):
            require(sorted(i for group in groups[offset:offset+len(widths)] for i in group) == list(range(width)),
                    "missing or repeated owner in timed round")
    budgets = budget_policy(p)
    common = dict(model={k: row["identity"][k] for k in
                         ("checkpoint", "environment", "version", "wheel", "precision")},
                  layers=row["layers"], family=p["model"], device=p["device"],
                  resident=layers, depth=p["depth"], workspace=budgets["workspace_mib"],
                  large=budgets["large"], reference_floor=budgets["reference_floor"])
    # Preserve every other input, including explicit per-rank caps. Derived
    # memory demand and worker identities are recomputed by campaign review.
    split_policy = {k: v for k, v in p.items() if k not in
                    ("joint", "max_inflight", "resident_layer_ids", "resident_prefix_layers",
                     "workspace_mib", "rank_options", "reference_bytes")}
    return pin(common), pin([counts, budgets["ranks"]]), pin(split_policy), pin([timing["workload"], timing["output"]])


def matched_work(records):
    """Device-independent relation audit for both rehearsals and licensed studies."""
    order = PERF["order"]
    require(set(records) in (set(order), set(order) | {"latency"}), "missing or extra long control")
    require(len({r["session"] for r in records.values()}) == len(records), "reused timed session")
    keys = {name: _controls(name, row) for name, row in records.items()}
    require(len({k[0] for k in keys.values()}) == 1, "different checkpoint, precision, residency, depth or allocation")
    require(len({keys[k][1] for k in order[1:]}) == 1, "different PP cuts or rank order or rank budgets")
    if "latency" in records:
        require(keys["latency"][1] == keys["single-natural"][1], "different single-rank budgets")
    require(keys["pp-split"][2] == keys["pp-pipeline"][2], "split studies change more than in-flight depth")
    require(records["pp-split"]["grouping"] == records["pp-pipeline"]["grouping"],
            "different actual split membership or order")
    require(len({keys[k][3] for k in order}) == 1, "different paired prompts or delivered tokens")
    return dict(common=keys[order[0]][0], workload_and_output=keys[order[0]][3],
                depth=records[order[0]]["profile"]["depth"])


def compare(records):
    """Check relations between already replayed 70B studies. Not a raw report reader."""
    order = PERF["order"]
    shared = matched_work(records)
    physical = {}
    for name, row in records.items():
        p = row["profile"]
        require(p["device"] == "cuda" and p.get("large") is True and p["model"] == "large",
                "not a protected 70B comparison")
        topo = normalize(p["topology"], row["layers"])
        require(not topo["local"] and topo["layer_counts"] == p["layer_counts"], "wrong control topology")
        physical[name] = (pin([row["node"], topo["devices"], topo["ranks"][0]]), pin(topo))
    require(len({p[0] for p in physical.values()}) == 1 and len({physical[k][1] for k in order[1:]}) == 1,
            "different PP allocation or rank order")
    result = dict(scope="T08_LONG_COMPARISON", qualification=False, **shared, allocation=physical[order[-1]],
                  tips={k: r["tip"] for k, r in records.items()},
                  throughput={k: [x["tokens_per_second"] for x in records[k]["timing"]["samples"]] for k in order})
    if "latency" in records:
        result["latency"] = [{k: x["requests"][0][k] for k in ("ttft_ns", "tpot_ns")}
                             for x in records["latency"]["timing"]["samples"]]
    return result


def check_arrivals(run, timing):
    from .t06_gemm_proof import _parse
    from .t08_client import _sample
    from .t08_timing_trace import _windows
    arrivals = []
    events = []
    with (run / "rank-0.jsonl").open("rb") as raw:
        for line in raw:
            ev = _parse(line)
            events.append(ev)
            if ev["event"] == "client_input":
                require(type(ev["index"]) is int and type(ev["id"]) is int, "invalid arrival identity")
                arrivals.append((ev["index"], ev["id"]))
    samples = timing["warmups"] + timing["samples"]
    from .t08_clock import verify as verify_clock
    require(pin(verify_clock(run, events, samples[0]["start_ns"], samples[-1]["end_ns"])) ==
            pin(timing.get("clock")), "timing clock changed after validation")
    expected = [r["id"] for s in samples for r in s["requests"]]
    require(arrivals == list(enumerate(expected)), "different observed paired arrival order")
    commits = _indexed(events, "commit")
    _stages(events, commits)
    flight = _indexed(events, "inflight")
    require(commits.keys() == _indexed(events, "result").keys() == flight.keys(),
            "missing arrivals result or inflight record")
    _windows(events, commits, events[0]["limits"]["max_inflight"], _parse((run/"result.json").read_bytes())["steps"])
    workload = _parse((run/"client/workload.json").read_bytes())
    expected_tokens = [r["delivered_ids"] for r in samples[0]["requests"]]
    require(pin(expected_tokens) == workload["expected_sha256"] == timing["output"]
            and pin(workload["requests"]) == timing["workload"], "different timing arrival population")
    # Service validation has already checked every rank, session, admission
    # and delivery. Rebuild the comparison key from the raw dispatches here,
    # without changing the signed timing reports of historical rehearsals.
    grouping = []
    begin = 0
    seen = set()
    for index, sample in enumerate(samples):
        data = _parse((run/"client"/f"sample-{index}.json").read_bytes())
        require(pin(_sample(data, workload["requests"], expected_tokens, events, commits, flight, seen))
                == pin(sample), "timing arrival sample changed after validation")
        end = begin + sample["microbatches"]
        require(begin < end <= len(commits), "invalid timed sample boundaries")
        grouping.append(_groups(events, commits, sample["requests"], range(begin, end)))
        begin = end
    require(begin == len(commits), "unmatched timed submissions")
    return grouping


def _read(args, entry, proof):
    out = Path(entry["out"]).resolve(strict=True)
    data = argparse.Namespace(kit=args.kit, root=args.root, selection=None, out=out,
                              checkpoint=Path(entry["checkpoint"]).resolve(strict=True), profile=out / "profile.json",
                              permit=Path(entry["permit"]), pin=entry["pin"], action="review",
                              stop_after=None, interrupt_after_actor=None)
    require(str(data.checkpoint) == proof["checkpoint"], "wrong pinned 70B model")
    with lock(out):
        study(data)
        cert = load(out / "000000.certificate.json")
        ident = load(out / "identity.json")
        grant = load(data.permit)
        require(pin(cert) == load(out / "summary.json")["tip"] == entry["tip"]
                and pin(grant) == ident["authorization"], "unapproved scene or changed grant")
        target = out / cert["attempt"]
        report = load(target / "report.json")
        from .t08_policy import require_panel
        require_panel(report,load(data.profile)["cases"][0])
        require(pin(report) == cert["result"], "missing eligibility or replay")
        timing = report["timing"]
        run = target / "timing" / "session" / "run"
        grouping = check_arrivals(run, timing)
        return dict(profile=load(data.profile), identity=ident, node=grant["node"], tip=entry["tip"],
                    layers=load(out / "manifest.json")["config"]["num_hidden_layers"],
                    session=load(run / "result.json")["session"], timing=timing, grouping=grouping)


def verify(args):
    catalog = load(args.catalog)
    order = set(PERF["order"])
    require(pin(catalog) == args.approval and set(catalog) in (order, order | {"latency"}),
            "changed or partial 70B comparison catalog")
    proof = attest(args.root, args.kit, "large", live=False)
    return dict(compare({name: _read(args, row, proof) for name, row in catalog.items()}),
                approval=args.approval, model_lock=proof["model_lock"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    for field in ("root", "kit", "catalog", "out"):
        parser.add_argument("--" + field, type=Path, required=True)
    parser.add_argument("--approval", required=True)
    options = parser.parse_args()
    atomic(options.out, verify(options))
