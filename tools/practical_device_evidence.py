"""Offline device evidence review for one supervised practical SDPA case.

No device or remote lookup is used. SM89 review reads the local model headers
and the recorded worker precision policy. The ordinary practical scorer remains
responsible for the numerical thresholds and the raw logit grade.
"""
from collections import Counter, defaultdict, deque
import hashlib
import json
import math
from pathlib import Path
import pickletools
import re
import zipfile

from .practical_kineto import duration, natural, positive, replay_trace, require
from .practical_lifecycle import validate_lifecycle
from .release_d2_evidence import case_check

SCHEMA = "cascade.practical.device.v1"
PROFILE = "native_practical_sdpa"
GROUPS = {"hf": ("hf",), "teacher": ("teacher", "teacher-ordinary"),
          "s1": ("serial",), "s2": ("serial2",), "free": ("free", "free-ordinary")}
ROLES = {role for group in GROUPS.values() for role in group} - {"hf"}
POINTS = ("q_pre_rope", "k_pre_rope", "v", "q_post_rope", "k_post_rope",
          "attention_out", "hidden")
KV = ("kv_write_k", "kv_write_v", "kv_read_k", "kv_read_v")
VISIBLE = ("kv_visible_k", "kv_visible_v")
HASH = re.compile("[a-f0-9]{64}")
TAG = "cascade.device.binding.v1."
ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def binding_tag(doc):
    """Bind the complete observation to data.pkl before the archive is hashed."""
    value = {k:v for k, v in doc.items() if k != "raw_sha256"}
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return TAG + hashlib.sha256(payload.encode("utf8")).hexdigest()


def _raw_binding(raw, doc):
    # Read string opcodes only. Do not execute a pickle or import a GPU wheel.
    with zipfile.ZipFile(raw) as z:
        key, = [x for x in z.namelist() if x.endswith("/data.pkl")]
        prefix = key.removesuffix(".pkl") + "/"
        require(any(x.startswith(prefix) and x[len(prefix):].isdecimal() and z.getinfo(x).file_size > 0
                    for x in z.namelist()), "missing tensor storage")
        with z.open(key) as payload:
            tags = [value for _, value, _ in pickletools.genops(payload)
                    if isinstance(value, str) and value.startswith(TAG)]
    require(tags == [binding_tag(doc)], "raw archive does not bind this device observation")


def _object(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "duplicate JSON field")
    return obj


def _number(value):
    n = float(value)
    require(math.isfinite(n), "non-finite JSON number")
    return n


def _parse(data):
    return json.loads(data, object_pairs_hook=_object, parse_constant=_number, parse_float=_number)


def _load(path):
    require(not path.is_symlink() and path.is_file(), "missing evidence " + str(path))
    return _parse(path.read_bytes())


def _physical(rows, steps, *, attention_mode="requestwise"):
    require(attention_mode in ("requestwise", "bucketed_sdpa"), "unknown physical SDPA route")
    summary = {}
    for row, s in zip(rows, steps, strict=True):
        phase = summary.setdefault(s["phase"], dict(physical_width=1, operator_calls=0,
                                                     max_scheduled_requests=0))
        widths = [op["physical_width"] for op in row["operations"]]
        require(widths and all(positive(n) and n <= row["logical_batch"] for n in widths),
                "invalid physical SDPA width")
        if attention_mode == "bucketed_sdpa":
            phase.setdefault("physical_widths", []).extend(widths)
        else:
            require(set(widths) == {1}, "unexpected physical SDPA batch")
        phase["physical_width"] = max(phase["physical_width"], max(widths))
        phase["operator_calls"] += len(row["operations"])
        phase["max_scheduled_requests"] = max(phase["max_scheduled_requests"], row["logical_batch"])
    return summary


def metrics(steps, rows):
    """Compute separate per-track/phase measurements from the actual events."""
    groups = defaultdict(list)
    times = defaultdict(list)
    starts = {}
    for s, row in zip(steps, rows, strict=True):
        require(s["tick"] == row["tick"], "timing step mismatch")
        groups[s["track"], s["phase"]].append((s, row))
        for label, token in zip(s["labels"], s["selected"], strict=True):
            key = s["track"], label
            starts.setdefault(key, s["started_ns"])
            if token is not None:
                times[key].append(s["ended_ns"])
    result = {}
    for (track, phase), items in groups.items():
        streams = Counter()
        kernels = Counter()
        counts = Counter()
        transfers = [x for _, row in items for x in row["h2d"]]
        operations = [x for _, row in items for x in row["operations"]]
        for x in operations:
            counts[x["leaf"]] += 1
            for k in x["kernels"]:
                kernels[k["name"]] += 1
                streams[str(k["stream"])] += 1
        result.setdefault(track, {})[phase] = dict(
            steps=len(items), query_tokens=sum(sum(s["q_lengths"]) for s, _ in items),
            logical_batches=[row["logical_batch"] for _, row in items],
            physical_widths=sorted({op["physical_width"] for op in operations}),
            physical_calls=len(operations), leaves=dict(counts), kernels=dict(kernels),
            kernel_streams=dict(streams),
            kernel_sum_us=math.fsum(k["us"] for x in operations for k in x["kernels"]),
            host_work_ms=sum(s["ended_ns"] - s["started_ns"] for s, _ in items)/1e6,
            compute_stream_ms=math.fsum(s["stream_ms"] for s, _ in items),
            h2d_commands=len(transfers), h2d_bytes=sum(x["nbytes"] for x in transfers),
            h2d_sum_us=math.fsum(x["us"] for x in transfers),
            weight_bytes=sum(x["payload_bytes"] for s, _ in items for x in s.get("weight_copies", [])),
            peak_allocated=max(s["peak"]["allocated"] for s, _ in items),
            peak_reserved=max(s["peak"]["reserved"] for s, _ in items))
    for (track, owner), start in starts.items():
        end = times[track, owner]
        result[track].setdefault("timing", {})[owner] = dict(
            scope="instrumented_first_dispatch_to_model_output", outputs=len(end),
            ttft_ms=(end[0]-start)/1e6 if end else None,
            tpot_ms=(end[-1]-end[0])/(len(end)-1)/1e6 if len(end)>1 else None)
    return result


def _tensor_rows(doc, step, paths):
    h, kv, d = doc["geometry"]
    hf = doc["role"] == "hf"
    ordinary = doc["role"].endswith("-ordinary")
    expected = {}
    for owner, q, pos, sel in zip(step["owners"], step["q_lengths"], step["start_positions"],
                                  step["selected"], strict=True):
        for layer in range(doc["layers"]):
            for name in POINTS + VISIBLE + (() if hf else KV):
                dim = [h if name in ("q_pre_rope", "q_post_rope", "attention_out") else kv, d]
                if name == "hidden":
                    dim = [doc["hidden_size"]]
                start, n = (0, q + pos) if name in VISIBLE else (pos, q)
                expected[owner, layer, name] = start, [n, *dim]
        if not ordinary or sel is not None:
            start, n = (pos + q - 1, 1) if ordinary else (pos, q)
            expected[owner, None, "logits"] = start, [n, doc["vocab_size"]]
    visible = []
    for t in step["tensors"]:
        owner, layer, name = key = (t["owner"], t["layer"], t["name"])
        require(key in expected and positive(owner) and natural(t["start"])
                and natural(t["stream"]) and all(positive(i) for i in t["shape"])
                and (layer is None or natural(layer))
                and expected.pop(key) == (t["start"], t["shape"]), "extra or misaligned tensor")
        hashes = t["sha256"]
        require(isinstance(hashes, list) and len(hashes) == t["shape"][0]
                and all(HASH.fullmatch(value) for value in hashes), "missing tensor row bytes")
        path = paths[step["track"], owner]
        if name == "logits":
            require(t["dtype"] == "torch.float32" and t["source_dtype"] in ("torch.float32","torch.bfloat16"),
                    "wrong logit precision")
            for i, sha in enumerate(hashes, t["start"]):
                require(i not in path["logits"], "duplicate logit row")
                path["logits"][i] = sha
        else:
            require(t["dtype"] == "torch.bfloat16", "wrong intermediate precision")
            if name in VISIBLE or name in KV:
                visible.append((path, t))
            else:
                bank = path["layers"][layer, name]
                require(len(bank) == t["start"], "non-contiguous tensor capture")
                bank.extend(hashes)
    require(not expected, "incomplete projection, layer, owner or KV tensor evidence")
    for path, t in visible:
        name = "k_post_rope" if t["name"].endswith("_k") else "v"
        start = t["start"]
        ref = path["layers"][t["layer"], name][start:start+t["shape"][0]]
        if t["sha256"] != ref:
            diff = next(i for i, pair in enumerate(zip(ref, t["sha256"], strict=True)) if pair[0] != pair[1])
            raise ValueError(f'{t["name"]} disagrees with {name} at tick {step["tick"]} '
                             f'layer {t["layer"]} owner {t["owner"]} position {start+diff}')


def _steps(doc, case):
    specs = case_check(case, doc["vocab_size"])
    role = doc["role"]
    hf = role == "hf"
    serial = role in ("serial", "serial2")
    tracks = ("teacher", "free") if hf else ("free" if role.startswith("free") else "teacher",)
    paths = {(track, i): dict(inputs=[], tokens=[], logits={}, layers=defaultdict(list))
             for track in tracks for i in range(1, len(specs)+1)}
    last = 0
    lim = case["limits"]
    peak = doc["peak"]
    require(peak["scope"] == "model_loaded_through_last_step"
            and all(positive(peak[a]) and positive(peak[b]) and peak[a] <= peak[b]
                    for a, b in (("allocated", "reserved"), ("initial_allocated", "initial_reserved"),
                                 ("final_allocated", "final_reserved"))), "invalid CUDA memory peaks")
    for k in ("allocated", "reserved"):
        require(peak[k] >= max(peak["initial_"+k], peak["final_"+k]), "truncated peak memory")
    for tick, s in enumerate(doc["steps"]):
        track = s["track"]
        owners = s["owners"]
        require(natural(s["tick"]) and s["tick"] == tick and track in tracks
                and positive(s["started_ns"]) and positive(s["ended_ns"])
                and last < s["started_ns"] < s["ended_ns"] and duration(s["stream_ms"])
                and positive(s["thread"]) and natural(s["stream"])
                and 0 < s["peak"]["allocated"] <= s["peak"]["reserved"]
                and all(positive(s["peak"][k]) and s["peak"][k] <= peak[k] for k in ("allocated","reserved")),
                "step ordering, time or peak mismatch")
        last = s["ended_ns"]
        require(owners and len(set(owners)) == len(owners) <= (1 if hf or serial else lim["max_batch_requests"])
                and all(positive(n) for n in s["q_lengths"])
                and (hf or sum(s["q_lengths"]) <= lim["max_batch_tokens"]), "logical batch or query budget")
        for rid, label, q, pos, ids, token in zip(owners, s["labels"], s["q_lengths"], s["start_positions"],
                                                 s["inputs"], s["selected"], strict=True):
            require(positive(rid) and rid <= len(specs), "unrecognized request")
            spec, path = specs[rid-1], paths[track, rid]
            prompt, forced = spec["prompt_ids"], spec["forced_ids"]
            p = len(prompt)
            require(label == spec["id"] and natural(pos) and len(path["inputs"]) == pos
                    and q == len(ids) and all(natural(i) for i in ids)
                    and (hf or serial or spec.get("admit_tick", 0) <= tick < (spec.get("cancel_tick") or math.inf)),
                    "owner, input or position mismatch")
            if pos < p:
                require(s["phase"] == "prefill" and ids == prompt[pos:pos+q]
                        and ((pos == 0 and q == p) if hf else q <= lim["prefill_chunk_tokens"]),
                        "wrong prompt chunk or truncated independent reference")
            else:
                want = forced[pos-p:pos-p+1] if track == "teacher" else path["tokens"][-1:]
                require(s["phase"] == "decode" and q == 1 and ids == want, "wrong decode prefix")
            require((natural(token) and token < doc["vocab_size"]) if pos+q >= p else token is None,
                    "missing or premature selected token")
            if hf:
                require(s["ordinal"] == len(path["tokens"]) and natural(s["ordinal"]), "repeated HF step")
            if token is not None:
                path["tokens"].append(token)
            path["inputs"].extend(ids)
        _tensor_rows(doc, s, paths)
    for (track, rid), path in paths.items():
        spec = specs[rid-1]
        n = len(spec["prompt_ids"]) + len(spec["forced_ids"])
        count = len(path["inputs"])
        cancel = not (hf or serial) and spec.get("cancel_tick") is not None
        require(0 < count < n if cancel else count == n, "missing or excessive owner trajectory")
    if role.startswith("free"):
        require(doc["deliveries"].keys() == {r["id"] for r in specs}, "incomplete HTTP coverage")
        for rid, spec in enumerate(specs, 1):
            x = doc["deliveries"][spec["id"]]
            tokens = paths["free", rid]["tokens"]
            total, first, per = (x[k] for k in ("client_generation_seconds","client_ttft_seconds","client_tpot_seconds"))
            require(x["sample_id"] == spec["id"] and x["request_id"] == rid and x["token_ids"] == tokens
                    and x["actual_new_tokens"] == len(tokens) and x["scope"] == "client_http_sse_delivery"
                    and x["status"] == ("cancelled" if spec.get("cancel_tick") is not None else "finished")
                    and duration(total) and (duration(first) and first <= total if tokens else first is None)
                    and (duration(per) and first + per * (len(tokens)-1) <= total+1e-8
                         if len(tokens)>1 else per is None), "invalid client TTFT or TPOT evidence")
    else:
        require(doc["deliveries"] == {}, "unexpected HTTP trajectory")
    return paths


def validate_gemm_shapes(doc, storage=None, *, fusions=(), plan=None):
    """Replay each submitted Linear against a separately supplied, trusted plan."""
    from .t06_gemm_proof import verify
    return verify(doc, storage, fusions=fusions, plan=plan)


def _projection_evidence(doc, obs, identity, entry, case, role, *, rows=None, trace=None):
    card = identity["card"]
    has_gemms = "gemm_schema" in doc or any(e["name"] == "dense_gemm" for e in doc["events"])
    if card["sm"] == entry["native"]["sm"] == "sm86":
        # Historical archives predate both capture streams. They cannot certify SM89.
        require(not has_gemms and "gemm_plan" not in doc
                and all("precision" not in step for step in doc["steps"]),
                "mixed historical and current evidence")
        return None
    require(card["sm"] == entry["native"]["sm"] == "sm89", "wrong device evidence generation")
    require(all(type(s.get("precision")) is dict for s in doc["steps"]),
            "missing execution worker precision")
    from layer_streaming.execution_precision import verify_observations
    verify_observations(doc["steps"], card, pid=doc["pid"])
    if role == "hf":
        require(not has_gemms and "gemm_plan" not in doc, "unexpected HF projection evidence")
        return None
    require(has_gemms, "missing SM89 projection evidence")
    from .t06_gemm_proof import plan_for_case
    plan = plan_for_case(entry, case, role=role)
    summary = validate_gemm_shapes(doc, obs["storage"], plan=plan, fusions=plan.fusions)
    from .t07_formal_capture import enabled, verify
    if enabled(plan):
        from .t06_gemm_proof import _same
        require(trace is not None and rows and _same(verify(doc, trace, rows, plan), doc["physical_compute"]),
                "changed formal dispatch evidence")
    else:
        require("physical_compute" not in doc, "undeclared formal compute observation")
    return summary


def _transfers(doc, rows, entry, case, storage):
    """Reconcile every planned weight and vocabulary command with real CUPTI bytes."""
    if doc["role"] == "hf":
        require(doc["events"] == [] and all(
            any(c["launch_tid"] == s["thread"] and c["nbytes"] == 8 * sum(s["q_lengths"])
                for c in row["h2d"]) for row, s in zip(rows, doc["steps"], strict=True)),
            "HF requires observed input H2D on its own worker")
        return None
    lifecycle = validate_lifecycle(doc["events"], steps=doc["steps"], layers=doc["layers"],
                                   block_size=case["limits"]["page_size"], page_count=entry["limits"]["page_count"],
                                   vocab_size=doc["vocab_size"], head_storage=storage)
    require(lifecycle["passed"] is True, "failed KV/weight lifecycle")
    by_tick = defaultdict(list)
    for seq, e in enumerate(doc["events"]):
        require(natural(e["sequence"]) and e["sequence"] == seq and positive(e["thread"])
                and natural(e["pthread_low"]), "invalid or missing event thread")
        if e["name"] in ("weight_h2d_begin", "vocab_copy", "vocab_embedding_ready"):
            by_tick[e["tick"]].append(e)
    for tick, (s, row) in enumerate(zip(doc["steps"], rows, strict=True)):
        commands = {(x["unit"], x["slot"]):x for x in s["weight_copies"]}
        require(commands and len(commands) == len(s["weight_copies"]), "missing or duplicate transfer unit")
        total, vocab = 0, 0
        available = defaultdict(deque)
        for x in row["h2d"]:
            available[x["launch_tid"], x["nbytes"]].append(x)
        streams = {}
        for e in by_tick[tick]:
            require(s["started_ns"] <= e["host_ns"] <= s["ended_ns"], "transfer outside work item")
            if e["name"] == "weight_h2d_begin":
                u = commands.pop((e["transfer_id"].split(":", 2)[2], e["slot"]))
                pieces = u["fragments"]
                require(len(pieces) == u["commands"] > 0 and positive(u["commands"])
                        and all(positive(i) for i in pieces) and sum(pieces) == e["nbytes"] == u["payload_bytes"],
                        "transfer fragment or byte ledger mismatch")
                total += e["nbytes"]
            else:
                pieces = [e["nbytes"]]
                vocab += e["nbytes"]
            for n in pieces:
                seen = available[e["thread"], n] or available[e["pthread_low"], n]
                require(seen, "missing H2D activity for a submitted command")
                actual = seen.popleft()
                require(streams.setdefault(e["stream"], actual["stream"]) == actual["stream"],
                        "copy stream drift")
        require(not commands and total == lifecycle["h2d_payload_bytes"][tick] > 0
                and vocab == lifecycle["vocab_payload_bytes"][tick], "incomplete transfer observation")
    return lifecycle


def _identity(folder, group, case, entry):
    from .practical_device import uuid_ok, pci_address
    from .t07_formal_capture import capture_selection
    capture_selection(entry["profile"], entry["native"], entry.get("limits",{}))
    hf = group == "hf"
    path = folder / ("receipt.json" if hf else "observed.json")
    obs = _load(path)
    run = _load(folder.parent/"run.json")
    auth = run["allocation"]
    data = obs["identity"] if hf else obs
    card = data["device"] if hf else obs["card"]
    require(run["action"] == "run" and isinstance(auth["diagnostic"], dict)
            and run["uuid"] == auth["uuid"] and uuid_ok(auth["uuid"])
            and card["gpu_uuid"] == run["uuid"][4:].replace("-", "").lower()
            and card["device_name"] == auth["name"]
            and pci_address(card["pci"]) == pci_address(auth["pci"])
            and card["sm"] == run["sm"] == auth["sm"] == entry["native"]["sm"]
            and card["torch"] == "2.4.1+cu121" and card["cuda_build"] == "12.1"
            and re.fullmatch("[0-9a-f]{32}", data["session_id"])
            and data["session_id"] == auth["session_id"] == run["session_id"]
            and HASH.fullmatch(data["policy_sha256"]) and data["policy_sha256"] == auth["policy_sha256"]
            and positive(obs["pid"]) and positive(obs["started_ns"]) and positive(obs["ended_ns"])
            and run["created_ns"] <= obs["started_ns"] < obs["ended_ns"], "unbound actor or device")
    if hf:
        require(obs["scope"] == "REAL_CUDA_DIAGNOSTIC_NOT_PRODUCTION" and obs["arm"] == "hf"
                and data["case"] == case and data["entry_checkpoint_sha256"] == entry["checkpoint_sha256"]
                and data["reference_profile"] == PROFILE and data["dtype"] == "bf16"
                and data["argv_schema"] == "native_practical_sdpa_hf_v1"
                and data["source"]["dirty"] is False, "wrong reference arm, profile or case")
        commit = [data["source"]["head"], data["source"]["tree"]]
        entry_sha = data["entry_manifest_sha256"]
        stamped = data["native"]["sources"]
        require(re.fullmatch("[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}", obs["run_id"]),
                "invalid HF run ID")
    else:
        require(obs["scope"] == "DIAGNOSTIC_ONLY" and obs["operator"] == PROFILE
                and obs["roles"].keys() == set(GROUPS[group])
                and _load(folder/"case.json") == case and _load(folder/"entry.json") == entry
                and digest(folder/"case.json") == obs["case_sha256"]
                and digest(folder/"entry.json") == obs["entry_sha256"]
                and re.fullmatch("[0-9a-f]{32}", obs["run_id"]), "wrong role group or input digest")
        commit = obs["commit_tree"]
        entry_sha = obs["entry_sha256"]
        stamped = obs["source"]["sources"]
    require(entry["profile"] == PROFILE and HASH.fullmatch(entry_sha) and HASH.fullmatch(data["case_sha256"])
            and len(commit) == 2 and commit[0] == run["head"]
            and all(re.fullmatch("[0-9a-f]{40}", v) for v in commit), "wrong checkout or entry")
    sources = {"tools/practical_cuda_capture.py", "tools/practical_kineto.py", "tools/d3_capture.py",
               "tools/practical_device_evidence.py", "tools/release_d2_capture.py", "tools/practical_lifecycle.py"}
    sources.update({"tools/d3_operand_proof.py", "layer_streaming/diagnostic_taps.py"} if not hf else ())
    for f in sources:
        require(stamped[f] == obs["runtime_sources"][f] == digest(ROOT/f), "changed observation module " + f)
    return obs, dict(card=card, commit=commit, session_id=data["session_id"], case_sha256=data["case_sha256"],
                     entry_sha256=entry_sha, run_id=obs["run_id"], pid=obs["pid"], observed_sha256=digest(path))


def _inspect(folder, role, obs, identity, case, entry):
    hf = role == "hf"
    info = obs if hf else obs["roles"][role]
    raw = folder/("raw.pt" if hf else role+".pt")
    device, trace = folder/(role+".device.json"), folder/(role+".trace.json")
    journal = folder / (role+".journal")
    require(not (journal/"failure.json").exists() and not (journal/"kineto.partial.json").exists(),
            "failed or incomplete CUDA capture")
    require(not raw.is_symlink() and raw.is_file() and digest(device) == info["device_sha256"]
            and digest(trace) == info["trace_sha256"], "device sidecar hash mismatch")
    doc = _load(device)
    require(doc["schema"] == SCHEMA and doc["role"] == role
            and natural(doc["rank"]) and doc["rank"] == 0 and positive(doc["world_size"]) and doc["world_size"] == 1
            and doc["device"] == "cuda:0" and doc["gpu_uuid"] == identity["card"]["gpu_uuid"]
            and doc["trace_sha256"] == info["trace_sha256"] and positive(doc["pid"])
            and all(doc[k] == identity[k] for k in ("session_id","run_id","pid","case_sha256","entry_sha256"))
            and positive(doc["started_ns"]) and positive(doc["ended_ns"])
            and obs["started_ns"] <= doc["started_ns"] < doc["ended_ns"] <= obs["ended_ns"]
            and positive(doc["layers"]) and positive(doc["vocab_size"]) and positive(doc["hidden_size"])
            and doc["raw_sha256"] == info["raw_sha256" if hf else "digest"] == digest(raw),
            "unbound device role or tensor archive")
    if hf:
        ident = obs["identity"]
        text = ident["checkpoint_config_utf8"]
        cfg = _parse(text)
        h = cfg["num_attention_heads"]
        require(positive(h) and hashlib.sha256(text.encode()).hexdigest() == ident["checkpoint"]["config.json"]
                and cfg["num_hidden_layers"] == doc["layers"] == ident["layers"]
                and cfg["hidden_size"] == doc["hidden_size"] and cfg["vocab_size"] == doc["vocab_size"]
                and doc["geometry"] == [h, cfg["num_key_value_heads"],
                                        cfg.get("head_dim") or cfg["hidden_size"]//h],
                "reference geometry differs from checkpoint")
    else:
        service = info["entry"]
        require(service["device"] == "cuda:0" and service["dtype"] == "torch.bfloat16"
                and service["profile"] == PROFILE and service["production_admitted"] is False
                and service["native"] == entry["native"] and service["checkpoint_sha256"] == entry["checkpoint_sha256"]
                and service["phase_providers"] == dict(prefill="gather_sdpa_prefill", decode=PROFILE)
                and info["events"] == doc["layers"] * len(doc["steps"]) and info["end_pages"] == 0
                and doc["hidden_size"] == obs["hidden_size"] and obs["storage"] in ("resident","streamed"),
                "candidate device, layer count, profile or KV release mismatch")
    paths = _steps(doc, case)
    mode = "requestwise" if hf else entry["native"].get("attention_mode","requestwise")
    recorded = _load(trace)
    rows = replay_trace(recorded, doc["steps"], layers=doc["layers"], pid=doc["pid"],
                        card=identity["card"], geometry=doc["geometry"], hf=hf, attention_mode=mode)
    gemms = _projection_evidence(doc, obs, identity, entry, case, role, rows=rows, trace=recorded)
    lifecycle = _transfers(doc, rows, entry, case, None if hf else obs["storage"])
    physical = _physical(rows, doc["steps"], attention_mode=mode)
    require((hf or info["physical"] == physical) and doc["metrics"] == metrics(doc["steps"], rows),
            "changed physical batch or measured metrics")
    _raw_binding(raw, doc)
    summary = dict(physical=physical, lifecycle=lifecycle, device_sha256=info["device_sha256"],
                   trace_sha256=info["trace_sha256"], raw_sha256=doc["raw_sha256"], metrics=doc["metrics"],
                   peak=doc["peak"], deliveries=doc["deliveries"], layers=doc["layers"], geometry=doc["geometry"],
                   vocab_size=doc["vocab_size"], hidden_size=doc["hidden_size"],
                   started_ns=doc["started_ns"], ended_ns=doc["ended_ns"])
    if identity["card"]["sm"]=="sm89":
        from layer_streaming.execution_precision import validate_policy
        summary["precision"]=validate_policy(doc["steps"][0]["precision"],identity["card"])
    if gemms is not None:
        summary["dense_gemm"] = gemms
        if "physical_compute" in doc:
            summary["physical_compute"] = doc["physical_compute"]
    return summary, paths


def _stage(folder, case, entry, group):
    require(group in GROUPS and not folder.is_symlink(), "unrecognized or linked device stage")
    obs, identity = _identity(folder, group, case, entry)
    summaries, trajectories = {}, {}
    last = 0
    for role in GROUPS[group]:
        summary, paths = _inspect(folder, role, obs, identity, case, entry)
        require(summary["started_ns"] >= last, "overlapping role execution")
        last = summary["ended_ns"]
        summaries[role], trajectories[role] = summary, paths
    return dict(scope="DEVICE_EVIDENCE_ONLY", passed=True, evidence_complete=True, qualification=False,
                numerical_and_quality_pass=None, stage=group, roles=summaries, **identity), trajectories


def _guard(fn, *args):
    try:
        return fn(*args)
    except (OSError, KeyError, TypeError, IndexError, AttributeError, OverflowError, EOFError,
            zipfile.BadZipFile, RuntimeError) as ex:
        raise ValueError("invalid or incomplete device evidence: " + str(ex)) from ex


def validate_device_stage(folder: Path, *, case: dict, entry: dict, stage: str | None = None) -> dict:
    folder = Path(folder)
    return _guard(_stage, folder, case, entry, folder.name if stage is None else stage)[0]


def _compare(case, role, hf, observed, report, scored):
    """Compare only committed rows with the same input history, including the fork row."""
    free = role.startswith("free")
    track = "free" if free else "teacher"
    summary, phases = {}, Counter()
    for rid, r in enumerate(case["requests"], 1):
        k, p = r["id"], len(r["prompt_ids"])
        x, y = observed[track, rid], hf[track, rid]
        n = len(x["inputs"])
        fork = next((j for j, (a, b) in enumerate(zip(x["tokens"], y["tokens"])) if a != b), None)
        limit = min(n, p+fork) if free and fork is not None else n
        require(x["inputs"][:limit] == y["inputs"][:limit]
                and (limit == n or x["inputs"][limit] != y["inputs"][limit]), "wrong first input fork")
        if free:
            ref = report["natural_by_role"][role][k]
            require(ref["first_divergent_generated_index"] == fork and ref["same_prefix_rows"] == limit
                    and ref["candidate_tokens"] == x["tokens"] and ref["hf_tokens"] == y["tokens"],
                    "scored trajectory differs from observed greedy tokens")
        first, points, counts = {}, {}, Counter()
        # Order by layer and mathematical stage. Record the first position per
        # stage, so the earliest differing tensor is distinct from a top-1 fork.
        for layer, name in sorted(x["layers"], key=lambda item: (item[0], POINTS.index(item[1]))):
            a, b = x["layers"][layer, name], y["layers"][layer, name]
            require(len(a) == n and len(b) >= limit, "missing comparison tensor")
            if name in points and len(first) == 2:
                continue
            for i in range(limit):
                if a[i] == b[i]:
                    continue
                phase = "prefill" if i < p else "decode"
                diff = dict(name=name, layer=layer, position=i, phase=phase,
                            candidate_sha256=a[i], hf_sha256=b[i])
                first.setdefault(phase, diff)
                points.setdefault(name, diff)
                if phase == "decode":
                    break
        expected = {i for i in x["logits"] if i < limit}
        scored_rows = scored.pop((role, k), {})
        require(expected == scored_rows.keys(), "different row set after cancellation, chunking or greedy fork")
        first_logits, first_top1 = {}, {}
        for i in sorted(expected):
            phase = "prefill" if i < p else "decode"
            row = scored_rows[i]
            equal = x["logits"][i] == y["logits"][i]
            require(row["phase"] == phase and row["bitwise"] is equal
                    and natural(row["candidate"]) and natural(row["hf"])
                    and (i < p-1 or (row["candidate"] == x["tokens"][i-p+1]
                                      and row["hf"] == y["tokens"][i-p+1])),
                    "score row does not match observed full-vocabulary bytes or selected token")
            if not equal:
                diff = dict(name="logits", layer=None, phase=phase, position=i, candidate_sha256=x["logits"][i],
                            hf_sha256=y["logits"][i], max_abs=row["max_abs"], first_outside=row["first_outside"])
                first_logits.setdefault(phase, diff)
                first.setdefault(phase, diff)
            if row["candidate"] != row["hf"]:
                first_top1.setdefault(phase, dict(position=i, candidate=row["candidate"], hf=row["hf"]))
            phases[phase] += 1
            counts[phase] += 1
        summary[k] = dict(committed_inputs=n, same_prefix_inputs=limit, scored_rows=dict(counts),
                          first_divergent_generated_index=fork, first_tensor_by_phase=first,
                          first_by_point=points, first_logits=first_logits, first_top1=first_top1)
    require(dict(phases) == {phase: value["rows"] for phase, value in report["by_role"][role].items()},
            "score denominator mismatch")
    return summary


def _review(folder, case, entry):
    run, done = _load(folder/"run.json"), _load(folder/"complete.json")
    case = _load(folder/"teacher"/"case.json") if case is None else case
    entry = _load(folder/"teacher"/"entry.json") if entry is None else entry
    report_file, rows_file = folder/"score"/"report.json", folder/"score"/"rows.jsonl"
    report = _load(report_file)
    actors = done["actors"]
    require(actors.keys() == set(GROUPS) | {"smoke","score"}
            and all(positive(pid) for pid in actors.values()) and len(actors) == len(set(actors.values()))
            and done["status"] in ("PASS", "NUMERICAL_OR_QUALITY_FAILURE")
            and done["run_sha256"] == digest(folder/"run.json")
            and done["monitor_sha256"] == digest(folder/"monitor.jsonl")
            and done["hf_receipt_sha256"] == digest(folder/"hf"/"receipt.json")
            and done["report_sha256"] == digest(report_file)
            and done["rows_sha256"] == report["rows_sha256"] == digest(rows_file)
            and report["scope"] == "PRACTICAL_NUMERICAL_ONLY" and report["profile"] == PROFILE
            and report["case_id"] == case["case_id"] and report["checkpoint"] == entry["checkpoint_sha256"]
            and report["captures"].keys() == report["by_role"].keys() == ROLES,
            "missing actor, completion, score, input, monitor or role")
    scored = defaultdict(dict)
    with rows_file.open("rb") as stream:
        for line in stream:
            row = _parse(line)
            phase = scored[row["role"], row["owner"]]
            require(natural(row["position"]) and row["position"] not in phase, "duplicate or invalid score position")
            phase[row["position"]] = row
    ref, data = _stage(folder/"hf", case, entry, "hf")
    hf = data["hf"]
    require(ref["pid"] == actors["hf"] and ref["run_id"] == report["hf_run"]
            and ref["card"] == report["card"] and ref["commit"] == report["commit_tree"]
            and ref["case_sha256"] == report["case_sha256"]
            and ref["entry_sha256"] == report["entry_sha256"] == report["hf_entry_sha256"]
            and ref["roles"]["hf"]["raw_sha256"] == report["hf_raw_sha256"],
            "reference score and actor mismatch")
    result = dict(schema=SCHEMA, scope="DEVICE_EVIDENCE_ONLY", passed=True, evidence_complete=True,
                  qualification=False, status=done["status"], numerical_and_quality_pass=done["status"]=="PASS",
                  case_id=case["case_id"], gpu_uuid=run["uuid"], session_id=run["session_id"],
                  roles=dict(ref["roles"]), comparison={})
    last = ref["roles"]["hf"]["ended_ns"]
    runs = {ref["run_id"]}
    for group in ("teacher","s1","s2","free"):
        stage, data = _stage(folder/group, case, entry, group)
        require(stage["pid"] == actors[group] and stage["run_id"] not in runs
                and all(stage[k] == ref[k] for k in ("session_id","card","case_sha256","entry_sha256","commit")),
                "cross-device, repeated process or mixed case")
        runs.add(stage["run_id"])
        for role, summary in stage["roles"].items():
            require(summary.get("precision")==ref["roles"]["hf"].get("precision"),
                    "different precision policy between reference and candidate")
            score = report["captures"][role]
            require(score["run"] == stage["run_id"] and score["pid"] == stage["pid"]
                    and score["observed_sha256"] == stage["observed_sha256"]
                    and score["digest"] == summary["raw_sha256"] and score["physical"] == summary["physical"]
                    and last <= summary["started_ns"] < summary["ended_ns"] <= done["finished_ns"]
                    and all(summary[k] == ref["roles"]["hf"][k]
                            for k in ("vocab_size","hidden_size","layers","geometry")),
                    "actor timing, raw score binding or model mismatch")
            last = summary["ended_ns"]
            result["roles"][role] = summary
            result["comparison"][role] = _compare(case, role, hf, data[role], report, scored)
    require(not scored and result["comparison"].keys() == ROLES, "unmatched score rows or missing arms")
    return result


def validate_device_evidence(folder: Path, *, case: dict | None = None, entry: dict | None = None) -> dict:
    """Validate independent HF and all six roles. No numerical grade is awarded here."""
    return _guard(_review, Path(folder), case, entry)
