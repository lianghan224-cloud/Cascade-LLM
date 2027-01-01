"""Independent, CPU-side practical scoring of one HF / Native case.

Use only trusted, completed local captures. The numerical report does not
authorize deployment or replace the separate run/coverage audit.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import traceback

import torch

if __package__:
    from .practical_quality import decisions, quality, review
else:
    # The scoring policy lives beside this file even for -I --repo C8.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    try:
        from practical_quality import decisions, quality, review
    finally:
        sys.path.pop(0)


C8 = "f277da2637e8ab55e582ae5691781c31ff32a25d"


def c8_root(repo):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()
    if (Path(git("rev-parse", "--show-toplevel")).resolve() != repo.resolve()
            or git("rev-parse", "HEAD") != C8 or git("status", "--porcelain")):
        raise ValueError("--repo requires the clean frozen C8 worktree")
    return repo.resolve()


# Isolated file execution imports the historical validators, never a mixture
# of both checkouts. Normal python -m invocation keeps the candidate's tools.
if __name__ == "__main__" and not __package__:
    bootstrap = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    bootstrap.add_argument("--repo", type=Path)
    frozen = bootstrap.parse_known_args()[0].repo
    sys.path.insert(0, str(c8_root(frozen) if frozen else Path(__file__).resolve().parents[1]))

from tools.release_d2_evidence import case_check, check_ordinary_projection, demand, validate_runs


ROLES = {"teacher", "teacher-ordinary", "free", "free-ordinary", "serial", "serial2"}
PHASES = ("prefill", "decode")


def same(a, b):
    return a.shape == b.shape and a.dtype == b.dtype and torch.equal(
        a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


def measure(x, y, *, evidence=False):
    """x = Native, y = independent HF. Stable ties resolve to the lower ID."""
    demand(x.ndim == 1 and x.shape == y.shape and x.numel() >= 10
           and x.device.type == y.device.type == "cpu" and x.dtype == y.dtype == torch.float32
           and torch.isfinite(x).all() and torch.isfinite(y).all(), "incomplete or nonfinite pair")
    a, b = x.double(), y.double()
    na, nb = a.norm(), b.norm()
    demand(float(na) > 0 and float(nb) > 0, "undefined cosine")
    exact = same(x, y)
    if exact:
        overlap, kl, cosine, native, stable = 5, 0., 1., True, True
    else:
        # Sort only candidates at or above the cutoff. Include *every* tied ID.
        def rank(v):
            threshold = v.topk(10).values[-1]
            ids = torch.where(v >= threshold)[0]
            return ids[v[ids].argsort(descending=True, stable=True)[:10]]
        left, right = rank(x), rank(y)
        native = torch.equal(x.topk(10).indices, y.topk(10).indices)
        stable = torch.equal(left, right)
        overlap = len(set(left[:5].tolist()) & set(right[:5].tolist()))
        q, p = a.log_softmax(0), b.log_softmax(0)
        kl = float((p.exp() * (p - q)).sum())
        cosine = min(1., float((a/na) @ (b/nb)))
    outside = ((x-y).abs() > .05 + .05*y.abs()).nonzero().flatten()
    result = dict(candidate=int(x.argmax()), hf=int(y.argmax()), top5_hits=overlap, kl=kl,
                cosine=cosine, bitwise=exact, ordered_top10=native, stable_top10=stable,
                max_abs=float((a-b).abs().max()), outside=outside.numel(),
                first_outside=int(outside[0]) if outside.numel() else None)

    if evidence:
        # Keep the original FP32 strict counters, even when a binary32
        # representation of the threshold rounds in a different direction.
        bad = ((a-b).abs() > .05 + .05*b.abs()).nonzero().flatten()
        def identity(v):
            return hashlib.sha256(v.detach().contiguous().numpy().tobytes()).hexdigest()
        result.update(vocab=x.numel(), outside64=bad.numel(),
                      first_outside64=int(bad[0]) if bad.numel() else None,
                      reference_sha256=identity(y), candidate_sha256=identity(x))
        if not exact:
            differing = (x.contiguous().view(torch.int32) != y.contiguous().view(torch.int32)).nonzero()
            def ranks(v, ids):
                top = v.topk(min(v.numel(), 11)).values.double()
                return dict(stable=ids.tolist(), native=v.topk(10).indices.tolist(),
                            gaps={str(j):float(top[j-1]-top[j]) for j in (1, 5, 10) if j<len(top)})
            result.update(first_bit=int(differing[0,0]), reference_ranking=ranks(y, right),
                          candidate_ranking=ranks(x, left))
    return result


def aggregate(rows):
    n = len(rows)
    demand(n, "no comparison rows")
    hits = sum(x["candidate"] == x["hf"] for x in rows)
    overlap = sum(x["top5_hits"] for x in rows)
    kl = math.fsum(x["kl"] for x in rows) / n
    cosine = min(x["cosine"] for x in rows)
    return dict(rows=n, top1_hits=hits, top1_rate=hits/n, top5_hits=overlap, top5_overlap=overlap/(5*n),
                mean_kl_hf_to_cascade_nats=kl, min_raw_cosine=cosine,
                bitwise_unequal_rows=sum(not x["bitwise"] for x in rows),
                max_abs=max(x["max_abs"] for x in rows),
                element_failed_rows=sum(bool(x["outside"]) for x in rows),
                ordered_top10_fails=sum(not x["ordered_top10"] for x in rows),
                stable_top10_fails=sum(not x["stable_top10"] for x in rows),
                practical_pass=(100*hits >= 99*n and 100*overlap >= 98*5*n and kl <= .001 and cosine >= .995),
                strict_pass=hits == n and all(not x["outside"] and x["ordered_top10"] and x["stable_top10"]
                                              for x in rows))


def check_reference(hf, specs, vocab):
    demand(hf["producer"] == "transformers.independent.cache", "independent reference required")
    for mode in ("teacher", "free"):
        demand(hf[mode].keys() == specs.keys(), "HF owners")
        for k, r in specs.items():
            p, f = r["prompt_ids"], r["forced_ids"]
            n = len(p)+len(f)
            y = hf[mode][k]
            mat = y["logits"]
            demand(mat.shape == (n, vocab) and mat.dtype == torch.float32 and mat.device.type == "cpu"
                   and torch.isfinite(mat).all(), "missing or nonfinite HF logits")
            demand(y["inputs"] == p + (f if mode == "teacher" else y["tokens"][:-1])
                   and y["positions"] == list(range(n)) and y["tokens"] == mat[len(p)-1:].argmax(-1).tolist()
                   and y["stop"] == ("fixed_trajectory" if mode == "teacher" else "max_new_tokens_eos_disabled"),
                   "HF input, positions, greedy or stop")
            if mode == "free":
                demand(same(mat[:len(p)], hf["teacher"][k]["logits"][:len(p)]), "HF prompt changed")


def score_case(case, hf, caps, vocab, stream, *, c8=False):
    """Independently rescore all committed rows. Never concatenate different phases or roles."""
    specs = {r["id"]: r for r in case_check(case, vocab)}
    demand(caps.keys() == ROLES, "missing roles")
    check_reference(hf, specs, vocab)
    runs = {}
    ordinary = {}
    for role in ("teacher", "free", "serial", "serial2"):
        arm = "serial" if role == "serial2" else role
        runs[role] = validate_runs(case, caps[role], arm, **({} if c8 else {"practical":True}))
        if role in ("teacher", "free"):
            key = role + "-ordinary"
            check_ordinary_projection(caps[role], caps[key], **({} if c8 else {"practical":True, "case":case, "arm":role}))
            # C8 also projects intermediate chunk endpoints. Bind those rows
            # to their positions for validation, but never count them as deliveries.
            ordinary[key] = {owner:{} for owner in specs}
            for call in caps[key]["calls"]:
                for owner, pp, token in zip(call["owners"],call["positions"],call["selected"], strict=True):
                    if token is not None:
                        positions = ordinary[key][owner]
                        demand(pp[-1] not in positions, "duplicate ordinary endpoint")
                        positions[pp[-1]] = len(positions)
            demand(all(len(ordinary[key][k]) == len(caps[key]["raw"][k]) for k in specs),
                   "unbound ordinary output row")
    demand(caps["serial"]["calls"] == caps["serial2"]["calls"], "serial schedules differ")
    grouped = {role: {phase: [] for phase in PHASES} for role in sorted(ROLES)}
    repeats, batch_serial = {}, {}
    natural = {"free": {}, "free-ordinary": {}}
    projection_differences = {"teacher": {}, "free": {}}
    for k, spec in specs.items():
        p = len(spec["prompt_ids"])
        raw = {role: cap["raw"][k] for role, cap in caps.items()}
        demand(all(x.size(1) == vocab for x in raw.values()), "truncated vocabulary")
        repeats[k] = same(raw["serial"], raw["serial2"])
        batch_serial[k] = same(raw["teacher"], raw["serial"][:len(raw["teacher"])])
        for arm in projection_differences:
            a = caps[arm]["terminal"][k]["tokens"]
            b = caps[arm+"-ordinary"]["terminal"][k]["tokens"]
            diff = [i for i, (x,y) in enumerate(zip(a,b,strict=True)) if x != y]
            # Beyond a free fork the paths no longer have the same history.
            projection_differences[arm][k] = diff[:1] if arm == "free" else diff
        target = hf["free"][k]["tokens"]
        for role, trajectories in natural.items():
            terminal = caps[role]["terminal"][k]
            tokens = terminal["tokens"]
            fork = next((i for i,(a,b) in enumerate(zip(tokens,target)) if a != b), None)
            limit = runs["free"]["rows"][k] if fork is None else p + fork
            trajectories[k] = dict(first_divergent_generated_index=fork, same_prefix_rows=limit,
                                   prompt_length=p, candidate_tokens=tokens, hf_tokens=target,
                                   stop=terminal["status"], hf_stop=hf["free"][k]["stop"], deliveries=[])
        for i in range(len(raw["serial"])):
            phase = "prefill" if i < p else "decode"
            memo = []
            for role in grouped:
                free = role.startswith("free")
                if role in ordinary and i < p-1:
                    continue
                j = ordinary[role][k].get(i, -1) if role in ordinary else i
                if not (0 <= j < len(raw[role])) or (free and i >= natural[role][k]["same_prefix_rows"]):
                    continue
                x = raw[role][j]
                y = hf["free" if free else "teacher"][k]["logits"][i]
                row = next((v for a,b,v in memo if same(x,a) and same(y,b)), None)
                if row is None:
                    row = measure(x, y)
                    memo.append((x,y,row))
                grouped[role][phase].append(row)
                if free and i >= p-1:
                    # C8's discarded chunk-end projections are not emissions.
                    runner = y.clone()
                    runner[row["hf"]] = -torch.inf
                    second = int(runner.argmax())
                    winner, alternate, predicted = (float(y[t]) for t in (row["hf"], second, row["candidate"]))
                    natural[role][k]["deliveries"].append(dict(
                        generated_index=i-p+1, position=i, phase=phase, hf_second=second,
                        hf_top_logit=winner, hf_second_logit=alternate, hf_candidate_logit=predicted,
                        hf_top2_gap=winner-alternate, hf_candidate_gap=winner-predicted,
                        **{key: row[key] for key in ("hf", "candidate", "top5_hits", "kl", "cosine")}))
                stream.write(json.dumps(dict(role=role, owner=k, phase=phase, position=i, **row),
                                        allow_nan=False)+"\n")
    by_role = {role: {p: aggregate(v) for p,v in phases.items() if v}
               for role,phases in grouped.items()}
    # Forced and free denominators are independent. Neither can mask the other.
    for role in ("teacher", "teacher-ordinary", "serial", "serial2"):
        demand(set(by_role[role]) == set(PHASES), "missing forced phase "+role)
    service = quality(natural["free-ordinary"], specs)
    strict = (all(repeats.values()) and all(batch_serial.values()) and
              all(v["first_divergent_generated_index"] is None
                  for paths in natural.values() for v in paths.values()) and
              not any(diff for paths in projection_differences.values() for diff in paths.values()) and
              all(s["strict_pass"] for phases in by_role.values() for s in phases.values()))
    return dict(case_id=case["case_id"], **decisions(by_role, repeats, service),
                strict=strict, phases=by_role["teacher"],
                by_role=by_role, serial_independent_bitwise=repeats, batch_vs_serial_bitwise=batch_serial,
                service_quality=service, natural_by_role=natural,
                cross_projection_differences=projection_differences,
                natural_greedy=natural["free"], observations=runs)


def digest(p):
    with p.open("rb") as f:
        h = hashlib.sha256()
        for part in iter(lambda: f.read(4<<20), b""):
            h.update(part)
        return h.hexdigest()


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def check_coverage(case, caps, policy, case_sha, entry_sha, *, c8=False):
    from tools.d2_coverage import evaluate
    roles = dict(s1=caps["serial"], s2=caps["serial2"])
    for arm in ("teacher", "free"):
        roles[arm] = dict(caps[arm], ordinary_control=caps[arm+"-ordinary"])
    report = evaluate(case, roles, policy, case_sha, entry_sha, **({} if c8 else {"practical": True}))
    demand(report["passed"] is True, "coverage: "+str(report.get("reason")))
    return report


def check_sources(obs, root, checkout, expected):
    demand(obs["commit_tree"] == [checkout["head"], checkout["tree"]]
           and checkout["dirty"] is False, "wrong or dirty candidate")
    observed = obs["source"]
    demand(all(observed[k] == v for k,v in expected.items() if k != "sources")
           and expected["sources"].items() <= observed["sources"].items(), "Native source identity")
    required = {"layer_streaming/engine.py", "layer_streaming/llama31.py",
                "layer_streaming/mixed_vocab.py", "layer_streaming/mixed_runtime.py",
                "layer_streaming/attention/paged/reference.py", "layer_streaming/kv/cuda_writer.py",
                "tools/native_d2_identity.py", "tools/release_d2_capture.py"}
    demand(required <= obs["runtime_sources"].keys() and
           "tools/native_sdpa_capture.py" in observed["sources"], "missing loaded source")
    for table in (observed["sources"], obs["runtime_sources"]):
        for key, value in table.items():
            path = root / key
            demand(not Path(key).is_absolute() and path.resolve().is_relative_to(root) and
                   path.is_file() and digest(path) == value, "source changed: "+key)


def check_planned_arguments(ident, entry, service):
    from layer_streaming.entry_manifest import service_arguments
    expected = service_arguments(entry["profile"], Path(entry["checkpoint"]).resolve(),
                                 service["configured_limits"], entry["native"])
    demand(ident["args"] == expected, "HF planning arguments differ from the actual service")


def check_weights(ident, entry, service):
    from layer_streaming.benchmarking import comparison_fingerprint as fingerprint
    frozen = ident["checkpoint"]
    index = Path(entry["checkpoint"]) / "model.safetensors.index.json"
    demand(digest(index) == frozen[index.name], "weight index")
    mapping = read(index)["weight_map"]
    shards = {k:v for k,v in frozen.items() if k.endswith(".safetensors")}
    demand(shards and set(shards) == set(mapping.values()), "weight shard inventory")
    weights = fingerprint(dict(weight_map=mapping, shards=shards))
    tokenizer = fingerprint(ident["tokenizer"])
    demand(weights == service["weights_sha256"] and tokenizer == service["tokenizer_sha256"]
           and frozen["config.json"] == service["model_config_sha256"]
           and fingerprint(dict(weights=weights, config=frozen["config.json"], tokenizer=tokenizer))
               == entry["checkpoint_sha256"], "checkpoint identity")
    demand(service["plan_sha256"] == fingerprint({k:v for k,v in service.items() if k != "plan_sha256"}),
           "service plan drift")


def check_entry_pair(candidate, reference):
    demand(reference["profile"] == "native_practical_sdpa"
           and candidate == dict(reference, profile="native_gather_sdpa"),
           "C8 and HF entries must match except for the SDPA profile")


def check_practical_reference(receipt, *, root=None):
    """HF is always produced by the clean candidate controller, even for the C8 comparison."""
    import re
    base = Path(root or Path(__file__).resolve().parents[1]).resolve()
    ident = receipt["identity"]
    source = ident["source"]
    def git(*args):
        return subprocess.check_output(["git", "-C", str(base), *args], text=True).strip()
    demand(ident.get("argv_schema") == "native_practical_sdpa_hf_v1"
           and ident.get("reference_profile") == "native_practical_sdpa"
           and ident.get("abi") == str(torch.ops.aten.scaled_dot_product_attention.default._schema)
           and ident["device"]["torch"] == "2.4.1+cu121" and ident["device"]["cuda_build"] == "12.1"
           and re.fullmatch(r"[0-9a-f]{32}", ident.get("session_id", ""))
           and re.fullmatch(r"[0-9a-f]{64}", ident.get("policy_sha256", "")), "wrong practical HF identity")
    demand(git("rev-parse", "HEAD", "HEAD^{tree}").splitlines() == [source["head"], source["tree"]]
           and source["dirty"] is False and not git("status", "--porcelain"), "wrong HF producer checkout")
    loaded = receipt["runtime_sources"]
    demand({"tools/release_d2_capture.py", "tools/d2_reference_execution.py",
            "tools/native_d2_identity.py", "layer_streaming/entry_manifest.py"} <= loaded.keys(),
           "missing HF runtime sources")
    for name, value in loaded.items():
        path = base/name
        demand(not Path(name).is_absolute() and path.resolve().is_relative_to(base)
               and path.is_file() and digest(path) == value, "changed HF runtime source: "+name)


def inputs(hf_dir, captures, contract, *, repo=None, reference_entry=None):
    from layer_streaming.entry_manifest import SDPA
    from tools.qualify_release_d2 import actual_geometry, load_arm, bind_geometry
    from tools.d2_reference_execution import verify_reference, verify_hf_implementation, RESIDENT
    from tools.qualify_generic_decode import ROOT, source_id
    from tools.release_d2_routes import validate_routes
    from tools.native_d2_identity import validate_work, expected_executor, native_identity

    receipt, hf = load_arm(hf_dir)
    ident = receipt["identity"]
    layers, vocab = actual_geometry(ident)
    bind_geometry("hf", hf, layers, vocab)
    check_practical_reference(receipt)
    demand(receipt["arm"] == "hf" and ident["dtype"] == "bf16" and not ident["source"]["dirty"],
           "unclean or non-HF reference")
    verify_reference(hf["reference_execution"], expected_mode=RESIDENT, ident=ident)
    verify_hf_implementation(hf, ident["checkpoint_config_utf8"], ident["transformers"])
    case = ident["case"]
    sm = ident["device"]["sm"]
    checkout = source_id()
    c8 = repo is not None
    if c8:
        demand(ROOT.resolve() == c8_root(repo) and SDPA == "native_gather_sdpa", "wrong C8 runtime")
    else:
        demand(SDPA == "native_practical_sdpa", "unexpected SDPA profile")
    if reference_entry is not None:
        demand(c8 and digest(reference_entry) == ident["entry_manifest_sha256"], "HF entry digest mismatch")
    expected = native_identity(sm)
    # Score offline even when Python runs a CPU torch wheel. The two actors
    # must use exactly the same installed packages and CUDA runtime.
    deps = ident["native"]["dependencies"]
    demand(deps.keys() == expected["dependencies"].keys() and all(deps.values())
           and deps["torch"] == ident["device"]["torch"]
           and deps["transformers"] == ident["transformers"], "HF dependency identity")
    expected["dependencies"] = deps
    if not c8:
        demand(ident["native"] == expected and ident["source"] == checkout, "reference implementation drift")
        from layer_streaming.model_registry import resolve_model
        from tools.release_d2_routes import validate_sdpa_operands
        from tools.native_d2_identity import TRANSFER_SOURCES
        frozen = json.loads(ident["checkpoint_config_utf8"])
        heads = resolve_model(frozen).family.dense_math.heads(frozen)
        geometry = (heads.query_heads, heads.key_value_heads, heads.head_dim)
    executor = expected_executor(ident)
    hidden = json.loads(ident["checkpoint_config_utf8"])["hidden_size"]
    storage = "streamed" if executor.stream_lm_head else "resident"
    prompts = {r["id"]: len(r["prompt_ids"]) for r in case["requests"]}
    hf_ops = [{"layer": i, "ops": {"aten::_scaled_dot_product_flash_attention": 1}} for i in range(layers)]
    for role in ("teacher", "free"):
        for r in case["requests"]:
            demand(hf[role][r["id"]]["ops"] == [hf_ops]*(1+len(r["forced_ids"])), "HF physical ops")
    caps, proof, runs = {}, {}, set()
    version, pin, entry_sha = None, None, None
    for directory in captures:
        obs = read(directory/"observed.json")
        check_sources(obs, ROOT, checkout, expected)
        if not c8:
            demand(obs.get("policy_sha256") == ident["policy_sha256"]
                   and obs.get("session_id") == ident["session_id"]
                   and {"tools/d3_capture.py", "tools/d3_operand_proof.py", *TRANSFER_SOURCES}
                   <= obs["runtime_sources"].keys(),
                   "wrong authorization or missing operand capture")
        entry = read(directory/"entry.json")
        entry_sha = entry_sha or digest(directory/"entry.json")
        if reference_entry is not None:
            check_entry_pair(entry, read(reference_entry))
        else:
            demand(entry_sha == ident["entry_manifest_sha256"], "wrong HF manifest")
        demand(obs["run_id"] not in runs and obs["started_ns"] < obs["ended_ns"]
               and type(obs["pid"]) is int and obs["pid"] > 0, "duplicate or incomplete run")
        runs.add(obs["run_id"])
        demand(obs["card"] == ident["device"] and obs["torch"] == ident["device"]["torch"]
               and obs["case_sha256"] == digest(directory/"case.json") == ident["case_sha256"]
               and case == read(directory/"case.json")
               and obs["entry_sha256"] == digest(directory/"entry.json") == entry_sha
               and entry["native"]["sm"] == sm and entry["profile"] == obs["operator"] == SDPA
               and entry["checkpoint_sha256"] == ident["entry_checkpoint_sha256"]
               and obs["storage"] == storage, "machine, model, entry or input drift")
        identity = (obs["commit_tree"], obs["source"])
        if version is None:
            version = identity
        demand(version == identity and obs["runtime_sources"], "mixed candidate captures")
        roles = obs["roles"]
        if not c8 and {"free","free-ordinary"}.intersection(roles):
            demand({"tools/replay_validation_service.py","layer_streaming/service.py","layer_streaming/chat.py"}
                   <= obs["runtime_sources"].keys(),"missing service or HTTP evidence source")
        demand(roles and not (roles.keys()-ROLES) and not (roles.keys() & caps.keys()), "unexpected roles")
        demand(len(roles) == 1 or not roles.keys() & {"serial","serial2"}, "isolated serial required")
        for role, row in roles.items():
            path = directory/(role+".pt")
            demand(digest(path) == row["digest"], "raw payload changed "+role)
            cap = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
            bind_geometry(role, cap, layers, vocab)
            service = cap["entry_identity"]
            if pin is None:
                pin = service
                check_weights(ident, entry, service)
                if not c8:
                    check_planned_arguments(ident, entry, service)
            demand(pin == service == row["entry"] and service["profile"] == SDPA
                   and service["executor"] == executor.executor_type.__module__+"."+executor.executor_type.__qualname__
                   and service["phase_providers"] == dict(prefill="gather_sdpa_prefill", decode=SDPA)
                   and service["production_admitted"] is False
                   and service["native"] == entry["native"]
                   and all(service["configured_limits"][k] == v for k,v in entry["limits"].items())
                   and obs["hidden_size"] == hidden
                   and obs["chunk_bytes"] == service["configured_limits"]["vocab_chunk_mib"] * 1024**2
                   and service["writer"] == obs["source"]["writer"]
                   and service["checkpoint_sha256"] == entry["checkpoint_sha256"]
                   and service["dtype"] == "torch.bfloat16" and service["device"] == "cuda:0"
                   and row["end_pages"] == cap["kv_allocated_at_end"] == 0
                   and row["events"] == len(cap["events"]), "service drift or KV leak")
            for call in cap["calls"]:
                if c8:
                    demand("output_indices" not in call, "compact capture under C8")
                    continue
                indices = [i for i,(owner,pos) in enumerate(zip(call["owners"],call["positions"],strict=True))
                           if call["phase"] == "decode" or pos[-1]+1 == prompts[owner]]
                demand(call["output_indices"] == indices, "compact projection owner mismatch")
            if c8:
                validate_routes(cap["calls"], cap["events"], layers, provider=SDPA)
                physical = None
            else:
                physical = validate_sdpa_operands(cap["calls"], cap["events"], layers, geometry,
                    attention_mode=entry["native"].get("attention_mode","requestwise"),
                    page_size=entry["limits"]["page_size"])
                demand(physical == row["physical"], "attention dispatch summary drift")
            validate_work(cap, layers, service["writer"], vocab, storage,
                          prompt_lengths=prompts, hidden_size=obs["hidden_size"], chunk_bytes=obs["chunk_bytes"])
            if not c8 and "dense_compute_mode" in entry["native"]:
                from tools.practical_device_evidence import _load
                from tools.t07_formal_capture import bind_capture
                device = directory/(role+".device.json")
                demand(digest(device) == row["device_sha256"], "different formal device record")
                bind_capture(cap, _load(device))
            caps[role] = cap
            proof[role] = dict(run=obs["run_id"], pid=obs["pid"], digest=row["digest"], physical=physical,
                               path=str(path.resolve()), start=obs["started_ns"], end=obs["ended_ns"],
                               observed_sha256=digest(directory/"observed.json"))
    demand(caps.keys() == ROLES and proof["serial"]["pid"] != proof["serial2"]["pid"],
           "missing role or repeated serial process")
    demand(proof["serial"]["end"] <= proof["serial2"]["start"]
           or proof["serial2"]["end"] <= proof["serial"]["start"], "overlapping serial runs")
    coverage = check_coverage(case, caps, read(contract), ident["case_sha256"], entry_sha, c8=c8)
    context = dict(scope="PRACTICAL_NUMERICAL_ONLY", card=ident["device"], model=ident["checkpoint_name"],
                   coverage=coverage, contract_sha256=digest(contract), entry_sha256=entry_sha,
                   hf_entry_sha256=ident["entry_manifest_sha256"], scorer_sha256=digest(Path(__file__)),
                   profile=SDPA, quality_sha256=digest(Path(__file__).with_name("practical_quality.py")),
                   commit_tree=version[0], case_sha256=ident["case_sha256"], checkpoint=pin["checkpoint_sha256"],
                   hf_raw_sha256=receipt["raw_sha256"], hf_run=receipt["run_id"], captures=proof)
    return case, hf, caps, vocab, context


def replay_case(folder, *, contract):
    """Recompute the six-arm grade and compare the complete saved row stream and report."""
    from tools.practical_campaign import GROUPS
    from tools.practical_device_evidence import _load
    from tools.t06_gemm_proof import _same
    folder = Path(folder)
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        case, hf, caps, vocab, context = inputs(folder/"hf", [folder/g for g in GROUPS], Path(contract))
        rows = folder/"score"/"rows.jsonl"
        demand(rows.is_file() and not rows.is_symlink(), "missing formal score rows")
        with rows.open("rb") as saved:
            class Compare:
                def write(self, line):
                    demand(saved.readline() == line.encode("utf8"), "changed or missing score row")
            report = score_case(case, hf, caps, vocab, Compare())
            demand(not saved.read(1), "extra unscored row")
        report.update(context, rows_sha256=digest(rows))
        report["service_status"] = report["service_quality"]["status"]
        stored = _load(folder/"score"/"report.json")
        demand(_same(json.loads(json.dumps(report,allow_nan=False)),stored), "changed six-role report")
        return stored
    finally:
        torch.set_num_threads(previous)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--repo", type=Path, help="Use only frozen C8's validators in an isolated interpreter")
    p.add_argument("--reference-entry", type=Path, help="Original same-device practical HF manifest for C8")
    p.add_argument("--hf", type=Path, required=True)
    p.add_argument("--captures", nargs="+", type=Path, required=True)
    p.add_argument("--contract", type=Path, required=True, help="predeclared D2 capacity contract")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    if args.repo is not None and __package__:
        return subprocess.call([sys.executable, "-I", "-B", str(Path(__file__).resolve()),
                                *(sys.argv[1:] if argv is None else argv)])
    args.out.mkdir(parents=True, exist_ok=False)
    try:
        torch.set_num_threads(1)
        case, hf, caps, vocab, context = inputs(args.hf, args.captures, args.contract,
                                               repo=args.repo, reference_entry=args.reference_entry)
        with (args.out/"rows.jsonl").open("x", encoding="utf8") as stream:
            report = score_case(case, hf, caps, vocab, stream, c8=args.repo is not None)
        report.update(context, rows_sha256=digest(args.out/"rows.jsonl"))
        report["service_status"] = report["service_quality"]["status"]
        status = 0 if review(report) else 1
    except Exception:
        report = dict(scope="INCOMPLETE", error=traceback.format_exc())
        status = 2
    with (args.out/"report.json").open("x", encoding="utf8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(json.dumps({k:report[k] for k in ("scope","model","case_id","practical","fixed_trajectory_pass","service_status","strict","error") if k in report}))
    return status


if __name__ == "__main__":
    sys.exit(main())
