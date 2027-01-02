"""Check a pre-declared D2 capacity experiment. No imports from model or hardware.
The existing grader still checks token values, ownership, dispatch and numerical quality.
"""
import hashlib
import json
import re

SCHEMA = "cascade.d2.capacity.v1"


def need(condition, message):
    if not condition:
        raise ValueError(message)


def check_contract(case, policy, case_sha, entry_sha):
    need(type(policy) is dict and set(policy) == {
        "schema", "case_sha256", "entry_sha256", "mode", "prefill_peak", "decode_peak"
    } and policy["schema"] == SCHEMA, "missing or invalid coverage contract")
    for name, actual in (("case_sha256", case_sha), ("entry_sha256", entry_sha)):
        need(isinstance(actual, str) and re.fullmatch("[0-9a-f]{64}", actual)
             and policy[name] == actual, "unbound " + name)
    lim = case["limits"]
    for field in ("prefill_peak", "decode_peak"):
        n = policy[field]
        need(type(n) is int and n == lim["max_batch_requests"] and n > 0,
             "capacity experiment requires declared maximum " + field)
    requests = case["requests"]
    changed = any(r.get("admit_tick", 0) or r.get("cancel_tick") is not None for r in requests)
    need(policy["mode"] == ("dynamic" if changed else "fixed_chunks"), "wrong coverage mode")
    if changed:
        need(any(r.get("cancel_tick") is not None for r in requests)
             and any(r.get("admit_tick", 0) > 0 for r in requests), "need cancellation and late join")


def check_calls(case, calls, policy, serial):
    """Width refers to owners per scheduled step. A Gather can issue several SDPA calls."""
    limits = case["limits"]
    chunk = limits["prefill_chunk_tokens"]
    specs = {r["id"]: r for r in case["requests"]}
    chunks = {k: [] for k in specs}
    decoded = dict.fromkeys(specs, 0)
    widths = {"prefill": [], "decode": []}
    peak = max_tokens = max_row = 0
    late_join = False
    prior_decode = set()
    admitted = {}
    for tick, c in enumerate(calls):
        owners, phase = c["owners"], c["phase"]
        active = {a[0] for a in c["active"]}
        need(c["tick"] == tick and phase in widths, "invalid tick or phase")
        need(owners and len(set(owners)) == len(owners) and set(owners) <= active <= specs.keys(),
             "owner or phase mismatch")
        need(len(active) == len(c["active"]), "duplicate active owner")
        peak = max(peak, len(active))
        for k in active:
            admitted.setdefault(k, tick)
            if not serial:
                r = specs[k]
                need(tick >= r.get("admit_tick", 0)
                     and (r.get("cancel_tick") is None or tick < r["cancel_tick"]), "owner outside lifetime")
        widths[phase].append(len(owners))
        total = sum(map(len, c["ids"]))
        need(total <= limits["max_batch_tokens"], "work budget exceeded")
        if phase == "prefill":
            max_tokens = max(max_tokens, total)
            max_row = max(max_row, max(map(len, c["ids"])))
        else:
            for key in owners:
                if (specs[key].get("admit_tick", 0) > 0 and key not in prior_decode
                        and (prior_decode & set(owners)) - {key}):
                    late_join = True
            prior_decode.update(owners)
        for k, ids, positions in zip(owners, c["ids"], c["positions"], strict=True):
            start = sum(chunks[k]) + decoded[k]
            n = len(ids)
            prompt = specs[k]["prompt_ids"]
            need(n > 0 and positions == list(range(start, start + n)), "gap or stale position")
            if phase == "prefill":
                need(not decoded[k] and n <= chunk and ids == prompt[start:start+n], "invalid Prefill")
                chunks[k].append(n)
            else:
                need(n == 1 and start >= len(prompt), "invalid Decode")
                decoded[k] += n
    for phase in widths:
        target = 1 if serial else policy[phase + "_peak"]
        need(max(widths[phase], default=0) == target, phase + " peak is not " + str(target))
    need(peak <= (1 if serial else limits["max_active"]), "peak active exceeded")
    for k, r in specs.items():
        length = len(r["prompt_ids"])
        got = sum(chunks[k]) + decoded[k]
        expected = length + len(r["forced_ids"])
        if serial or policy["mode"] == "fixed_chunks":
            expected_chunks = [min(chunk, length-i) for i in range(0, length, chunk)]
            need(chunks[k] == expected_chunks, "wrong Prefill partition for " + k)
        if not serial and r.get("cancel_tick") is not None:
            need(0 < got < expected, "missing interrupted prefix")
        else:
            need(got == expected, "incomplete trajectory for " + k)
    if policy["mode"] == "dynamic" and not serial:
        need(peak == limits["max_active"] and max_tokens == limits["max_batch_tokens"]
             and max_row == chunk, "dynamic active/token/chunk boundaries not exercised")
        need(late_join, "no new request joined prior Decode work")
        for k, spec in specs.items():
            t = spec.get("cancel_tick")
            if t is not None:
                need(0 < t < len(calls) and k in {row[0] for row in calls[t-1]["active"]},
                     "no active owner at cancellation")
                need(any(start >= t and key != k for key, start in admitted.items()),
                     "no replacement admission")
    return dict(prefill_widths=sorted(set(widths["prefill"])), decode_widths=sorted(set(widths["decode"])),
                peak_active=peak, max_prefill_tokens=max_tokens, max_prefill_row=max_row,
                chunks=chunks, decode_rows=decoded)


def evaluate(case, caps, policy, case_sha, entry_sha, *, practical=False):
    result = {"passed": False, "observed": {}, "schema": SCHEMA}
    try:
        check_contract(case, policy, case_sha, entry_sha)
        result["contract_id"] = hashlib.sha256(json.dumps(
            policy, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        need(set(caps) == {"teacher", "s1", "s2", "free"}, "need both serial captures")
        for role in ("teacher", "s1", "s2", "free"):
            cap = caps[role]
            serial = role in ("s1", "s2")
            need(cap["projection"] == "diagnostic_all", "missing diagnostic")
            rows = check_calls(case, cap["calls"], policy, serial)
            result["observed"][role] = rows
            if not serial:
                normal = cap["ordinary_control"]
                if practical:
                    # Only a full practical capture can claim independent compact
                    # coverage. Never accept arbitrary differing token histories.
                    from .release_d2_evidence import check_ordinary_projection
                    check_ordinary_projection(cap, normal, practical=True, case=case, arm=role)
                else:
                    need(normal["projection"] == "ordinary_selected" and normal["calls"] == cap["calls"],
                         "ordinary trajectory differs")
                need(rows == check_calls(case, normal["calls"], policy, False), "ordinary coverage differs")
        result["passed"] = True
    except (KeyError, ValueError, TypeError, IndexError, AttributeError) as error:
        result["reason"] = str(error)
    return result
