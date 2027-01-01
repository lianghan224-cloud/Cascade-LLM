"""Service-quality evidence for greedy delivery. No torch or project imports.

Evaluate only predictions actually delivered on the same input history as HF.
A fork includes the row predicting it. Later rows have different contexts.
No free-generation row contributes to the fixed-trajectory denominator.
"""
import math

FORCED = ("teacher", "teacher-ordinary", "serial", "serial2")
FREE = ("free", "free-ordinary")
PHASES = ("prefill", "decode")
ROLES = frozenset(FORCED + FREE)


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def summarize(rows):
    if not rows:
        return None
    n = len(rows)
    hits = sum(r["hf"] == r["candidate"] for r in rows)
    top5 = sum(r["top5_hits"] for r in rows)
    kl = math.fsum(r["kl"] for r in rows) / n
    cosine = min(r["cosine"] for r in rows)
    return dict(rows=n, top1_hits=hits, top5_hits=top5, mean_kl_hf_to_cascade_nats=kl,
                min_raw_cosine=cosine, practical_pass=(100*hits >= 99*n and 100*top5 >= 98*5*n
                                                       and kl <= .001 and cosine >= .995))


def passes(stats):
    positions, hits, top5 = (stats[k] for k in ("rows", "top1_hits", "top5_hits"))
    kl, cosine = stats["mean_kl_hf_to_cascade_nats"], stats["min_raw_cosine"]
    require(type(positions) is type(hits) is type(top5) is int and positions > 0 and 0 <= hits <= positions
            and 0 <= top5 <= 5*positions and type(kl) in (float, int) and math.isfinite(kl)
            and kl >= -1e-12 and type(cosine) in (float, int) and -1 <= cosine <= 1,
            "malformed practical phase")
    require(stats.get("top1_rate",hits/positions) == hits/positions and stats.get("top5_overlap",top5/(5*positions)) == top5/(5*positions),
            "inconsistent practical rates")
    return 100*hits >= 99*positions and 100*top5 >= 98*5*positions and kl <= .001 and cosine >= .995


def decisions(by_role, repeats, service):
    """A missing free phase (e.g. every prompt forked) cannot qualify timing."""
    require(set(by_role) == ROLES and repeats and all(type(x) is bool for x in repeats.values()),
            "missing numerical role or serial repeats")
    roles = {}
    for role, phases in by_role.items():
        require(set(phases) <= set(PHASES), "unknown numerical phase")
        for stats in phases.values():
            require(stats["practical_pass"] is passes(stats), "inconsistent practical phase")
        roles[role] = set(phases) == set(PHASES) and all(s["practical_pass"] for s in phases.values())
    fixed = all(repeats.values()) and all(roles[r] for r in FORCED)
    return dict(role_pass=roles, fixed_trajectory_pass=fixed,
                practical=fixed and all(roles[r] for r in FREE) and service["eligible"])


def comparison_ranges(report):
    """Yield the exact positions eligible for each owner and projection."""
    paths = report["natural_by_role"]
    owners = set(report["serial_independent_bitwise"])
    runs = report["observations"]
    require(all(set(runs[r]["rows"]) == owners for r in ("teacher","free","serial","serial2")),
            "missing observed owners")
    for k in owners:
        full = paths["free"][k]
        p = full["prompt_length"]
        total = p + len(full["hf_tokens"])-1
        cancelled = full["stop"] == "cancelled"
        for role in ROLES:
            arm = role.removesuffix("-ordinary")
            end = runs[arm]["rows"][k]
            partial = cancelled and not arm.startswith("serial")
            require(type(end) is int and (0 < end < total if partial else end == total), "service length")
            if arm == "free":
                item = paths[role][k]
                generated = max(0,end-p+1)
                require(all(item[f] == full[f] for f in ("prompt_length","stop","hf_tokens","hf_stop"))
                        and len(item["candidate_tokens"]) == generated, "different free request or trajectory")
                limit = item["same_prefix_rows"]
                fork = item["first_divergent_generated_index"]
                require(type(limit) is int and limit == (end if fork is None else p+fork)
                        and len(item["deliveries"]) == max(0,limit-p+1), "missing free delivery")
                end = limit
            yield role, k, p, range(p-1 if arm != role else 0, end)


def review(report):
    """Recompute all six decisions from the report, independently of its pass flags."""
    require(report.get("scope") == "PRACTICAL_NUMERICAL_ONLY" and report["coverage"]["passed"] is True,
            "incomplete numerical evidence")
    require(type(report.get("fixed_trajectory_pass")) is bool, "missing fixed-trajectory decision")
    repeats = report["serial_independent_bitwise"]
    try:
        paths = report["natural_by_role"]
        service = quality(paths["free-ordinary"], repeats)
    except (KeyError, TypeError, IndexError) as exc:
        raise ValueError("missing or malformed ordinary service evidence") from exc
    require(service == report.get("service_quality") and report.get("service_status", service["status"])
            == service["status"], "ordinary service quality mismatch: "+service["status"])
    require(set(paths) == set(FREE), "missing diagnostic trajectory")
    diagnostic = quality(paths["free"], repeats)
    by_role = report["by_role"]
    verdict = decisions(by_role, repeats, service)
    require(all(report.get(k) == value for k, value in verdict.items())
            and type(report["practical"]) is bool, "inconsistent six-arm decision")
    counts = {r: dict.fromkeys(PHASES, 0) for r in ROLES}
    for role, _, p, positions in comparison_ranges(report):
        counts[role]["prefill"] += max(0,min(positions.stop,p)-positions.start)
        counts[role]["decode"] += max(0,positions.stop-p)
    for role, expected in counts.items():
        require({p: s["rows"] for p, s in by_role[role].items()} ==
                {p: n for p, n in expected.items() if n}, "wrong same-prefix denominator")
    # Diagnostic Prefill additionally includes all non-delivery prompt rows.
    for role, phase in (("free","decode"),("free-ordinary","prefill"),("free-ordinary","decode")):
        stats = (diagnostic if role == "free" else service)["phases"][phase]
        if stats:
            require(stats.items() <= by_role[role][phase].items(),
                    "free projection differs from delivered predictions")
    return verdict["practical"]


def quality(trajectories, owners):
    """Recompute the public verdict from same-prefix delivery evidence.

    No new cutoff for a 'small' logit margin. Report the actual margin. A
    plausible top-two flip can meet the practical rate; a short inconclusive
    sample remains REVIEW, distinct from a distribution failure.
    """
    require(owners and set(trajectories) == set(owners), "missing service owners")
    phases = {"prefill": [], "decode": []}
    investigate, forks = [], []
    for owner, item in trajectories.items():
        tokens, target = item["candidate_tokens"], item["hf_tokens"]
        p, stop = item["prompt_length"], item["stop"]
        require(type(p) is int and p > 0 and item["hf_stop"] == "max_new_tokens_eos_disabled"
                and stop in ("cancelled", "finished") and len(target) > 1
                and all(type(t) is int and t >= 0 for t in tokens + target)
                and (len(tokens) == len(target) if stop == "finished" else len(tokens) < len(target)),
                "invalid delivery or stop")
        fork = next((i for i, (x, y) in enumerate(zip(tokens, target)) if x != y), None)
        n = len(tokens) if fork is None else fork+1
        deliveries = item["deliveries"]
        require(fork == item["first_divergent_generated_index"] and len(deliveries) == n
                and (item["same_prefix_rows"] == p+n-1 if n else 0 <= item["same_prefix_rows"] < p),
                "missing or post-fork evidence")
        for i, r in enumerate(deliveries):
            phase = "decode" if i else "prefill"
            top, second, chosen = (r[k] for k in ("hf_top_logit", "hf_second_logit", "hf_candidate_logit"))
            require(all(math.isfinite(x) for x in (top,second,chosen)) and top >= second
                    and (chosen == top if r["hf"] == r["candidate"] else chosen <= second)
                    and (r["candidate"] != r["hf_second"] or chosen == second)
                    and r["hf_top2_gap"] == top-second and r["hf_candidate_gap"] == top-chosen,
                    "invalid same-prefix row logit gaps")
            require(r["position"] == p+i-1 and r["phase"] == phase and r["generated_index"] == i
                    and tokens[i] == r["candidate"] and target[i] == r["hf"]
                    and type(r["hf_second"]) is int and r["hf_second"] >= 0 and r["hf"] != r["hf_second"]
                    and math.isfinite(r["hf_top2_gap"]) and r["hf_top2_gap"] >= 0
                    and type(r["top5_hits"]) is int and 0 <= r["top5_hits"] <= 5
                    and math.isfinite(r["kl"]) and r["kl"] >= -1e-12 and -1 <= r["cosine"] <= 1,
                    "invalid same-prefix row")
            phases[phase].append(r)
            if i == fork:
                forks.append(owner)
                # A tie can include more than two IDs. Stable ranking still drives
                # Top-1 and Top-5. Risk is a property of values, not ID order.
                if chosen < second or r["kl"] > .001 or r["cosine"] < .995:
                    investigate.append(owner)
    stats = {k: summarize(rows) for k, rows in phases.items()}
    if not all(stats.values()):
        # Keep the risk list even when no same-prefix decode was delivered.
        verdict = "INSUFFICIENT"
    elif investigate:
        verdict = "INVESTIGATE"
    elif all(s["practical_pass"] for s in stats.values()):
        verdict = "PASS"
    elif forks and all(s["mean_kl_hf_to_cascade_nats"] <= .001 and s["min_raw_cosine"] >= .995
                       and 100*s["top5_hits"] >= 98*5*s["rows"] for s in stats.values()):
        verdict = "REVIEW"
    else:
        verdict = "FAIL"
    return dict(status=verdict, arm="free-ordinary", phases=stats, divergent_owners=sorted(forks),
                investigate=sorted(investigate), eligible=verdict == "PASS")
