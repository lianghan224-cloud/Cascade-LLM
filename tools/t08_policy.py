"""Versioned T08 scoring. Only the raw replay can establish provenance and L1.

Do not use a stand-alone numerical verdict for service or deployment admission.
The four-metric field and historical strict counters remain available separately.
"""
import math

from .practical_device import require
from .practical_quality import PHASES, passes, summarize
from .t07_selection import digest as pin

VERSION = "cascade.t08.r7.v1"


def limits(stats, outside):
    """Integer numerators, unrounded means, and a zero per-element failure budget."""
    require(type(outside) is int and outside >= 0, "invalid element count")
    n = stats["rows"]
    failed = []
    if not passes(stats):
        if 100 * stats["top1_hits"] < 99 * n:
            failed.append("top1")
        if 100 * stats["top5_hits"] < 98 * 5 * n:
            failed.append("stable_top5")
        if stats["mean_kl_hf_to_cascade_nats"] > .001:
            failed.append("mean_kl")
        if stats["min_raw_cosine"] < .995:
            failed.append("raw_cosine")
    if outside:
        failed.append("element")
    return failed


def row_check(row):
    require(row.get("policy") == VERSION and row.get("phase") in PHASES,
            "unversioned or invalid comparison row")
    n = row.get("vocab")
    require(type(n) is int and n >= 10, "missing vocabulary")
    for k, high in (("top5_hits", 5), ("hf", n-1), ("candidate", n-1),
                    ("outside", n), ("outside64", n)):
        v = row.get(k)
        require(type(v) is int and 0 <= v <= high, "invalid score field "+k)
    for k in ("bitwise", "ordered_top10", "stable_top10"):
        require(type(row.get(k)) is bool, "invalid flag "+k)
    for k, low, high in (("kl", -1e-12, math.inf), ("cosine", -1., 1.), ("max_abs", 0., math.inf)):
        v = row.get(k)
        require(type(v) in (int, float) and math.isfinite(v) and low <= v <= high, "invalid "+k)
    for field in ("outside", "outside64"):
        first = row.get("first_"+field)
        require((type(first) is int and 0 <= first < n) if row[field] else first is None,
                "inconsistent element evidence")
    hashes = [row.get(k) for k in ("reference_sha256", "candidate_sha256")]
    require(all(type(x) is str and len(x) == 64 and all(c in "0123456789abcdef" for c in x)
                for x in hashes) and row["bitwise"] is (hashes[0] == hashes[1]),
            "missing or conflicting logits identities")
    require(not row["bitwise"] or (not row["outside64"] and not row["outside"]
            and not row["max_abs"] and row["ordered_top10"] and row["stable_top10"]
            and row["hf"] == row["candidate"] and row["top5_hits"] == 5
            and row["kl"] == 0 and row["cosine"] == 1), "inconsistent lossless row")


def decision(rows, *, role, reference, exact, case_sha256, service=None, different_prefix=()):
    require(type(exact) is bool and type(reference) is str and reference, "unregistered comparison")
    for row in rows:
        row_check(row)
    require(len({r["vocab"] for r in rows}) <= 1, "inconsistent vocabulary")
    counts = {}
    reasons = []
    for phase in PHASES:
        values = [r for r in rows if r["phase"] == phase]
        outside = sum(v["outside64"] for v in values)
        stats = summarize(values)
        failures = limits(stats, outside) if stats else ["missing"]
        counts[phase] = dict(stats=stats, outside=outside, reasons=failures)
        reasons.extend(phase+"."+k for k in failures)
    if exact and (different_prefix or any(not r["bitwise"] for r in rows)):
        reasons.append("non_exact")
    if role == "free-ordinary" and (service is not None or reference in {"Hf", "arm"}) and (not service or service.get("eligible") is not True
                                    or service.get("status") != "PASS"):
        reasons.append("service")
    return dict(version=VERSION, role=role, reference=reference, exact=exact, case=case_sha256,
                evidence=pin([rows, different_prefix, service]), phases=counts,
                outside=sum(v["outside"] for v in counts.values()), reasons=reasons,
                passed=not reasons)


def panel(case, pairs, controls, *, full):
    """Do not let selected ordinary roles stand in for a full six-role suite."""
    from .t07_scenes import ROLES
    require(type(full) is bool and bool(pairs) and set(pairs) <= set(ROLES)
            and full is (set(pairs) == set(ROLES)), "mislabelled control scope")
    require(set(controls) in ({"single"}, {"single", "pp"}), "missing execution controls")
    expected = {"hf_single": ("Hf", False)}
    if "pp" in controls:
        expected.update(hf_pp=("Hf", False), single_pp=("single", True))
    required = {}
    if {"serial", "serial2"} <= pairs.keys():
        required["repeat"] = ("serial2", "serial", True)
    if {"serial", "teacher"} <= pairs.keys():
        required["batch"] = ("teacher", "serial", False)
    for arm in ("free", "teacher"):
        if {arm, arm+"-ordinary"} <= pairs.keys():
            required["projection_"+arm] = (arm+"-ordinary", "diagnostic", False)
    failures = []
    checked = {}
    case_hash = pin(case)
    def add(key, value, role, reference, exact):
        result = value.get("r7", {})
        require(value.get("rows") is not None and result.get("version") == VERSION
                and result.get("case") == case_hash and result.get("role") == role
                and result.get("reference") == reference and result.get("exact") is exact
                and type(result.get("passed")) is bool and value.get("passed") is result["passed"],
                "missing or inconsistent R7 comparison")
        recalculated = decision(value["rows"], role=role, reference=reference, exact=exact,
                                case_sha256=case_hash, service=value.get("service"),
                                different_prefix=value["different_prefix"])
        require(pin(result) == pin(recalculated), "score and decision disagree")
        checked[key] = pin(result)
        if not result["passed"]:
            failures.append(key)
    for role, group in pairs.items():
        require(group.keys() == expected.keys(), "missing or extra registered pair")
        for label, value in group.items():
            add(role+"/"+label, value, role, *expected[label])
    for name, c in controls.items():
        require(c.get("comparisons", {}).keys() == required.keys(), "incomplete controls")
        for label, value in c.get("comparisons", {}).items():
            add(name+"/"+label, value, *required[label])
    return dict(version=VERSION, scope="full" if full else "subset", roles=sorted(pairs),
                case=case_hash, comparisons=checked, failed=sorted(failures), passed=not failures)


def require_panel(report, case=None):
    """Validate owner coverage and binds between role pairs before consuming a panel.

    Raw identity and tensor replay remain mandatory at the archive and campaign
    boundaries. A coherent numerical panel alone does not prove provenance.
    """
    from .t07_scenes import ROLES
    from .t08_score import replay_comparison
    gate = report.get("r7", {})
    require(case is not None and gate.get("version") == VERSION and gate.get("passed") is True
            and report.get("passed") is True and report.get("qualification") is False
            and report.get("pairs") and report.get("controls"), "missing or failed R7 gate")
    pairs = report["pairs"]
    controls = report["controls"]
    full = set(pairs) == set(ROLES)
    expected = panel(case, pairs, controls, full=full)
    require(pin(expected) == pin(gate) and report["case"] == case["case_id"]
            and report["scope"] == ("NUMERICAL_ONLY" if full else "NUMERICAL_SUBSET"),
            "inconsistent R7 scope or comparison")
    identities = {}
    def check(value, role, left, right):
        item = value["r7"]
        replay_comparison(case, role, value, reference=item["reference"], exact=item["exact"])
        for r in value["rows"]:
            for endpoint, k in ((left, "reference_sha256"), (right, "candidate_sha256")):
                key = (endpoint, r["owner"], r["position"])
                require(identities.setdefault(key, r[k]) == r[k], "inconsistent logits across controls")
    for role, group in pairs.items():
        ref = ("Hf", "free" if role.startswith("free") else "teacher")
        for name in controls:
            check(group["hf_"+name], role, ref, (name, role))
        if "pp" in controls:
            check(group["single_pp"], role, ("single", role), ("pp", role))
    for name, record in controls.items():
        actual = record["comparisons"]
        def unequal(label):
            return [[r["owner"], r["position"]] for r in actual.get(label, {}).get("rows", [])
                    if not r["bitwise"]]
        projection = {}
        later = {}
        for label, value in actual.items():
            role = value["r7"]["role"]
            parent = role.removesuffix("-ordinary") if label.startswith("projection_") else "serial"
            check(value, role, (name, parent), (name, role))
            if label.startswith("projection_"):
                projection[parent] = unequal(label)
                later[parent] = value["different_prefix"]
        expected_lists = dict(batch=unequal("batch"), repeats=unequal("repeat"),
                              projection=projection, different_prefix=later)
        require(pin(expected_lists) == pin({k:record.get(k) for k in expected_lists}),
                "inconsistent legacy control indices")
    strict = all(s["strict"] for group in pairs.values() for s in group.values()) and all(
        not c["batch"] and not c["repeats"] and not any(c["projection"].values()) for c in controls.values())
    require(report.get("strict") is strict, "inconsistent strict diagnostic")
