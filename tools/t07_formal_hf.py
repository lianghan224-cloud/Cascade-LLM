"""Bind each short trial to the original independent p128 HF actor.

The candidate and the official reference have different execution schedules.
The join key is the frozen case request ID and absolute prefix position.
"""
from dataclasses import dataclass
import sys
from pathlib import Path

from .practical_device_evidence import _load, _stage, digest
from .practical_kineto import positive, require
from .release_d2_evidence import case_check
from .t06_gemm_proof import _same


@dataclass(frozen=True)
class Reference:
    identity: dict
    receipt: dict
    teacher: dict


def producer(wheel):
    """Capture the actual candidate runtime, separately from the HF receipt."""
    from .qualify_generic_decode import source_id, checked_sources
    from .qualify_release_d2 import wheel_pin
    from .native_d2_identity import native_identity
    source = source_id()
    require(checked_sources(source), "short candidate requires clean source")
    return dict(source=source, wheel=wheel_pin(Path(wheel)), native=native_identity("sm89"),
                python=sys.version)


def _context(stage, model, entry, panel, report):
    """Bind the completed p128 actor to the supervisor's original, frozen input suite."""
    from .t07_selection import POLICY, digest as fingerprint
    folder = stage/model/"new"/"p128"
    path = folder/"hf"
    require(not any(p.is_symlink() for p in (stage,stage/model,folder.parent,folder,path,path/"raw.pt"))
            and not (stage/"failure.json").exists(), "missing or linked p128 reference")
    summary, run = _load(stage/"summary.json"), _load(folder/"run.json")
    done, environment = _load(folder/"complete.json"), _load(stage/"environment.json")
    allocation = _load(stage/"allocation.json")
    grant = allocation["diagnostic"]
    plan = _load(stage/"plan.json")
    frozen = plan["panels"][model+"/p128"]
    require(stage == Path(grant["out"])/plan["version"][0]/report["uuid"]/report["session_id"]
            and grant["compute_compare"] is True and grant["matrix"] in ("g2","g4")
            and _same(plan, _load(Path(grant["plan"])))
            and digest(Path(grant["plan"])) == grant["plan_sha256"] == summary["plan_sha256"]
            and plan["version"] == environment["version"] and fingerprint(plan["precision"]) == POLICY
            and plan["suite_sha256"] == run["inputs"] == report["suite_sha256"]
            and plan["wheel"] == report["producer"]["wheel"]
            and plan["models"] == environment["models"]
            and frozen["files"]["entry.json"] == panel["entry_sha256"]
            and frozen["files"]["case.json"] == panel["case_sha256"]
            and frozen["checkpoint_sha256"] == entry["checkpoint_sha256"] == panel["checkpoint_sha256"]
            and frozen["checkpoint"] == entry["checkpoint"]
            and _same(frozen["controls"], entry["limits"]) and _same(frozen["native"], entry["native"]),
            "different supervised plan, policy, model or p128 inputs")
    rows = [r["evidence"] for r in summary["completed"] if r["model"] == model and r["scene"] == "p128"]
    require(summary["scope"] == "DIAGNOSTIC_ONLY" and summary["status"] == "COMPLETED"
            and summary["qualification"] is False and not summary["not_run"]
            and summary["order"] == grant["order"] == [[r["model"],r["scene"]] for r in summary["completed"]]
            and all(r["evidence"]["passed"] is True for r in summary["completed"])
            and len(rows) == 1 and rows[0]["passed"] is True and done["status"] == "PASS"
            and rows[0]["session_id"] == report["session_id"] and Path(done["hf"]) == path
            and rows[0]["complete_sha256"] == digest(folder/"complete.json")
            and rows[0]["report_sha256"] == done["report_sha256"] == digest(folder/"score"/"report.json")
            and rows[0]["device_sha256"] == digest(folder/"device-review.json")
            and done["run_sha256"] == digest(folder/"run.json")
            and done["hf_receipt_sha256"] == digest(path/"receipt.json")
            and done["finished_ns"] <= report["started_ns"]
            and run["allocation"] == allocation
            and all(all(obj[k] == report[k] for k in ("uuid","session_id"))
                    for obj in (summary, allocation))
            and all(all(obj[k] == report[k] for k in ("policy_sha256","sm","uuid"))
                    for obj in (environment, allocation))
            and environment["suite"] == report["suite_sha256"] and environment["card"] == report["card"],
            "different HF launch, assignment or diagnostic completion")
    pins = dict(summary_sha256=digest(stage/"summary.json"), plan_sha256=grant["plan_sha256"],
                allocation_sha256=digest(stage/"allocation.json"), complete_sha256=rows[0]["complete_sha256"])
    return environment, done, pins


def load_reference(stage, model, case, entry, panel, report):
    from .d2_reference_execution import verify_hf_implementation, verify_reference, RESIDENT
    from .practical_cuda_capture import _hash_rows
    from .practical_score import check_practical_reference, check_reference
    from .qualify_release_d2 import load_arm, actual_geometry, bind_geometry
    from .qualify_generic_decode import source_id
    from .native_d2_identity import native_identity
    stage = Path(stage)
    environment, done, pins = _context(stage, model, entry, panel, report)
    folder = stage/model/"new"/"p128"
    path = folder/"hf"
    receipt, data = load_arm(path)
    require(receipt == _load(path/"receipt.json") and receipt["arm"] == "hf"
            and receipt["pid"] == done["actors"]["hf"] != report["pid"]
            and 0 < receipt["started_ns"] < receipt["ended_ns"] <= done["finished_ns"],
            "overlapping or non-independent HF process")
    ident = receipt["identity"]
    runtime = report["producer"]
    check_practical_reference(receipt)
    expected = native_identity("sm89")
    # Offline CPU installations may have a different Torch build. Compare the
    # installed source and the two captured actor dependency inventories.
    deps = ident["native"]["dependencies"]
    require(deps.keys() == expected["dependencies"].keys() and all(deps.values())
            and deps["torch"] == report["card"]["torch"] == "2.4.1+cu121"
            and deps["transformers"] == ident["transformers"] == "4.51.3"
            and all(deps[k] == v for k,v in environment["packages"].items()),
            "different HF runtime versions")
    expected["dependencies"] = deps
    require(ident["native"] == runtime["native"] == expected
            and ident["source"] == runtime["source"] == source_id()
            and ident["wheel"] == runtime["wheel"] and environment["wheel"] == ident["wheel"]["sha256"]
            and environment["version"] == [ident["source"]["head"],ident["source"]["tree"]]
            and environment["python"] == runtime["python"] == ident["python"]
            and all(ident[k] == v for k,v in environment["models"][model].items())
            and ident["session_id"] == report["session_id"] and ident["policy_sha256"] == report["policy_sha256"]
            and ident["device"] == report["card"] and ident["dtype"] == "bf16"
            and ident["case_sha256"] == panel["case_sha256"] and _same(ident["case"], case)
            and ident["entry_manifest_sha256"] == panel["entry_sha256"]
            and ident["entry_checkpoint_sha256"] == entry["checkpoint_sha256"] == panel["checkpoint_sha256"],
            "unmatched p128 model, input, checkout, precision or actor identity")
    layers, vocab = actual_geometry(ident)
    bind_geometry("hf", data, layers, vocab)
    verify_reference(data["reference_execution"], expected_mode=RESIDENT, ident=ident)
    verify_hf_implementation(data, ident["checkpoint_config_utf8"], ident["transformers"])
    requests = case_check(case, vocab)
    check_reference(data, {r["id"]:r for r in requests}, vocab)
    review, paths = _stage(path, case, entry, "hf")
    require(_same(review, _load(folder/"hf-device-review.json")), "HF device review changed")
    policy = review["roles"]["hf"]["precision"]
    for owner, request in enumerate(requests, 1):
        for track in ("teacher", "free"):
            saved = data[track][request["id"]]
            observed = paths["hf"][track,owner]
            require(observed["inputs"] == saved["inputs"] and observed["tokens"] == saved["tokens"]
                    and observed["logits"] == dict(enumerate(_hash_rows(saved["logits"]))),
                    "HF tensor rows disagree with original worker observations")
    pin = dict(run_id=receipt["run_id"], pid=receipt["pid"], session_id=ident["session_id"],
               receipt_sha256=done["hf_receipt_sha256"], raw_sha256=receipt["raw_sha256"],
               device_sha256=receipt["device_sha256"], trace_sha256=receipt["trace_sha256"],
               case_sha256=ident["case_sha256"], entry_sha256=ident["entry_manifest_sha256"],
               checkpoint_sha256=ident["entry_checkpoint_sha256"], precision=policy,
               gpu_uuid=report["card"]["gpu_uuid"], vocab_size=vocab, **pins)
    return Reference(ident, pin, data["teacher"])


def score_arm(ref, report, case, entry, label, doc, outputs):
    from layer_streaming.execution_precision import verify_observations
    from .practical_score import check_planned_arguments, check_weights
    from .t05_factorial import compare_hf
    identity = doc["identity"]
    pin = ref.receipt
    require(doc["producer"] == report["producer"] and positive(doc["binding"]["pid"])
            and doc["binding"]["pid"] == report["pid"] != pin["pid"]
            and doc["binding"]["session_id"] == pin["session_id"]
            and doc["binding"]["policy_sha256"] == ref.identity["policy_sha256"]
            and doc["binding"]["uuid"] == report["uuid"]
            and doc["card"] == ref.identity["device"] == report["card"]
            and doc["vocab_size"] == pin["vocab_size"] and identity["dtype"] == "torch.bfloat16"
            and identity["checkpoint_sha256"] == pin["checkpoint_sha256"]
            and identity["configured_limits"] == entry["limits"]
            and verify_observations(doc["steps"], report["card"], pid=report["pid"]) == pin["precision"],
            "candidate and HF must share model, card, software, session and precision")
    check_weights(ref.identity, entry, identity)
    check_planned_arguments(ref.identity, entry, identity)
    return dict(schema="cascade.t07.p128.hf.v1", scope="DIRECT_HF_TEACHER_SELECTED_ROWS",
                qualification=False, arm=label, case=case["case_id"], reference=pin,
                candidate_sha256=doc["logits_sha256"],
                **compare_hf(case, ref.teacher, doc, outputs))
