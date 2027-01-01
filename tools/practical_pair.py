"""Offline common-input logit comparison of complete whole and p128 captures."""
import json
from pathlib import Path

from .practical_bench import read, require, sha


def compare_rows(requests, whole, chunked):
    """Use committed teacher inputs. Keep the first rounded, out-of-tolerance and choice differences distinct."""
    import torch
    from .practical_score import measure
    rows, first = [], {}
    for spec in requests:
        owner, p = spec["id"], len(spec["prompt_ids"])
        left, right = whole[owner], chunked[owner]
        require(len(left) == len(right) == p+len(spec["forced_ids"]), "unpaired rows")
        for i, (a,b) in enumerate(zip(left,right,strict=True)):
            diff = measure(b,a)
            row = dict(owner=owner, position=i, visible_kv=i+1, phase="prefill" if i < p else "decode",
                       generated_index=i-p+1 if i >= p-1 else None, whole_top1=diff["hf"],
                       p128_top1=diff["candidate"], bitwise=diff["bitwise"], max_abs=diff["max_abs"],
                       kl_whole_to_p128=diff["kl"], cosine=diff["cosine"], outside=diff["outside"],
                       first_outside=diff["first_outside"])
            if not row["bitwise"]:
                byte = int((a.contiguous().view(torch.uint8) != b.contiguous().view(torch.uint8)).nonzero()[0])
                row["first_differing_vocab_id"] = byte // a.element_size()
                first.setdefault("bitwise",row)
            if row["outside"]:
                first.setdefault("element", row)
            if row["whole_top1"] != row["p128_top1"]:
                first.setdefault("top1", row)
                if i >= p-1:
                    first.setdefault("delivered_top1",row)
            rows.append(row)
    return dict(first_in_request_order=first, different_rows=sum(not r["bitwise"] for r in rows),
                rows=len(rows), boundary=[r for r in rows if 127 <= r["visible_kv"] <= 132]), rows


def compare_cases(whole, chunked, dest):
    import torch
    actors, refs, reports, cases = [], [], [], []
    dest.mkdir(parents=True)
    for scene, directory in (("whole", whole), ("p128", chunked)):
        done = read(directory/"complete.json")
        report = read(directory/"score"/"report.json")
        require(sha(directory/"score"/"report.json") == done["report_sha256"] and report["case_id"] == scene
                and report["scope"] == "PRACTICAL_NUMERICAL_ONLY", "unbound pair")
        path = Path(report["captures"]["teacher"]["path"])
        raw = Path(done["hf"])/"raw.pt"
        require(sha(path) == report["captures"]["teacher"]["digest"]
                and sha(raw) == report["hf_raw_sha256"], "modified teacher or HF payload")
        actor = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        reference = torch.load(raw, map_location="cpu", weights_only=True, mmap=True)
        case = reference["identity"]["case"]
        require(reference["identity"]["case_sha256"] == report["case_sha256"]
                and reference["run_id"] == report["hf_run"] and reference["arm"] == "hf", "wrong HF reference")
        actors.append(actor["raw"])
        refs.append({k:r["logits"] for k,r in reference["data"]["teacher"].items()})
        reports.append(report)
        cases.append(case)
    keys = ("commit_tree","checkpoint","card","model","profile")
    require(all(reports[0][k] == reports[1][k] for k in keys)
            and cases[0]["requests"] == cases[1]["requests"], "incomparable whole and p128")
    result = dict(scope="PAIRED_TEACHER_DIAGNOSTIC_ONLY", input_reports=[str(whole),str(chunked)],
                  free_forks={r["case_id"]:{role:{k:item["first_divergent_generated_index"]
                    for k,item in paths.items()} for role,paths in r["natural_by_role"].items()} for r in reports})
    for name, values in (("native",actors), ("hf",refs)):
        result[name], rows = compare_rows(cases[0]["requests"], *values)
        with (dest/(name+".jsonl")).open("x") as f:
            for row in rows:
                f.write(json.dumps(row, allow_nan=False)+"\n")
    with (dest/"summary.json").open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
    return result
