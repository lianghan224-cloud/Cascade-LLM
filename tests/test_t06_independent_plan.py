"""Optional CPU-only comparison with the frozen, relocated physical checkpoints.

Run as python -B -m tests.test_t06_independent_plan /path/to/rebound
No forward, CUDA check, benchmark or device admission is performed.
"""
import json
from pathlib import Path
import sys

from tools.t06_gemm_proof import plan_for_case, plan_receipt


def _read(path):
    return json.loads(path.read_bytes())


def _require(ok, where):
    if not ok:
        raise ValueError("independent CPU plan comparison failed at " + where)


def compare(suite):
    # These are the subjects of the test, never used to construct its oracle.
    from tools.practical_diagnostic_plan import native_bound, rank_plan
    from tools.r6_diagnostic import weight_layout
    result = dict(scope="LOCAL_CHECKPOINT_HEADERS_AND_CPU_PLAN_ONLY", gpu="NOT_RUN",
                  qualification=False, payload_digest_recomputed=False, models={})
    for family in ("llama", "qwen"):
        records = {}
        for scene in ("dynamic", "p128"):
            folder = suite / family / scene
            case = _read(folder / "case.json")
            base = _read(folder / "entry.json")
            checkpoint = Path(base["checkpoint"])
            config = _read(checkpoint / "config.json")
            for label in ("ABCD" if scene == "p128" else "A"):
                role = "g4" if scene == "p128" else "teacher-ordinary"
                mode = "packed_live_rows" if label in "BD" else "requestwise"
                entry = dict(base, native=dict(base["native"]))
                if label in "CD":
                    entry["native"]["attention_mode"] = "bucketed_sdpa"
                p = plan_for_case(entry, case, role=role, mode=mode)
                receipt = plan_receipt(p)
                expected = receipt["budget"]
                provider = native_bound(case, entry, config)
                actual = rank_plan(entry, checkpoint, provider, packed=mode == "packed_live_rows")
                budget = actual["ranks"][0]["streaming_budget"]
                where = f"{family}/{scene}/{label}"
                _require(budget.keys() == expected.keys(), where + " budget fields")
                for key, value in expected.items():
                    _require(value == budget[key], f"{where} {key} {value} != {budget[key]}")
                _require(actual["lm_head"] == p.storage, where + " placement")
                layout = weight_layout(dict(checkpoint=checkpoint, controls=base["limits"], service=actual))
                _require(layout["slot_bytes"] == p.slot_bytes and layout["chunk_rows"] == p.chunk_rows,
                         where + " vocabulary")
                _require(list(layout["units"]) == [key for key, _ in p.units], where + " unit order")
                for key, shards in p.units:
                    _require(layout["units"][key] == [list(s) for s in shards], where + " " + key)
                records[scene + "/" + label] = dict(
                    ticks=len(p.steps), widths=[len(step.owners) for step in p.steps],
                    storage=p.storage, units=len(p.units), shards=len(p.headers),
                    tensors=sum(h[3] for h in p.headers), head_tiles=receipt["tiles"],
                    headers=receipt["shard_headers"], budget=budget,
                    layout_sha256=receipt["transfer_layout_sha256"],
                    input_sha256=receipt["input_sha256"])
        result["models"][family] = records
    return result


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("supply the locally rebound suite directory")
    print(json.dumps(compare(Path(sys.argv[1])), sort_keys=True, allow_nan=False))
