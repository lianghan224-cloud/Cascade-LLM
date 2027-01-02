"""Append-only T07 SM89 workload specification and cross-checks. No CUDA discovery."""
from hashlib import sha256
import json
from pathlib import Path

from .d2_coverage import check_contract
from .practical_device import require
from .practical_campaign import digest, load
from .release_d2_evidence import case_check
from .t07_selection import digest as fingerprint, select

SCHEMA = "cascade.t07.scenes.v1"
MODELS = ("llama", "qwen")
ORIGINAL = ("whole", "p128", "primary", "holdout", "dynamic", "fresh", "long512", "long1024", "long2048")
EXTRA = ("mixed1025", "late", "wide5", "wide7", "reorder7", "blind")
ORDER = ("dynamic", "mixed1025", "late", "wide7", "reorder7", "wide5", "p128", "whole",
         "long2048", "long1024", "long512", "primary", "holdout", "fresh", "blind")
CASES = tuple((m, s) for s in ORDER for m in MODELS)
ROLES = ("teacher", "teacher-ordinary", "serial", "serial2", "free", "free-ordinary")

# Canonical [entry without relocatable checkpoint or candidate switches, case].
_CASES = {
    ("llama", "mixed1025"): "d45369b040312db7b4fa8479c98be19c052b9be9285b113e7ca41637b3149dc5",
    ("llama", "late"): "cfb2c7fcd6cfdb6d269b37c73a738f91fcfa497e5a91297214639b2db3395535",
    ("llama", "wide5"): "117e9c45fe9a0f13ac7ef102b8d8602a8d7be5fc7962c3d07ac92169631ed5f7",
    ("llama", "wide7"): "17197e8f8f4aa84fc941dad168dc78645836fcb5785f06ea64fbdd704bb53d53",
    ("llama", "reorder7"): "9f3b90ee1fdc1534a13bd4be0c2b2e90a6c45da2a0b147fb90c2b1ee7cd769e7",
    ("llama", "blind"): "a6ea795b18dd1319698f812d296143b9090a3c81b76537c52d6726d7937e0102",
    ("qwen", "mixed1025"): "b7285e782e10c24f7f63990da147515ec36a4cef4b926a5c52f0c4c78932e0e6",
    ("qwen", "late"): "7ded3036968aff31f83a20077ed87cb34ff2482be24ccc9444bad3a10b3559eb",
    ("qwen", "wide5"): "0f24f7bd2e8391679f12aa535368c35348e1b782ea7076bd2e6c233a520df604",
    ("qwen", "wide7"): "7192a38cd1bdb86c5901426a5797ff3c5a26a13451ab2f9776e3797bf465c964",
    ("qwen", "reorder7"): "3fa4ba5459dd50a8177402b92035d8b8cd703f24a57b85f4bf2c135da08fc0d2",
    ("qwen", "blind"): "4e8fa46e3b3a7ef2ede28b37f0b138a876f5d79e2d5f221d77fa9ea0f223a3b1",
}

# New material, not sourced from the diagnostic or calibration templates.
# The two families do not share holdout documents. Re-encode with the local
# tokenizer before any live run. The 17-token common prompt is a stress input.
_LIBRARY = ("A library has six tables and two lamps per table. How many lamps are there?",
            " There are twelve lamps.")
_TEXT = {
    "llama": [
        ("A baker packs six trays with four rolls on each tray. Three rolls are sold before lunch. "
         "How many rolls remain? Answer in words.", " Twenty-one rolls remain."),
        ("The label on the brass key reads East. A clerk swaps the labels on the brass and iron keys. "
         "The iron key originally read North. Which label is now on the brass key?",
         " North is now on the brass key."), _LIBRARY],
    "qwen": [
        ("一只木箱里有七个白球和五个蓝球。取走三个白球后还剩多少个球？请用中文回答。", "还剩九个球。"),
        ("A bus left Linden before stopping at Elm. The stop after Elm was Bay. A passenger got on at Elm "
         "and rode one stop. Where did the passenger get off?", " The passenger got off at Bay."), _LIBRARY],
}
_IDS = {
    "llama": [
        ([32,76928,31406,4848,92825,449,3116,28473,389,1855,35788,13,14853,28473,527,6216,1603,16163,
          13,2650,1690,28473,7293,30,22559,304,4339,13], [44956,19101,28473,7293,13]),
        ([791,2440,389,279,37138,1401,16181,6460,13,362,45357,74251,279,9382,389,279,37138,323,
          11245,7039,13,578,11245,1401,13517,1373,4892,13,16299,2440,374,1457,389,279,37138,1401,30],
         [4892,374,1457,389,279,37138,1401,13]),
        ([32,6875,706,4848,12920,323,1403,50552,824,2007,13,2650,1690,50552,527,1070,30],
         [2684,527,30335,50552,13])],
    "qwen": [
        ([102292,75405,73296,69249,18830,113392,99243,77959,33108,105220,100400,77959,1773,18158,
          99314,101124,99243,77959,33447,97706,100124,100430,18947,77959,11319,14880,11622,104811,
          102104,1773], [97706,100124,99609,18947,77959,1773]),
        ([32,5828,2115,99065,1573,22535,518,64229,13,576,2936,1283,64229,572,9154,13,362,23148,2684,
          389,518,64229,323,40661,825,2936,13,10967,1521,279,23148,633,1007,30],
         [576,23148,2684,1007,518,9154,13]),
        ([32,6733,702,4743,12632,323,1378,49452,817,1965,13,2585,1657,49452,525,1052,30],
         [2619,525,29235,49452,13])],
}


def verify_text(model, tokenizer):
    for texts, both in zip(_TEXT[model], _IDS[model], strict=True):
        for text, ids in zip(texts, both, strict=True):
            require(tokenizer.encode(text, add_special_tokens=False, truncation=False) == ids and
                    tokenizer.decode(ids, clean_up_tokenization_spaces=False) == text,
                    "T07 raw input or tokenizer changed")


def build(model, scene, template, long1024, long2048):
    """Source stress rows from deterministic token spans. Never use blind rows for selection."""
    require(model in MODELS and scene in EXTRA, "unknown extension panel")
    def request(key, prompt, forced, **flags):
        return dict(id=key, prompt_ids=list(prompt), forced_ids=list(forced), **flags)

    flags = dict(require_multi_prefill=True, require_cross_page=True)
    source = dict(schema=SCHEMA, scene=scene, model=model, purpose="stress")
    if scene == "mixed1025":
        short, target = _IDS[model][2]
        long = long1024["prompt_ids"] + long1024["forced_ids"]
        rows = [request("long", long[:1025], long[1025:]), request("short", short, target)]
        require([len(r["prompt_ids"]) for r in rows] == [1025, 17], "long/short binding")
        source.update(origin="long1024 plus first continuation token", short=_LIBRARY)
        width, chunk, tokens = 2, 1025, 1042
    elif scene == "late":
        data = long2048["prompt_ids"]
        # 2 prefill ticks, then 32 actual Decode steps before the new HTTP admission.
        rows = [request("early", data[:128], data[128:166]),
                request("cut", data[256:336], data[336:339], cancel_tick=1),
                request("late", data[384:512], data[512:516], admit_tick=34)]
        width, chunk, tokens = 2, 64, 128
        source.update(origin="disjoint long2048 spans", prior_decode=32)
        flags.update(require_chunked_prefill=True, require_live_join=True, require_post_cancel=True,
                     max_consecutive_prefills=2)
    elif scene == "blind":
        rows = [request(f"held-{i}", *pair) for i, pair in enumerate(_IDS[model][:2])]
        width, chunk, tokens = 2, 40, 80
        source.update(purpose="independent_holdout", texts=_TEXT[model][:2], add_special_tokens=False)
    else:
        data = long2048["prompt_ids"]
        width = 5 if scene == "wide5" else 7
        chunk, tokens = 40, 40 * width
        rows = []
        for i in range(width):
            start = (600 if width == 5 else 1000) + 50 * i
            end = start + 33 + i
            rows.append(request(f"w{width}-{i}", data[start:end], data[end:end+i+1]))
        if scene == "reorder7":
            rows.reverse()
        source.update(origin="long2048 disjoint spans", reverse=scene == "reorder7")
    context = max(chunk, max(len(r["prompt_ids"])+len(r["forced_ids"])+1 for r in rows))
    pages = width * ((context + 15) // 16)
    limits = dict(max_active=width, max_batch_requests=width, max_batch_tokens=tokens,
                  prefill_chunk_tokens=chunk, page_size=16, page_count=pages, max_context_tokens=context)
    flags["required_widths"] = list(range(1, width+1)) if width > 2 else [width]
    case = dict(schema="cascade.d2.case.v1", case_id=scene, panel="boundary", requests=rows,
                limits=limits, assertions=flags)
    entry = dict(template, limits=dict(template["limits"], max_active=width, max_batch_size=width,
                 prefill_chunk_tokens=chunk, page_count=pages, page_size=16),
                 native=dict(template["native"], max_context=context, prefill_batch_tokens=tokens,
                             workspace_mib=1024 if scene == "mixed1025" else 128))
    case_check(case, 128256 if model == "llama" else 151936)
    return entry, case, source


def extensions(suite, model):
    args = (load(suite/model/"p128"/"entry.json"),
            *(load(suite/model/s/"case.json")["requests"][0] for s in ("long1024", "long2048")))
    return {scene: build(model, scene, *args) for scene in EXTRA}


def pin(entry, case):
    return fingerprint([{k:v for k,v in entry.items() if k!="checkpoint"}, case])


def _encoded(value):
    return json.dumps(value, indent=2, allow_nan=False).encode()


def _sha(data):
    return sha256(data).hexdigest()


def members(suite, parent, arm, fusions):
    """Reconstruct the entire extension from the immutable release and a single selection."""
    from .l40s_suite import verify
    from .t06_gemm_proof import _CASES as original
    verify(suite, parent)
    payload = {k:(suite/k).read_bytes() for k in load(suite/"inputs.json")}
    added = {}
    for model in MODELS:
        extra = extensions(suite, model)
        taken = {tuple(r["prompt_ids"]) for scene in ORIGINAL
                 for r in load(suite/model/scene/"case.json")["requests"]}
        for scene in (*ORIGINAL, *EXTRA):
            prefix = model+"/"+scene+"/"
            if scene in EXTRA:
                entry, case, source = extra[scene]
                require(pin(entry, case)==_CASES[model,scene], "changed extension workload")
                payload[prefix+"case.json"] = _encoded(case)
                if scene != "reorder7":
                    for request in case["requests"]:
                        ids = tuple(request["prompt_ids"])
                        require(ids not in taken, "reused prompt outside order control")
                        taken.add(ids)
                else:
                    require(case["requests"] == extra["wide7"][1]["requests"][::-1],
                            "wrong permutation of seven-owner panel")
                payload[prefix+"source.json"] = _encoded(source)
                added[model+"/"+scene] = dict(input_sha256=_CASES[model,scene],
                                               source_sha256=_sha(payload[prefix+"source.json"]))
            else:
                entry = load(suite/prefix/"entry.json")
                case = load(suite/prefix/"case.json")
                require(pin(entry, case)==original[model,scene], "changed original workload")
            chosen = select(entry, arm, fusions)
            payload[prefix+"entry.json"] = _encoded(chosen)
            width = case["limits"]["max_batch_requests"]
            contract = dict(schema="cascade.d2.capacity.v1", prefill_peak=width, decode_peak=width,
                            mode="dynamic" if scene in ("dynamic", "late") else "fixed_chunks",
                            case_sha256=_sha(payload[prefix+"case.json"]),
                            entry_sha256=_sha(payload[prefix+"entry.json"]))
            check_contract(case, contract, contract["case_sha256"], contract["entry_sha256"])
            payload[prefix+"contract.json"] = _encoded(contract)
    payload["t07.json"] = _encoded(dict(schema=SCHEMA, parent_sha256=parent, arm=arm, fusions=list(fusions),
                                      extra=added, order=CASES, generator_sha256=digest(Path(__file__))))
    payload["inputs.json"] = _encoded({k:_sha(v) for k,v in sorted(payload.items())})
    return payload


def prepare(suite, parent, out, arm, fusions, *, verify=False):
    payload = members(suite, parent, arm, fusions)
    require(not out.is_symlink() and not out.resolve().is_relative_to(suite.resolve()),
            "extension must have its own destination")
    if verify:
        files = {p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()}
        require(files==payload.keys() and not any(p.is_symlink() for p in out.rglob("*")),
                "unsealed extension files")
    else:
        out.mkdir(parents=True)
    for name, data in payload.items():
        path = out/name
        if verify:
            require(path.read_bytes()==data, "different expanded input: "+name)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as stream:
                stream.write(data)
    return _sha(payload["inputs.json"])
