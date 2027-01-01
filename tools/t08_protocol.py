"""Offline T08 evidence rules. Timings never authorize an execution."""
import json
import math
from pathlib import Path
from statistics import median

from .practical_device import require
from .practical_launch import digest
from .practical_quality import passes, summarize
from .t07_selection import ARMS,FUSIONS,digest as fingerprint
from .t07_scenes import MODELS, ROLES

# A cold diagnostic is not a throughput trial. Relative gain must survive every pair.
PERFORMANCE = dict(schema="cascade.t08.concurrent.v1",prompt_tokens=128,output_tokens=64,
                   widths=[1,4],warmups=1,repetitions=3,depths=[0,2],
                   order=["single-natural","pp-natural","pp-split","pp-pipeline"],
                   metric="completed_tokens_per_whole_wall_second", physical_link_bytes=None)
IDENTITY = ("authorization","devices","mode","environment","version","wheel","checkpoint",
            "case_suite","precision","layer_counts","selection","placement","policy","input_order")


def logical_devices(work):
    """Rank labels are independent of the process-local CUDA ordinal."""
    count = len(work["layer_counts"])
    device = work.get("device", "cpu")
    labels = work.get("devices", [f"{device}:{i}" for i in range(count)])
    require(type(labels) in (list, tuple) and len(labels) == count and
            all(type(k) is str and k for k in labels) and len(set(labels)) == count,
            "incorrect PP logical device assignment")
    return labels


def wire_receipt(work, limits, session):
    """Read the v2 Gloo envelope without opening a checkpoint or importing torch.

    The campaign records an absolute Linux path before launch. Use those
    recorded bytes when reading a portable archive, never its extraction path.
    """
    from pathlib import PurePosixPath
    counts = work["layer_counts"]
    active = limits["max_active"]
    checkpoint = work["checkpoint"]
    require(type(session) is str and session and type(active) is int and active > 0
            and type(checkpoint) is str and PurePosixPath(checkpoint).is_absolute()
            and ".." not in PurePosixPath(checkpoint).parts
            and all(type(n) is int and n > 0 for n in counts), "invalid recorded PP envelope")
    spans = []
    start = 0
    for i, n in enumerate(counts):
        spans.append((i, start, start + n))
        start += n
    contract = dict(topology=list(zip(logical_devices(work), counts, strict=True)),
                    cohorts=work.get("cohort_sizes"), limits=limits, options=work.get("options", {}),
                    diagnostic=work.get("diagnostic", False), observe=work.get("observe", True),
                    capture=work.get("capture_logits", False), activations=work.get("capture_activations", False),
                    checkpoint=checkpoint)
    # PipelineWire v2. A fixed control header and space per simultaneous
    # admission, preceded by the encoded length. Pinned by CPU parity tests.
    limit = 4096 + 256 * active
    return dict(version=2, frame_bytes=8 + limit, contract=fingerprint([2, spans, limit, contract, session]))


def load(path):
    """Read a protocol object or list without silently merging duplicate keys."""
    from .t08_model import _unique
    def finite(text):
        value = float(text)
        require(math.isfinite(value), "nonfinite protocol number")
        return value
    return json.loads(path.read_bytes(), object_pairs_hook=_unique,
                      parse_constant=finite, parse_float=finite)


def direct(hf):
    from .t08_policy import decision
    gate=hf.get("r7",{})
    source=gate.get("case")
    require(type(source) is str and len(source)==64 and all(c in "0123456789abcdef" for c in source),
            "missing direct R7 case identity")
    expected=decision(hf["rows"],role="teacher-ordinary",reference="Hf",exact=False,case_sha256=source)
    require(expected["passed"] and fingerprint(expected)==fingerprint(gate),"invalid R7 direct control")
    require(hf["passed"] is True and set(hf["phases"])=={"prefill","decode"} and len(hf["rows"])==12,
            "missing or failed direct HF score")
    owners={}
    for row in hf["rows"]:
        k,j=row["owner"],row["output_index"]
        require(type(k) is int and k in range(1,4) and type(j) is int and j in range(4)
                and row["phase"]==("decode" if j else "prefill") and row["position"]==125+k+j
                and owners.setdefault(k,row["request_id"])==row["request_id"]
                and 0<=row["top5_hits"]<=5 and math.isfinite(row["kl"]) and
                -1e-12<=row["kl"] and -1<=row["cosine"]<=1,"invalid p128 owner or position")
    require(len(set(owners.values()))==3 and len({(r["owner"],r["output_index"]) for r in hf["rows"]})==12,
            "missing, duplicate or aliased p128 owner")
    for phase,n in (("prefill",3),("decode",9)):
        stats=hf["phases"][phase]
        raw=summarize([r for r in hf["rows"] if r["phase"]==phase])
        require(all(fingerprint(stats[k])==fingerprint(v) for k,v in raw.items()) and stats["rows"]==n and stats["practical_pass"] is True and passes(stats),
                "failed direct HF phase")


def eligible(trial, identity):
    # The caller supplies verified reports for this very installation, not a G4 overall flag.
    require(all(fingerprint(trial[k])==fingerprint(identity[k]) for k in ("devices","mode","layer_counts","version","precision",
                                              "wheel","case_suite","environment","policy")),
            "different topology or candidate identity")
    arm,names=trial["arm"],trial["fusions"]
    require(arm in ARMS and names==[n for n in FUSIONS if n in names] and (not names or arm=="D")
            and type(trial.get("depth",2)) is int and trial.get("depth",2) in PERFORMANCE["depths"] and set(trial["models"])==set(MODELS),"invalid candidate")
    for m in MODELS:
        row=trial["models"][m]
        require(row["against"]==dict(arm=arm,fusions=names) and row["paired"] is True and
                row["observed"]==names and row["drain"] is True and
                type(row["peak_bytes"]) is type(row["budget_bytes"]) is int and 0<row["peak_bytes"]<=row["budget_bytes"],"unverified controls")
        direct(row["hf_score"])
        if names:
            direct(row["d_hf_score"])
        stages=trial["layer_counts"][m] if isinstance(trial["layer_counts"],dict) else trial["layer_counts"]
        if trial["mode"]=="dual-pp" or len(stages)>1:
            require(row["transport_bitwise"] is True and row["single_pp"] is True,
                    "missing exact split controls")
            if trial["mode"]=="pipeline":
                require(fingerprint(row["edge_checks"])==fingerprint([[i,i+1,True] for i in range(len(stages)-1)])
                        and fingerprint(row["completed_ranks"])==fingerprint(list(range(len(stages)))),"incomplete pipeline")
        require(len(row["rates"])>=PERFORMANCE["repetitions"] and
                all(type(x) in (int,float) and math.isfinite(x) and x>0 for x in row["rates"]),"missing timed pairs")


def choose(trials, identity):
    valid=[]
    for trial in trials:
        try:
            eligible(trial,identity)
        except (KeyError,TypeError,ValueError):
            continue
        valid.append(trial)
    require(valid,"no eligible candidate")
    keys=[(r["arm"],tuple(r["fusions"]),r.get("depth",2)) for r in valid]
    require(len(set(keys))==len(keys),"duplicate candidate")
    def rates(t):
        return [t["models"][m]["rates"] for m in MODELS]
    def cost(t):
        return (sum(s!="requestwise" for s in ARMS[t["arm"]])+len(t["fusions"]),
                max(r["peak_bytes"] for r in t["models"].values()),t["arm"],tuple(t["fusions"]),t.get("depth",2)!=2)
    def dominates(a,b):
        return all(x>y for left,right in zip(rates(a),rates(b),strict=True)
                   for x,y in zip(left,right,strict=True))
    require(len({len(r) for t in valid for r in rates(t)})==1,"unpaired repetitions")
    # Keep the smaller change if speedups aren't repeatable on BOTH models.
    best=min((a for a in valid if not any(dominates(b,a) for b in valid)),key=cost)
    return dict(arm=best["arm"],fusions=best["fusions"],depth=best.get("depth",2),identity=fingerprint(identity),
                medians=[median(v) for v in rates(best)],evidence=fingerprint(best))


def timing(record):
    require(record["drained"] is True and record["profile"] is False and record["readback"] is False
            and record["warmup"] is False,"contaminated timing")
    from .t06_gemm_proof import _int, _same
    users=record["requests"]
    require(set(record) <= {"drained","profile","readback","warmup","start_ns","end_ns","requests",
                            "wall_ns","tokens_per_second","microbatches","peak_inflight","widths",
                            "prefill_widths","decode_widths","latency","effective_tokens"},
            "unknown timing fields or clock")
    require(_int(record["start_ns"],0) and _int(record["end_ns"],0)
            and type(users) is list and users and all(type(r) is dict and _int(r["id"],0)
                and _int(r["epoch"]) and _int(r["outputs"]) and _int(r["submit_ns"],0)
                and set(r) <= {"id","epoch","submit_ns","received_ns","committed_ns","outputs",
                               "expected_ids","delivered_ids","done_ns"}
                and all(type(r[k]) is list and all(_int(n,0) for n in r[k]) for k in
                        ("received_ns","committed_ns","expected_ids","delivered_ids")) for r in users)
            and len({(r["id"],r["epoch"]) for r in users})==len(users),"invalid or duplicate timing data")
    start=min(r["submit_ns"] for r in users)
    require(all(r["received_ns"] for r in users),"no actual token receipt")
    end=max(r["received_ns"][-1] for r in users)
    require(record["start_ns"]<=start<end<=record["end_ns"],"missing client wall interval")
    samples=[]
    for r in users:
        recv,committed=r["received_ns"],r["committed_ns"]
        require(len(recv)==len(committed)==r["outputs"]>1 and r["submit_ns"]<=committed[0]
                and all(x<=y for x,y in zip(committed,recv)) and sorted(recv)==recv
                and sorted(committed)==committed and _same(r["delivered_ids"],r["expected_ids"])
                and len(r["expected_ids"])==len(recv)
                and ("done_ns" not in r or (_int(r["done_ns"],0) and recv[-1] <= r["done_ns"] <= record["end_ns"])),
                "invalid committed output")
        samples.append(dict(id=r["id"],epoch=r["epoch"],ttft_ns=recv[0]-r["submit_ns"],
                            tpot_ns=(recv[-1]-recv[0])/(len(recv)-1)))
    wall=record["end_ns"]-record["start_ns"]
    return dict(requests=samples,wall_ns=wall,tokens_per_second=sum(r["outputs"] for r in users)*1e9/wall)


def prefix(root, identity, order, verify_scene, *,scope="T08_FORMAL",roles=None):
    """Only admit an independently replayed contiguous prefix. Never load an in-flight state."""
    root=Path(root)
    require(all(identity.get(k) is not None for k in IDENTITY) and order==identity["input_order"] and
            len(set(order))==len(order),"unbound resume identity")
    previous=fingerprint(identity)
    files=sorted(root.glob("*.certificate.json"))
    require(len(files)<=len(order),"excess scene certificates")
    for i,file in enumerate(files):
        cert=load(file)
        require(file.name==f"{i:06}.certificate.json" and not file.is_symlink()
                and cert["identity"]==fingerprint(identity) and cert["previous"]==previous
                and cert["case"]==order[i] and cert["scope"]==scope
                and cert["roles"]==(roles[order[i]] if isinstance(roles,dict) else roles or list(ROLES)) and cert["drained"] is True
                and fingerprint(cert["completed_ranks"])==fingerprint(list(range(len(identity["layer_counts"]))))
                and cert["files"],"partial, diagnostic or reordered receipt")
        for member,sha in cert["files"].items():
            path=root/member
            require(not Path(member).is_absolute() and path.resolve().is_relative_to(root.resolve()) and
                    not path.is_symlink() and digest(path)==sha,"changed evidence member")
        require(verify_scene(root,identity,cert) is True,"scene replay refused")
        previous=fingerprint(cert)
    return len(files)
