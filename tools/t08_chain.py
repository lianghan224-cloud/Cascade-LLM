"""Offline L1 audit of bounded dense, greedy BF16 traces. No runtime imports."""
from collections import Counter, defaultdict
from itertools import accumulate
from math import cos, exp, fsum, isfinite, sin, sqrt
import hashlib
import struct
import gzip
import json

from .t08_regression import digest


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def exact(a, b, reason):
    check(digest(a) == digest(b), reason)


def flat(parts):
    return [x for part in parts for x in part]


def integral(n):
    return type(n) is int and n >= 0


def ordered(t, heads, rows, dim):
    # BHTD -> THD, with no ignored padding.
    check(len(t) == 1 and len(t[0]) == heads and all(
        len(v) == rows and all(len(x) == dim for x in v) for v in t[0]), "attention geometry")
    return [list(a) for a in zip(*t[0], strict=True)]


def products(a, b):
    return fsum(x*y for x, y in zip(a, b, strict=True))


def causal(q, keys, values, position, groups):
    # Independent scalar GQA. A key at position p participates in its own row.
    result = []
    for i, head in enumerate(q):
        h = i // groups
        logits = [products(head, k[h])/sqrt(len(head)) for k in keys[:position+1]]
        m = max(logits)
        probs = [exp(v-m) for v in logits]
        total = fsum(probs)
        columns = zip(*(v[h] for v in values[:position+1]), strict=True)
        result.extend(products(probs, column)/total for column in columns)
    return result


def _bf16(x):
    value, = struct.unpack("<I", struct.pack("<f", x))
    rounded = (value + 0x7fff + ((value >> 16) & 1)) & 0xffff0000
    return struct.unpack("<f", struct.pack("<I", rounded))[0]


def rotary(anchor, label, before, after, positions, dim):
    """Check standard full rotary and optional unit RMS scales of the bounded fixtures."""
    c = anchor["config"]
    check(not c.get("rope_scaling") and dim % 2 == 0, "unsupported rotary")
    norm = anchor["tensors"].get(label + "_norm.weight")
    if norm is not None:
        check(norm["sha"] == hashlib.sha256(struct.pack("<H", 0x3f80)*dim).hexdigest(),
              "non-unit scale requires independent data")
    half = dim//2
    for row, result, pos in zip(before, after, positions, strict=True):
        for h, out in enumerate(result):
            x = row[h*dim:(h+1)*dim]
            if norm is not None:
                scale = sqrt(products(x, x)/dim + c["rms_norm_eps"])
                x = [_bf16(a/scale) for a in x]
            for i, v in enumerate(out):
                angle = pos/c["rope_theta"]**(2*(i % half)/dim)
                y = -x[i+half] if i < half else x[i-half]
                ref = _bf16(_bf16(x[i]*_bf16(cos(angle))) + _bf16(y*_bf16(sin(angle))))
                check(abs(v-ref) <= .05*(1+abs(ref)), "rotary or Q/K norm")


def geometry(anchor):
    c = anchor["config"]
    h, v, mid = c["hidden_size"], c["vocab_size"], c["intermediate_size"]
    heads, kv = c["num_attention_heads"], c["num_key_value_heads"]
    dim = c.get("head_dim") or h//heads
    t = anchor["tensors"]
    check(heads % kv == 0 and not c.get("use_sliding_window"), "unsupported attention rule")
    emb, out = t["model.embed_tokens.weight"], t.get("lm_head.weight")
    check(emb["shape"] == [v, h] and emb["dtype"] == "BF16", "embedding")
    if c.get("tie_word_embeddings"):
        check(out is None or out["sha"] == emb["sha"], "tied head")
    else:
        check(out is not None and out["shape"] == [v, h] and out["dtype"] == "BF16", "head")
    shape = {"self_attn.q": [heads*dim, h], "self_attn.k": [kv*dim, h],
             "self_attn.v": [kv*dim, h], "self_attn.o": [h, heads*dim],
             "mlp.gate": [mid, h], "mlp.up": [mid, h], "mlp.down": [h, mid]}
    names = {}
    for l in range(c["num_hidden_layers"]):
        for stem, size in shape.items():
            name = f"model.layers.{l}.{stem}_proj.weight"
            item = t[name]
            lo, hi = item["data_offsets"]
            check(item["shape"] == size and item["dtype"] == "BF16" and
                  item["file"] in anchor["shards"] and hi-lo == 2*size[0]*size[1], "indexed slice")
            names[name] = l
    return names, heads, kv, dim


def audit(cfg, anchor, events, plain, observed, manifest):
    """Replay evidence from an ordinary and sampled run. Scheduling order is free."""
    names, heads, kv, dim = geometry(anchor)
    c = anchor["config"]
    layers = c["num_hidden_layers"]
    pages, width, chunk = cfg["pages"], cfg["width"], cfg["chunk"]
    check(set(cfg) == {"checkpoint", "requests", "pages", "width", "chunk"} and
          all(integral(n) and n for n in (pages, width, chunk)), "config")
    ident = observed["identity"]
    exact(plain["identity"], ident, "observation changed identity")
    exact(plain["results"], observed["results"], "observation changed delivery")
    check(ident["model_type"] == c["model_type"] and ident["device"] == "cpu" and
          ident["profile"] == manifest["profile"] == "cpu_dense_reference" and
          manifest["checkpoint"] == cfg["checkpoint"] == anchor["path"] and
          ident["checkpoint_sha256"] == manifest["checkpoint_sha256"], "model/entry")
    lim = manifest["limits"]
    size = lim["page_size"]
    exact(lim, dict(page_size=size, page_count=pages, max_batch_size=width, max_active=width,
                    prefill_chunk_tokens=chunk), "registered limits")
    exact({k: ident["configured_limits"][k] for k in lim}, lim, "actual limits")
    exact(ident["kv"], dict(page_size=size, page_count=pages), "page limits")
    provider = "reference_paged_exact"
    for run in (observed, plain):
        summary = run["observation"]["actual_attention"]
        check(run["observation"]["ready"] is True and summary["total_calls"] > 0 and
              all(summary[k] == 0 for k in ("fallback_calls", "pending_calls", "failed_calls",
                  "unresolved_error_calls", "legacy_fallback_calls")) and
              sum(r["count"] for r in summary["executions"]) == summary["total_calls"] and
              all(r["engine"] == provider and r["status"] == "completed" and
                  r["execution_path"] == "paged_dispatcher" and r["fallback_reason"] is None
                  for r in summary["executions"]), "service route")
    prompts, counts, results = {}, {}, {}
    for body, result in zip(cfg["requests"], plain["results"], strict=True):
        rid = result["request_id"]
        k = body["sampling"]["max_new_tokens"]
        check(integral(rid) and rid not in prompts and k > 0 and integral(k)
              and body["prompt_tokens"] and all(integral(t) and t < c["vocab_size"] for t in body["prompt_tokens"])
              and body["sampling"].keys() == {"max_new_tokens"} and body["eos_token_ids"] == []
              and set(body) == {"sampling", "prompt_tokens", "eos_token_ids"}, "greedy request")
        prompts[rid], counts[rid], results[rid] = body["prompt_tokens"], k, result["token_ids"]
        check(result["status"] == "finished" and result["finish_reason"] == "length" and
              len(results[rid]) == k, "incomplete delivery")

    versions, cursors = Counter(), Counter()
    generations, allocations, last_page, slots = {}, {}, {}, {}
    live, projections = {}, {}
    outputs, histories = defaultdict(list), defaultdict(lambda: ([], []))
    submits, released = set(), set()
    peaks, marks = Counter(), Counter()
    routes, traces, predictions = Counter(), [], []
    active = None
    delta = 0.0
    numel = 0

    def state(s, rid, upto, published):
        start, end = cursors[rid], cursors[rid] + lengths[rid]
        if upto < 0:
            end = start
        version = versions[rid] + int(published)
        n = end if published else start
        pending = None if published or upto < 0 else [start, end, list(range(upto+1))]
        expected = dict(r=rid, g=generations[rid], v=version, n=n, pending=pending,
                        layers=[end if i <= upto else start for i in range(layers)])
        exact({k: s[k] for k in expected}, expected, "request generation/commit")
        check(len(s["pages"]) == (end+size-1)//size, "unowned page or missing history")
        for j, (p, g, valid) in enumerate(s["pages"]):
            check(integral(p) and p < pages and integral(g) and integral(valid)
                  and valid == max(0, min(size, n-j*size)), "page publication")
            owner = (rid, j)
            if owner not in slots:
                check(p not in live and g > last_page.get(p, -1), "premature or stale page reuse")
                slots[owner] = (p, g)
                live[p], last_page[p] = owner, g
            check(slots[owner] == (p, g) and live[p] == owner, "page generation")
        peaks["pages"] = max(peaks["pages"], len(live))

    for index, e in enumerate(events):
        op = e["op"]
        marks[op] += 1
        if op == "submit":
            r = e["r"]
            check(integral(r) and r not in submits and r in prompts, "request identity")
            exact([e["tokens"], e["k"]], [prompts[r], counts[r]], "prompt")
            submits.add(r)
        elif op == "work":
            check(active is None, "overlap or missing emission")
            active = e
            ids, phase = e["ids"], e["phase"]
            check(0 < len(ids) <= width and len(set(ids)) == len(ids) and
                  set(ids) <= submits-released and all(map(integral, ids)), "active owners")
            lengths = dict(zip(ids, e["n"], strict=True))
            positions, inputs = [], []
            for r, s in zip(ids, e["states"], strict=True):
                n, start = lengths[r], cursors[r]
                left = len(prompts[r])-start
                check(integral(n) and n and
                      ((left > 0 and phase == "prefill" and n <= min(left, chunk)) or
                       (left <= 0 and phase == "decode" and n == 1 and
                        len(outputs[r]) == 1-left < counts[r])), "phase/length")
                positions.append(list(range(start, start+n)))
                inputs.append((prompts[r]+outputs[r])[start:start+n])
                if r not in generations:
                    check(integral(s["g"]) and s["g"] not in generations.values(), "generation alias")
                    generations[r] = s["g"]
                state(s, r, -1, False)
            exact(e["starts"], [cursors[r] for r in ids], "start")
            exact(e["gen"], [[generations[r], versions[r]] for r in ids], "live generation")
            exact([e["positions"], e["tokens"]], [positions, inputs], "absolute position/token")
            check(len(e["kv"]) == 2 and e["kv"][0][1] != e["kv"][1][1], "KV alias")
            for a, pointer in enumerate(e["kv"]):
                dev, ptr, extent, offset = pointer
                check(dev == "cpu" and ptr and extent == pages*layers*kv*size*dim*2
                      and not offset and allocations.setdefault(a, pointer) == pointer, "KV allocation")
            total = sum(lengths.values())
            peaks["width"] = max(peaks["width"], len(ids))
            peaks["rows"] = max(peaks["rows"], total)
            traces.append([ids, phase, e["starts"], e["n"]])
            used, commits, step = set(), set(), 0
            projected, attention = {}, {}
            written = dispatched = routed = logits = done = None
        elif op == "release":
            s = e["state"]
            r = s["r"]
            check(active and done and r in ids and r not in released and
                  len(outputs[r])+1 == counts[r], "early release")
            exact(s, dict(r=r, g=generations[r], n=cursors[r], v=versions[r],
                          layers=[cursors[r]]*layers, pending=None, pages=[]), "release proof")
            released.add(r)
            for p, owner in list(live.items()):
                if owner[0] == r:
                    del live[p]
        else:
            check(active is not None and (not done or op == "emit"), "out-of-work event")
            if op == "linear":
                name = e["name"]
                check(name in names and name not in used and e["layer"] == names[name], "projection owner")
                l = names[name]
                input_projection = any("." + label + "_proj." in name for label in ("q", "k", "v"))
                check(l == step - int(not input_projection) and not written, "projection sequence")
                item = anchor["tensors"][name]
                check(e["digest"] == item["sha"] and e["dtype"] == "torch.bfloat16"
                      and e["shape"] == item["shape"], "weight bytes")
                dev, ptr, extent, off = e["ptr"]
                m, k = e["shape"]
                check(dev == "cpu" and ptr and 0 <= off <= extent-m*k*2 and
                      projections.setdefault(name, e["ptr"]) == e["ptr"], "projection slice")
                check(e["rows"] in ([total], active["n"]) and sum(e["rows"]) == total,
                      "projection consumers")
                x, y = e["x"][0], e["y"][0]
                check(len(x) == len(y) == total and all(len(v) == k for v in x)
                      and all(len(v) == m for v in y), "projection shape")
                for src, dst in zip(x, y, strict=True):
                    ref = products(src, item["sample"])
                    check(abs(dst[0]-ref) <= .008*(1+abs(ref)), "projection first column")
                if ".o_proj." in name:
                    exact(x, attention[l], "attention to O projection")
                projected[name] = y
                used.add(name)
            elif op == "commit":
                s = e["state"]
                r = s["r"]
                check(r in ids and r not in commits and step == layers-1 and not written,
                      "commit order")
                state(s, r, step, True)
                commits.add(r)
            elif op == "write":
                check(not written and step == e["l"] < layers and e["rotary"] is False and
                      all(f"model.layers.{step}.self_attn.{q}_proj.weight" in used for q in "qkv"),
                      "layer write order")
                published = step == layers-1
                check(commits == (set(ids) if published else set()), "incomplete layer transaction")
                for r, s in zip(ids, e["states"], strict=True):
                    state(s, r, step, published)
                kl, vl = (ordered(e[k], kv, total, dim) for k in ("k", "v"))
                for j, r in enumerate(flat([[r]*lengths[r] for r in ids])):
                    keys, values = histories[r, step]
                    keys.append(kl[j])
                    values.append(vl[j])
                written = e
            elif op == "dispatch":
                check(written and not dispatched, "dispatch order")
                route = e["route"]
                check(route["supported"] is True and route["selected"] == route["attention_backend"] ==
                      route["requested"] == provider and route["fallback_reason"] is None and
                      (route["workload"] == "decode") == (phase == "decode"), "actual attention")
                dispatched = e
            elif op == "route":
                check(dispatched and not routed and e["workload"] == route["workload"] and
                      e["engine"] == route["selected"] and e["status"] == "completed" and
                      e["fallback_reason"] is None and e["execution_path"] == "paged_dispatcher", "route event")
                routes[e["engine"], e["workload"], e["execution_path"]] += 1
                routed = e
            elif op == "read":
                check(written and dispatched and routed and e["l"] == step and e["phase"] == phase
                      and e["groups"] == heads//kv and
                      (e["window"] is None or e["window"] > max(flat(positions))), "read dependency")
                exact(e["states"], written["states"], "read owner")
                exact(e["pos"], [flat(positions)], "attention position")
                q, y = (ordered(e[k], heads, total, dim) for k in ("q", "o"))
                exact(dispatched["output"], y, "dispatcher output")
                prefix = f"model.layers.{step}.self_attn."
                for label, tail in (("q", q), ("k", kl)):
                    rotary(anchor, prefix+label, projected[prefix+label+"_proj.weight"],
                           tail, flat(positions), dim)
                exact(projected[prefix+"v_proj.weight"], [flat(row) for row in vl], "V to page")
                attention[step] = [flat(row) for row in y]
                j = 0
                for r, pp, hist in zip(ids, positions, e["history"], strict=True):
                    keys, values = histories[r, step]
                    check(hist == [keys, values], "physical KV content")
                    for pos in pp:
                        expected = causal(q[j], keys, values, pos, heads//kv)
                        for out, ref in zip(flat(y[j]), expected, strict=True):
                            err = abs(out-ref)
                            check(isfinite(err) and err <= .008*(1+abs(ref)), "causal attention")
                            numel += 1
                            delta = max(delta, err)
                        j += 1
                step += 1
                written = dispatched = routed = None
            elif op == "logits":
                check(step == layers and used == names.keys() and logits is None and len(e["rows"]) == 1,
                      "missing weight or prediction")
                logits = e["rows"][0]
                check(len(logits) == len(ids) and all(len(y) == c["vocab_size"] and
                      all(isfinite(n) for n in y) for y in logits), "vocabulary")
            elif op == "done":
                check(logits and not done, "missing logits")
                exact([e["pos"], e["tokens"], e["selected"]],
                      [[flat(positions)], [flat(inputs)], [n-1 for n in accumulate(active["n"])]],
                      "executed positions/endpoints")
                for r in ids:
                    versions[r] += 1
                    cursors[r] += lengths[r]
                done = True
            elif op == "emit":
                check(done, "incomplete work")
                expected = []
                candidates = dict(e["candidates"])
                check(len(candidates) == len(e["candidates"]) == len(ids), "candidate count")
                for r, row in zip(ids, logits, strict=True):
                    greedy = max(range(len(row)), key=row.__getitem__)
                    check(candidates[r][0] == greedy, "prediction mismatch")
                    token = None
                    if cursors[r] >= len(prompts[r]):
                        predictions.append([r, cursors[r]-1, digest(prompts[r]+outputs[r]), greedy, digest(row)])
                        outputs[r].append(greedy)
                        token = greedy
                    expected.append([r, token])
                exact(e["out"], expected, "delivery owner/position")
                active = None
            else:
                raise ValueError(f"unknown event {op} at {index}")

    check(active is None and not live and released == submits == set(prompts) and prompts, "lifecycle")
    exact(dict(outputs), results, "delivery differs from wire")
    summary = observed["observation"]["actual_attention"]
    check(summary["total_calls"] == sum(routes.values()) and len(routes) == len(summary["executions"])
          and all(routes[a["engine"], a["workload"], a["execution_path"]] == a["count"]
                  for a in summary["executions"]), "summary disagrees with execution")
    stores = {}
    for dev, ptr, extent, _ in (*allocations.values(), *projections.values()):
        check(stores.setdefault((dev, ptr), extent) == extent, "storage identity")
    return dict(issued=bool(submits), delivered=outputs == results, released=not live,
                tokens=results, trace=traces, predictions=predictions, counts=dict(marks),
                actual_engine=events[next(i for i, x in enumerate(events) if x["op"] == "route")]["engine"],
                peaks=dict(peaks), projection_stores=len(stores)-len(allocations),
                observed_storage=sum(stores.values()), kv_bytes=sum(a[2] for a in allocations.values()),
                attention_elements=numel, max_abs=delta)


def load_case(path, anchor, *, events="events.gz", observed="observed.json"):
    def read(name):
        return json.loads((path/name).read_bytes())
    cfg = read("config.json")
    exact(read("requests.json"), cfg["requests"], "requests")
    return (cfg, anchor, json.loads(gzip.decompress((path/events).read_bytes())),
            read("plain.json"), read(observed), read("entry.json"))

