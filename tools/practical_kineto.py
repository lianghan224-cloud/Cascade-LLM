"""Offline, fail-closed replay of the selected Kineto Chrome events. No torch import."""
from bisect import bisect_right
from collections import Counter, defaultdict
from math import isfinite

SCHEMA = "cascade.practical.kineto.v1"
STEP = "cascade.device.step."
LAYER = "cascade.d3.layer."
SDPA = "aten::scaled_dot_product_attention"
FLASH = "aten::_scaled_dot_product_flash_attention"
INNER = "aten::_flash_attention_forward"
LEAVES = {FLASH, "aten::_scaled_dot_product_efficient_attention",
          "aten::_scaled_dot_product_attention_math", "aten::_scaled_dot_product_cudnn_attention"}
RUNTIME = {"cuda_runtime", "cuda_driver"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def natural(x):
    return type(x) is int and x >= 0


def positive(x):
    return type(x) is int and x > 0


def duration(x):
    return type(x) in (float, int) and isfinite(x) and x > 0


def _launch(e):
    return e["cat"] in RUNTIME and e["name"].startswith(("cudaLaunchKernel", "cuLaunchKernel"))


def _copy(e):
    return e["cat"] in RUNTIME and e["name"].startswith(("cudaMemcpy", "cuMemcpy"))


def _h2d(e):
    return e["cat"] == "gpu_memcpy" and e["name"].startswith("Memcpy HtoD")


def _marker(e):
    return (e["cat"] == "user_annotation" and e["name"].startswith((STEP, LAYER))
            or e["cat"] == "cpu_op" and (e["name"] in {SDPA, INNER}
                                         or e["name"].startswith("aten::_scaled_dot_product")))


def _corr(e):
    c = e["args"]["correlation"]
    require(positive(c), "invalid CUPTI correlation ID")
    return c


def _end(e):
    return e["ts"] + e["dur"]


def _inside(container, event, *, same_thread=True):
    # Chrome exports microseconds with nanosecond precision.
    return (container["pid"] == event["pid"]
            and (not same_thread or container["tid"] == event["tid"])
            and container["ts"] <= event["ts"] and _end(event) <= _end(container) + .002)


class _Intervals:
    """Index disjoint dispatches on a single CPU worker by their launch time."""
    def __init__(self, events):
        self.rows = sorted(events, key=lambda e: e["ts"])
        self.ts = [e["ts"] for e in self.rows]
        require(all(_end(a) <= b["ts"] + .002 for a, b in zip(self.rows, self.rows[1:])),
                "overlapping CPU dispatch intervals")

    def find(self, event, *, same_thread=True):
        i = bisect_right(self.ts, event["ts"]) - 1
        if i >= 0 and _inside(self.rows[i], event, same_thread=same_thread):
            return i
        return None


def select_segment(raw):
    """Keep original, unmodified events. Exclude unrelated model kernels and D2H samples.

    A launch is selected by CPU nesting, never by the presence of a successful
    GPU record. Dropped GPU activity must still leave an unmatched CPU launch.
    """
    events = [e for e in raw["traceEvents"] if e.get("ph") == "X" and "cat" in e]
    markers = [e for e in events if _marker(e)]
    leaves = _Intervals(e for e in markers if e["name"] in LEAVES)
    launches = [e for e in events if _launch(e) and leaves.find(e) is not None]
    ids = {_corr(e) for e in launches}
    copies = [e for e in events if _h2d(e)]
    copy_ids = {_corr(e) for e in copies}
    selected = markers + launches + copies + [
        e for e in events if (e["cat"] == "kernel" and _corr(e) in ids)
        or (_copy(e) and _corr(e) in copy_ids)]
    selected.sort(key=lambda e: (e["ts"], -e["dur"]))
    return dict(deviceProperties=raw["deviceProperties"], traceEvents=selected)


def _host(e, pid):
    require(e["pid"] == pid and positive(e["tid"]) and duration(e["ts"]) and duration(e["dur"]),
            "unbound process, thread or CPU time")


def _gpu(e, launch):
    a = e["args"]
    require(natural(a["device"]) and a["device"] == 0 and natural(a["stream"])
            and duration(e["ts"]) and duration(e["dur"]) and e["ts"] >= launch["ts"]
            and type(e["name"]) is str and e["name"].strip()
            and e["name"].strip().lower() not in {"unknown", "unavailable", "none", "cpu"},
            "missing device, stream, duration or device operation")
    # CUPTI's correlation is authoritative. External IDs identify nested ATen
    # children and need not be the ID of the enclosing SDPA leaf.
    x, y = (r["args"].get("External id") for r in (launch, e))
    require(x is None or y is None or x == y, "runtime/GPU external ID mismatch")
    return dict(name=e["name"], stream=a["stream"], correlation=_corr(e), us=e["dur"],
                launch_tid=launch["tid"], launch_us=launch["ts"], start_us=e["ts"])


def _shapes(e, n=3):
    s = e["args"]["Input Dims"]
    require(type(s) is list and len(s) >= n, "unrecorded ATen input dimensions")
    return s[:n]


def _dispatches(step, layer, heads, dim, mode):
    if mode=="requestwise":
        for owner,q,pos in zip(step["owners"],step["q_lengths"],step["start_positions"],strict=True):
            yield owner, [[1,heads,q,dim],[1,heads,pos+q,dim],[1,heads,pos+q,dim]], None
    else:
        from .t05_attention_proof import _buckets, _mask
        require(mode=="bucketed_sdpa" and step["attention_mode"]==mode
                and len(set(step["owners"]))==len(step["owners"])==len(step["q_lengths"])
                and step["sequence_lengths"]==[p+q for p,q in zip(step["start_positions"],step["q_lengths"],strict=True)],
                "invalid physical batch inputs")
        for indices in _buckets(step["q_lengths"],step["sequence_lengths"]):
            owners=[step["owners"][i] for i in indices]
            width=len(owners)
            q = [step["q_lengths"][i] for i in indices]
            s = [step["sequence_lengths"][i] for i in indices]
            yield owners,[[width,heads,size,dim] for size in (max(q),max(s),max(s))],_mask(q,s)


def select_dense(raw):
    """Preserve original Linear events, including launches missing a device record."""
    from .r6_trace import select
    events = [e for e in raw["traceEvents"] if e.get("ph") == "X" and "cat" in e]
    parents = _Intervals(e for e in events if e["cat"] == "cpu_op" and e["name"] == "aten::linear")
    launches = [e for e in events if _launch(e) and parents.find(e) is not None]
    ids = {_corr(e) for e in launches}
    return dict(linear=parents.rows, launches=launches, r6=select(raw),
                kernels=[e for e in events if e["cat"] == "kernel" and _corr(e) in ids])


def replay_dense(segment, step, pid, gemms):
    """An ordinary Linear needs an exact ATen parent and correlated GPU work.

    Cooperative first tiles are driver operations, checked through R6 instead.
    """
    from .r6_trace import replay
    from .t06_gemm_proof import _same
    marker, = [e for e in segment["traceEvents"] if e["name"] == STEP + str(step["tick"])]
    dense = segment["dense"]
    parents = _Intervals(dense["linear"])
    expected = [e for e in gemms if e.get("implementation") != "cooperative"]
    require(expected and len(expected) == len(parents.rows), "missing or additional physical Linear")
    for event, gemm in zip(parents.rows, expected, strict=True):
        _host(event, pid)
        require(event["name"] == "aten::linear" and event["cat"] == "cpu_op" and event["ph"] == "X"
                and _inside(marker, event)
                and _same(_shapes(event, 2), [gemm["input_shape"], gemm["weight_shape"]]),
                "ATen projection order, dimensions or worker changed")
    occupied = {_corr(e) for e in segment["traceEvents"] if e["cat"] in RUNTIME}
    launches, kernels, owners = {}, {}, {}
    for event in dense["launches"]:
        _host(event, pid)
        corr, index = _corr(event), parents.find(event)
        require(event["ph"] == "X" and _launch(event) and index is not None
                and corr not in launches and corr not in occupied, "unbound or ambiguous Linear launch")
        launches[corr] = event
        owners[corr] = index
    matrix = Counter()
    for event in dense["kernels"]:
        corr = _corr(event)
        require(event["ph"] == "X" and event["cat"] == "kernel" and corr in launches and corr not in kernels
                and _end(event) <= _end(marker) + 5, "missing, late or repeated projection kernel")
        kernels[corr] = event
        _gpu(event, launches[corr])
        symbol = event["name"].lower()
        if (any(key in symbol for key in ("gemm","gemv","matmul"))
                and not any(key in symbol for key in ("splitk_reduction","reduce_kernel","splitk_reducer"))):
            matrix[owners[corr]] += 1
    require(kernels.keys() == launches.keys() and matrix == Counter(range(len(parents.rows))),
            "missing or additional CUDA matrix multiply for an ATen Linear")
    # A grouped projection is visible in two independent trace selections.
    # Bind the entire launch set, including split reductions, to the same GPU
    # records so the fusion receipt cannot claim an unrelated multiply.
    fused = replay(dict(segment=segment, linear=dense["linear"], r6=dense["r6"]), step, pid)
    projection_ids = {e["correlation"] for f in fused if f["operation"] == "linear" for e in f["kernels"]}
    fused_markers = _Intervals(e for e in dense["r6"] if e["cat"] == "user_annotation")
    require(projection_ids == {c for c,e in launches.items() if fused_markers.find(e) is not None},
            "different R6 and Linear projection correlations")
    for event in dense["r6"]:
        if _launch(event) and _corr(event) in launches:
            require(_same(event,launches[_corr(event)]), "R6 Linear launch differs from ATen")
        if event["cat"] == "kernel" and _corr(event) in kernels:
            require(_same(event,kernels[_corr(event)]), "R6 Linear kernel differs from ATen")
    return dict(linear_calls=len(expected), linear_kernel_count=len(kernels), fusion_kernels=fused)


def _segment(segment, steps, layers, pid, card, geometry, hf, attention_mode="requestwise"):
    props, = segment["deviceProperties"]
    require(natural(props["id"]) and props["id"] == 0 and props["name"] == card["device_name"]
            and positive(props["computeMajor"]) and natural(props["computeMinor"])
            and f'sm{props["computeMajor"]}{props["computeMinor"]}' == card["sm"],
            "Kineto trace device differs from the bound device")
    markers, runtime, gpu = [], {}, {}
    for e in segment["traceEvents"]:
        require(e["ph"] == "X", "non-duration evidence")
        if _marker(e):
            _host(e, pid)
            markers.append(e)
        elif _launch(e) or _copy(e):
            _host(e, pid)
            c = _corr(e)
            require(c not in runtime, "ambiguous runtime correlation")
            runtime[c] = e
        else:
            require(e["cat"] == "kernel" or _h2d(e), "unexpected device activity")
            c = _corr(e)
            require(c not in gpu, "reused GPU activity correlation")
            gpu[c] = e
    require(gpu and gpu.keys() == runtime.keys(), "missing GPU activity or runtime launch")
    marks = _Intervals(e for e in markers if e["name"].startswith(STEP))
    layer_marks = _Intervals(e for e in markers if e["name"].startswith(LAYER))
    calls = _Intervals(e for e in markers if e["name"] == SDPA)
    leaves = _Intervals(e for e in markers if e["name"] in LEAVES)
    inner = _Intervals(e for e in markers if e["name"] == INNER)
    require(len(markers) == sum(len(x.rows) for x in (marks, layer_marks, calls, leaves, inner)),
            "unknown SDPA leaf")
    count = len(marks.rows)
    require(0 < count <= len(steps) and len(layer_marks.rows) == count * layers
            and len(calls.rows) == len(leaves.rows) ==
            sum(1 for s in steps[:count] for _ in _dispatches(s,0,geometry[0],geometry[2],attention_mode)) * layers, "incomplete layer or SDPA coverage")
    nested, kernels, transfers = {}, defaultdict(list), defaultdict(list)
    for e in inner.rows:
        i = leaves.find(e)
        require(i is not None and leaves.rows[i]["name"] == FLASH and i not in nested,
                "unbound or duplicated inner Flash operation")
        nested[i] = e
    for c, e in sorted(runtime.items(), key=lambda item: item[1]["ts"]):
        g = gpu[c]
        info = _gpu(g, e)
        tick = marks.find(e, same_thread=False)
        # An asynchronous launch may outlive the host SDPA call. The enclosing
        # step awaits its actual streams. Allow 5 us for clock conversion.
        require(tick is not None and _end(g) <= _end(marks.rows[tick]) + 5,
                "device work outlasts its completed work item")
        if _launch(e):
            i = leaves.find(e)
            require(i is not None and g["cat"] == "kernel", "kernel has no enclosing SDPA leaf")
            kernels[i].append(info)
        else:
            require(_h2d(g) and positive(g["args"]["bytes"]),
                    "unattributed or empty H2D transfer")
            transfers[tick].append(dict(info, nbytes=g["args"]["bytes"]))
    h, kv, d = geometry
    result, n = [], 0
    for j, marker in enumerate(marks.rows):
        step = steps[j]
        require(marker["name"] == STEP + str(step["tick"]) and marker["tid"] == step["thread"],
                "wrong step or worker")
        operations = []
        for layer in range(layers):
            m = layer_marks.rows[j * layers + layer]
            require(m["name"] == LAYER + str(layer) and _inside(marker, m), "wrong layer attribution")
            for owner,qkv,mask_kind in _dispatches(step,layer,h,d,attention_mode):
                parent, leaf = calls.rows[n], leaves.rows[n]
                if (not hf and mask_kind is None and "precision" in step):
                    qlen,valid=qkv[0][-2],qkv[1][-2]
                    suffix=1<qlen<valid
                    expected="aten::_scaled_dot_product_efficient_attention" if suffix else FLASH
                    require(leaf["name"]==expected,"unexpected requestwise SDPA implementation")
                    if suffix:
                        require(_shapes(parent,4)[3][-2:]==[qlen,valid],"missing suffix mask")
                if mask_kind is not None:
                    b,_,q,d_head=qkv[0]
                    mask=[b,1,q,qkv[1][2]] if mask_kind=="suffix" else []
                    expected="aten::_scaled_dot_product_efficient_attention" if mask else FLASH
                    require(_shapes(parent,4)[3]==mask and leaf["name"]==expected,
                            "unexpected bucket mask, SDPA backend or fallback")
                require(_inside(m, parent) and _inside(parent, leaf) and _shapes(parent) == qkv
                        and _shapes(leaf) == qkv and all(positive(i) for e in (parent, leaf)
                                                       for shape in _shapes(e) for i in shape),
                        "physical SDPA shape, owner order or parent mismatch")
                require(kernels[n] and (not hf or leaf["name"] == FLASH), "no kernel or unexpected HF leaf")
                witness = [dict(layer=layer, op=leaf["name"], shapes=_shapes(leaf), sdpa_input=_shapes(parent))]
                if n in nested:
                    # Pinned 2.4.1 attention.cu transposes BHTD to BTHD and
                    # passes nullopt for both cumulative sequence arrays.
                    actual = _shapes(nested[n], 5)
                    require(actual == [[b,t,heads,dim] for b,heads,t,dim in qkv] + [[], []],
                            "inner Flash tensors or cumulative offsets changed")
                    witness.append(dict(layer=layer, op=INNER, shapes=actual,
                                        sdpa_input=_shapes(parent), flash_parent=True))
                operations.append(dict(layer=layer, owner=owner, physical_width=_shapes(leaf)[0][0],
                                       leaf=leaf["name"], events=witness, kernels=kernels[n],
                                       **({"mask":mask} if mask_kind is not None else {})))
                n += 1
        result.append(dict(tick=step["tick"], logical_batch=len(step["owners"]), operations=operations,
                           h2d=transfers[j], host_us=marker["dur"]))
    return result


def replay_trace(trace, steps, *, layers, pid, card, geometry, hf=False, attention_mode="requestwise"):
    """Return one row per scheduler work item, including every actual launch."""
    try:
        require(attention_mode in ("requestwise","bucketed_sdpa") and (not hf or attention_mode=="requestwise")
                and trace["schema"] == SCHEMA and steps and positive(pid) and positive(layers)
                and len(geometry) == 3 and all(positive(n) for n in geometry)
                and geometry[0] % geometry[1] == 0, "missing trace identity or geometry")
        output = []
        for segment in trace["segments"]:
            output.extend(_segment(segment, steps[len(output):], layers, pid, card, geometry, hf, attention_mode))
        require(len(output) == len(steps), "truncated Kineto segments")
        return output
    except (KeyError, TypeError, IndexError, AttributeError, OverflowError) as ex:
        raise ValueError("malformed Kineto evidence") from ex


def layer_proofs(row):
    groups = defaultdict(list)
    for operation in row["operations"]:
        groups[operation["layer"]].extend(operation["events"])
    return {layer: dict(leaf_events=events, ops=dict(Counter(e["op"] for e in events)))
            for layer, events in groups.items()}
