"""Evidence for explicit Native runs. No discovery, compilation or model loading here."""
import importlib.metadata
from .qualify_generic_decode import ROOT, digest
from .release_d2_evidence import demand

CORE = (
    "tools/qualify_release_d2.py", "tools/release_d2_capture.py", "tools/native_d2_identity.py",
    "tools/serve_native_varlen_research.py", "tools/serve_gloo_pp_cpu.py",
    "layer_streaming/kv/cuda_writer.py", "layer_streaming/kv/cuda_source.py",
    "layer_streaming/providers/generic_cuda/nvrtc.py",
    "layer_streaming/kv/execution.py", "layer_streaming/kv/ownership.py",
    "layer_streaming/kv/slot_mapping.py", "layer_streaming/kv/runtime.py",
    "layer_streaming/batch_scheduler.py", "layer_streaming/batch_schedule.py",
    "layer_streaming/attention/paged/dispatcher.py", "layer_streaming/attention/paged/reference.py",
    "layer_streaming/attention/paged/native_varlen_research.py",
    "layer_streaming/attention/paged/native_varlen_pack.py",
    "layer_streaming/attention/paged/native_varlen_abi.py", "layer_streaming/llama31.py",
    "layer_streaming/mixed_runtime.py",
)
EXTRA = (
    "layer_streaming/qwen3.py","layer_streaming/mixed_vocab.py","layer_streaming/entry_binding.py",
    "layer_streaming/entry_manifest.py","layer_streaming/backend_plan.py",
    "layer_streaming/model_contracts.py", "layer_streaming/model_config.py",
    "layer_streaming/model_families.py", "tools/d3_capture.py", "tools/d3_operand_proof.py",
    "tools/replay_validation_service.py","layer_streaming/service.py","layer_streaming/chat.py",
    "tools/d2_coverage.py", "tools/release_d2_routes.py","tools/release_d2_evidence.py","tools/release_d2_http.py",
    "layer_streaming/diagnostic_taps.py", "layer_streaming/dense_compute.py", "tools/practical_lifecycle.py", "tools/practical_kineto.py",
    "tools/practical_cuda_capture.py", "tools/practical_device_evidence.py",
    "layer_streaming/execution_precision.py", "tools/t06_gemm_proof.py",
    "tools/t07_selection.py", "tools/t07_formal_capture.py", "tools/t05_capture.py",
    "tools/t05_attention_proof.py", "tools/r6_proof.py", "tools/r6_trace.py",
    "layer_streaming/attention/paged/bucketed_sdpa.py", "layer_streaming/dense_fusion.py",
    "layer_streaming/projection_fusion.py", "layer_streaming/fusion_math.py",
    "layer_streaming/kv/rope_kv.py", "layer_streaming/kv/rope_kv_source.py",
    "layer_streaming/final_fusion.py", "layer_streaming/fused_head_kernel.py",
)
TRANSFER_SOURCES = ("tools/b4_capture.py", "layer_streaming/transfer_accounting.py")


def native_identity(sm):
    from layer_streaming.kv.cuda_writer import writer_identity
    return dict(schema="cascade.native.evidence.v2", writer=writer_identity(sm),
                sources={f:digest(ROOT/f) for f in CORE+EXTRA+TRANSFER_SOURCES},
                dependencies={name:importlib.metadata.version(name) for name in
                              ("torch","transformers","safetensors","tokenizers","numpy","accelerate")})


def check_loaded(ident, run):
    runtime = run["runtime_sources"]
    required = {"tools/release_d2_capture.py"}
    if run["arm"] != "hf":
        # The -m launcher executes as __main__, bound separately to the source tree and wheel.
        required.update(set(CORE)-{"tools/qualify_release_d2.py"})
        required.update(TRANSFER_SOURCES)
        if ident.get("entry_manifest_sha256"):
            required.add("layer_streaming/entry_manifest.py")
        executor = expected_executor(ident).executor_type
        required.add(executor.__module__.replace(".", "/")+".py")
    expected = ident["native"]["sources"]
    demand(all(k in runtime and runtime[k] == expected[k] for k in required), "missing actual Native runtime source")


def _natural(value):
    return type(value) is int and value >= 0


def _transfer_layout(cap, layers, hidden_size):
    """Bind manifest captures to the byte layout actually loaded on this rank."""
    from types import SimpleNamespace
    from layer_streaming.benchmarking import comparison_fingerprint
    from layer_streaming.dense_weight_layout import canonical, projection_slots
    placement = cap["placement"]
    layout = placement.get("execution_plan")
    entry = cap.get("entry_identity")
    if entry is None and layout is None:
        # Standalone parser observations have no manifest and grant no qualification.
        return None
    demand(layout and (entry is None or (
        comparison_fingerprint(layout) == entry["weight_plan_sha256"]
        and entry["dtype"] == "torch.bfloat16" and entry["device"] == "cuda:0"
        and entry["configured_limits"]["slots"] == placement["slot_count"])),
        "missing or changed D2 weight plan")
    geometry = layout["geometry"]
    demand(geometry["num_hidden_layers"] == layers and hidden_size in (None,geometry["hidden_size"])
           and placement["store_mode"] in ("full_pinned","pinned_staging")
           and _natural(placement["slot_count"]) and placement["slot_count"] > 0
           and _natural(placement["store_generation"]) and placement["runtime_instance"],
           "transfer placement or model geometry")
    expected = {canonical(layer,target):list(shape) for layer in range(layers)
                for target,_,_,shape in projection_slots(SimpleNamespace(**geometry))}
    units = {}
    for unit in layout["units"]:
        key = unit["unit_id"]
        pieces = []
        names = placement["streamed"].get(key,placement["resident"].get(key))
        demand(key not in units and names == [t["weight_name"] for t in unit["tensors"]],
               "weight placement differs from frozen units")
        for t in unit["tensors"]:
            name = t["weight_name"]
            w = layout["weights"][name]
            shape = w["storage_shape"]
            demand(w["storage_dtype"] == t["storage_region"] == "bfloat16"
                   and shape == w["logical_shape"] == expected.get(name)
                   and all(type(extent) is int and extent > 0 for extent in shape)
                   and t["storage_bytes"] == 2*shape[0]*shape[1]
                   and t["host_offset"] == layout["host_offsets"][name]
                   and t["host_offset"]+t["storage_bytes"] <= layout["regions"]["bfloat16"]["bytes"],
                   "wrong BF16 shard shape, source or payload")
            pieces.append((name,t["storage_region"],t["host_offset"],t["storage_bytes"],t["device_offset"]))
        demand(unit["transfer_bytes"] <= layout["slot_bytes"], "transfer exceeds slot")
        units[key] = pieces, unit["transfer_bytes"]
    demand(set(units) == placement["streamed"].keys() | placement["resident"].keys(),
           "unplanned transfer unit")
    return units


def _check_transfers(ledger, placement, layout, hidden_size, attention_channels):
    """Recompute commands and byte counts, including padding only for staged copies."""
    device = ledger.get("device")
    demand(device == "cuda:0", "wrong transfer destination device")
    mode = ledger.get("store_mode", "full_pinned")
    demand(mode in ("full_pinned","pinned_staging") and _natural(ledger.get("store_generation")),
           "invalid transfer source")
    if layout is not None:
        demand(all(ledger.get(k) == placement[k] for k in ("runtime_instance","store_mode","store_generation"))
               and ledger.get("checked_physical_pcie") is False
               and ledger.get("scope") == "streamed_transformer_units_only", "unbound transfer source")
    slots, order = {}, set()
    total = commands = 0
    for entry in ledger["entries"]:
        slot = entry.get("slot")
        demand(_natural(slot) and (layout is None or slot < placement["slot_count"]), "invalid transfer slot")
        pieces = [tuple(s) for s in entry["shards"]]
        stop = size = 0
        for name,region,host,shard_bytes,dst in pieces:
            demand(region in ("bf16","bfloat16") and all(_natural(x) and x%2 == 0 for x in (host,shard_bytes,dst))
                   and shard_bytes > 0 and dst >= stop, "invalid BF16 shard size or offset")
            if hidden_size is not None:
                demand(shard_bytes % (2*hidden_size) == 0, "BF16 shard does not contain complete matrix rows")
                if name.endswith((".q_proj.weight", ".o_proj.weight")) and attention_channels:
                    demand(shard_bytes == 2*hidden_size*attention_channels, "BF16 attention shard has wrong shape")
            stop = dst+shard_bytes
            size += shard_bytes
        padded = (stop+255)//256*256
        if layout is not None:
            expected, extent = layout[entry["unit"]]
            demand(pieces == expected and extent == padded, "shard offsets or size differ from frozen plan")
        count, payload = (1,padded) if mode == "pinned_staging" else (len(pieces),size)
        demand(type(entry["commands"]) is int and entry["commands"] == count > 0, "wrong copy commands")
        demand(type(entry["payload_bytes"]) is int and entry["payload_bytes"] == payload, "wrong shard payload")
        commands += count
        total += payload
        if layout is not None:
            source = entry.get("source", {})
            demand(source.get("kind") == mode and source.get("source_device") == "cpu"
                   and source.get("source_pinned") is True and source.get("storage_identity_matched") is True
                   and type(source.get("piece_count")) is int and source["piece_count"] == count
                   and source.get("destination_device") == device, "unverified transfer source or device")
            proof = entry.get("proof", {})
            sequence = [proof.get(k) for k in ("copy_record","compute_wait","compute_record")]
            reuse = proof.get("reuse_wait")
            if slot in slots:
                demand(_natural(reuse) and slots[slot] < reuse, "invalid transfer slot reuse")
                sequence.insert(0,reuse)
            else:
                demand(reuse is None, "unbound transfer slot reuse")
            demand(proof.get("device") == device and proof.get("ready_complete") is True
                   and proof.get("free_complete") is True and all(map(_natural,sequence))
                   and all(a < b for a,b in zip(sequence,sequence[1:]))
                   and not order.intersection(sequence), "missing or reused transfer completion event")
            order.update(sequence)
            slots[slot] = sequence[-1]
    demand(type(ledger["commands"]) is int and ledger["commands"] == commands, "wrong total copy commands")
    demand(type(ledger["payload_bytes"]) is int and ledger["payload_bytes"] == total, "wrong total payload")
    if layout is not None:
        delta = ledger.get("counter_delta")
        demand(delta == [1,commands,total] and all(map(_natural,delta)), "unbound transfer counter delta")
        if slots:
            drain = ledger.get("drain",{})
            demand(drain.get("waited_last_free") is True and _natural(drain.get("wait"))
                   and _natural(drain.get("sync")) and max(slots.values()) < drain["wait"] < drain["sync"],
                   "incomplete transfer drain")


def validate_work(cap, layers, writer, vocab, storage, *, prompt_lengths=None,
                  hidden_size=None, chunk_bytes=None):
    """Join the writer, publication, GEMM and projection observations to the scheduling trace."""
    calls = cap["calls"]
    events = cap["events"]
    work = cap["physical_work"]
    demand(type(layers) is int and layers > 0 and len(work)==len(calls) and calls
           and cap["kv_allocated_at_end"]==0, "incomplete physical work")
    demand(hidden_size is None or (type(hidden_size) is int and hidden_size > 0), "invalid model width")
    by_tick = {(event["tick"],event["layer"]):event for event in events}
    demand(len(events)==len(by_tick)==len(calls)*layers, "missing attention observations")
    streamed = cap["placement"]["streamed"]
    resident = cap["placement"]["resident"]
    layout = _transfer_layout(cap, layers, hidden_size)
    identity = cap.get("entry_identity") or {}
    native = identity.get("native", {})
    from .t07_formal_capture import capture_selection
    selected = capture_selection(identity.get("profile"), native, identity.get("configured_limits", {}))
    packed = False
    fusions = ()
    if selected is not None:
        mode, _, fusions, depth = selected
        packed = mode == "packed_live_rows"
        demand(prompt_lengths is not None and layout is not None and not resident
               and cap["placement"].get("prefetch_depth") == depth
               and type(cap["placement"]["prefetch_depth"]) is int, "unbound compact weight placement")
    # Small parser fixtures can supply only the observed Q operands. The
    # manifest path additionally checks every projection against the model plan.
    operands = events[0].get("operands")
    attention_channels = None
    if operands:
        q = operands[0]["qkv"][0]
        attention_channels = q[1]*q[-1]
    demand(not streamed.keys() & resident.keys(), "overlapping placement")
    names_by_unit = [name for names in (*streamed.values(), *resident.values()) for name in names]
    demand(len(names_by_unit)==len(set(names_by_unit)), "duplicated planned weight")
    fences = set()
    for call, row in zip(calls, work, strict=True):
        ids = call["request_ids"]
        lengths = list(map(len,call["ids"]))
        ends = [pos[-1]+1 for pos in call["positions"]]
        commits = [[owner,end,ver+1] for owner,end,(_,ver) in zip(ids,ends,call["gens"],strict=True)]
        demand(row["tick"]==call["tick"] and row["commits"]==commits and row["page_copies"]==0,
               "missing commit, stale generation or non-private page copy")
        demand(len(row["appends"])==layers, "missing append")
        for i, a in enumerate(row["appends"]):
            event = by_tick[(call["tick"],i)]
            fence = a["fence"]
            demand(a["layer"]==i and a["writer"]==writer and a["owners"]==ids and
                   event["request_ids"]==ids and a["lengths"]==lengths and a["phase"]==call["phase"]
                   and a["positions"]==call["positions"] and a["generations"]==call["gens"]
                   and a["completed"] is True and type(fence) is str and fence.startswith("kv-append-")
                   and fence not in fences and a["cuda_event"] is True,"writer/slot/completion drift")
            fences.add(fence)
        consumers = row["gemm"]
        expected = {f"model.layers.{i}.{part}.{op}_proj.weight"
                    for i in range(layers) for part, ops in
                    (("self_attn",("q","k","v","o")),("mlp",("gate","up","down"))) for op in ops}
        physical_rows = lengths
        if prompt_lengths is not None and call["phase"] == "prefill":
            prompt_limits = [prompt_lengths[rid] for rid in call["owners"]]
            demand(all(end <= count for end, count in zip(ends,prompt_limits,strict=True)),
                   "GEMM witness exceeds declared prompt")
        from .t06_gemm_proof import _same
        wanted = [[ids,sum(physical_rows)]] if packed else [[rid,m] for rid,m in zip(ids,physical_rows,strict=True)]
        demand(set(names_by_unit)==set(consumers)==expected
               and all(_same(v, wanted) for v in consumers.values()),
               "incomplete GEMM rows or weight owners")
        ledger = row["transfers"]
        demand(len(ledger["resident_units"]) == len(resident) and set(ledger["resident_units"])==resident.keys() and
               {x["unit"] for x in ledger["entries"]}==streamed.keys() and
               type(ledger["actual_units"]) is type(ledger["expected_units"]) is int and
               ledger["actual_units"]==ledger["expected_units"]==len(ledger["entries"])==len(streamed) and
               list(ledger["request_ids"])==ids and ledger["phase"]==call["phase"] and
               list(ledger["starts"])==[x[0] for x in call["positions"]],
               "transfer evidence differs from work item")
        _check_transfers(ledger, cap["placement"], layout, hidden_size, attention_channels)
        shards=set()
        for pos, entry in enumerate(ledger["entries"]):
            if "dense_compute_mode" in native:
                demand(entry["slot"] == (0 if depth == 0 else pos % cap["placement"]["slot_count"]),
                       "weight slot differs from prefetch policy")
            names = {s[0] for s in entry["shards"]}
            demand(names and len(names)==len(entry["shards"]) and names==set(streamed[entry["unit"]]) and
                   entry["payload_bytes"]>0 and entry["commands"]>0 and not shards.intersection(names) and set(entry["consumers"])==names
                   and tuple(entry["events"])==("copy_record","compute_wait","compute_record","coordinator_drained"),
                   "missing transfer consumer or completion")
            shards.update(names)
            for name, uses in entry["consumers"].items():
                expected_uses = wanted if packed else [[[owner],m] for owner,m in wanted]
                demand(name in consumers and _same(uses, expected_uses), "inconsistent shard consumers")
        width = sum(lengths) if cap["projection"]=="diagnostic_all" else len(ids)
        if prompt_lengths is not None:
            selected = [call["phase"] == "decode" or end == prompt_lengths[owner]
                        for end, owner in zip(ends,call["owners"],strict=True)]
            demand([v is not None for v in call["selected"]] == selected, "wrong sampling owners")
            counts = lengths if cap["projection"] == "diagnostic_all" else [1]*sum(selected)
            if not counts:
                demand(row["head"] == [] and row["head_launches"] == [], "unused projection")
                continue
            validate_head(row["head"],sum(counts),vocab,packed=packed)
            tile = vocab
            demand(type(hidden_size) is int and hidden_size > 0, "unbound model width")
            if storage == "streamed":
                capacity = row["head_slot_bytes"]
                demand(type(capacity) is int and type(chunk_bytes) is int and
                       capacity >= chunk_bytes > 0 and chunk_bytes % (2 * hidden_size) == 0,
                       "unbound vocabulary staging contract")
                target = (64 if call["phase"] == "prefill" else 32) * 1024**2
                chunks = max(1, min(target, capacity) // chunk_bytes)
                tile = chunks * (chunk_bytes // (2 * hidden_size))
            widths = [sum(counts)] if packed else counts
            validate_sdpa_head(row, storage, widths, widths, vocab, hidden_size=hidden_size,
                               tile_rows=tile, packed=packed, cooperative="final_head" in fusions)
            continue
        validate_head(row["head"], width, vocab)
        demand(all(h["storage"]==storage and h["backend"]=="deterministic_cuda_fp32_accum_native_output"
                   for h in row["head"]), "projection differs from bound Dense contract")


def validate_sdpa_head(row, storage, counts, physical_rows, vocab, *, hidden_size, tile_rows,
                       packed=False, cooperative=False):
    """Join the logical cover to actual ATen matrix launches in finish()."""
    spans = set()
    cursor = 0
    for count, m in zip(counts, physical_rows, strict=True):
        demand(m==count,"padded projection")
        spans.add((cursor, cursor + count, m))
        cursor += count
    launches = row.get("head_launches")
    records = row["head"]
    demand(launches and len(launches)==len(records), "missing head launch")
    if packed:
        demand(len(counts) == 1 and [r["vocab_start"] for r in records] == list(range(0, vocab, tile_rows)),
               "wrong packed head row count or tile order")
    for h, actual in zip(records, launches, strict=True):
        first = cooperative and h["vocab_start"] == 0
        backend = "cooperative" if first else ("torch_linear_packed_live_rows" if packed else
                                                "torch_linear_request_geometry")
        op = "cuLaunchCooperativeKernel" if first else "aten.linear.default"
        demand(h["storage"]==storage and h["backend"]==backend
               and all(type(h[k]) is int for k in ("m", "n", "k"))
               and (h["row_start"],h["row_end"],h["m"]) in spans
               and h["vocab_end"]==min(vocab,h["vocab_start"]+h["n"])
               and h["k"]==hidden_size and h["n"]==min(tile_rows,vocab-h["vocab_start"]) and h["vocab_start"]%tile_rows==0
               and (storage!="resident" or h["n"]==vocab)
               and actual==[op,h["m"],h["n"],h["k"],"torch.bfloat16"]
               and all(type(n) is int for n in actual[1:4]),
               "projection operator or request geometry drift")


def validate_head(records, width, vocab, *, packed=False):
    """Exact, non-overlapping rectangle cover across streamed or resident vocabulary slices."""
    demand(records and len({r["storage"] for r in records})==1, "missing or mixed head placement")
    ranges = [[] for _ in range(width)]
    for rec in records:
        a,b,u,v=(rec[k] for k in ("row_start","row_end","vocab_start","vocab_end"))
        allowed = (("torch_linear_packed_live_rows", "cooperative") if packed else
                   ("requestwise_torch_bf16", "deterministic_cuda_fp32_accum_native_output",
                    "torch_linear_request_geometry"))
        demand(all(type(x) is int for x in (a,b,u,v)) and 0<=a<b<=width and 0<=u<v<=vocab
               and rec["storage"] in ("resident","streamed") and rec["backend"] in allowed,
               "wrong projection operator or geometry")
        for j in range(a,b):
            ranges[j].append((u,v))
    for spans in ranges:
        cursor=0
        for u,v in sorted(spans):
            demand(u==cursor,"projection hole or overlap")
            cursor=v
        demand(cursor==vocab,"missing head projection")


def expected_executor(ident):
    import json
    from layer_streaming.model_registry import resolve_model
    config = json.loads(ident["checkpoint_config_utf8"])
    return resolve_model(config).adapter().declare_research_batch_model(config).dense_numerics


class NativeWorkCapture:
    """Bound to one isolated scheduler for diagnostics; ordinary services install no hooks."""

    def __init__(self, capture, stack):
        import torch
        from unittest.mock import patch
        from layer_streaming.kv.cuda_writer import writer_identity
        from .b4_capture import observe_transfers
        self.capture = capture
        self.rows = []
        svc = capture.s
        kv, ex, rt = svc.kv_runtime, svc.executor, svc.model_runtime
        self.placement = {label:{unit.unit_id:[tensor.weight_name for tensor in unit.tensors]
                                 for unit in units}
                          for label,units in (("resident",rt.resident_units),("streamed",rt.streamed_units))}
        # Match the execution-plan serialization in Manifest.identity.
        layout = rt.plan.as_dict()
        layout["geometry"].pop("model_id", None)
        self.placement.update(execution_plan=layout, runtime_instance=rt._runtime_identity,
                              store_generation=rt.store.load_generation, store_mode=rt.store.mode.value,
                              slot_count=len(rt.transfer_slots), prefetch_depth=rt.prefetch_depth)
        packed = getattr(ex, "dense_compute_mode", None) == "packed_live_rows"
        self.runtime = rt
        self.trace = stack.enter_context(observe_transfers(rt))
        plan = kv.attention_backend.plan
        plan.verify_registry(kv.dispatcher.registry,kv.dispatcher.provider_name,kv.dispatcher.prefill_provider_name)
        if plan.execution.compact_output:
            from torch.utils._python_dispatch import TorchDispatchMode
            from layer_streaming.dense_fusion import enabled
            if enabled("final_head"):
                from layer_streaming import fused_head_kernel
                launch = fused_head_kernel.launch
                def cooperative(hidden, positions, norm, eps, normalized, weight):
                    value = launch(hidden, positions, norm, eps, normalized, weight)
                    demand(value.is_cuda and value.device == weight.device == normalized.device
                           and value.dtype == weight.dtype == normalized.dtype == torch.bfloat16
                           and value.shape == (normalized.shape[1], len(weight)), "cooperative head geometry")
                    self.row["head_launches"].append(["cuLaunchCooperativeKernel", len(value), len(weight),
                                                      weight.shape[1], str(value.dtype)])
                    return value
                stack.enter_context(patch.object(fused_head_kernel, "launch", new=cooperative))
            finish = ex.finish
            class HeadObserver(TorchDispatchMode):
                def __torch_dispatch__(mode, func, types, args=(), kwargs=None):
                    value = func(*args, **(kwargs or {}))
                    if func is torch.ops.aten.linear.default:
                        x, w = args[:2]
                        demand(x.is_cuda and x.device==w.device==value.device
                               and x.dtype==w.dtype==value.dtype, "head launch device or dtype")
                        self.row["head_launches"].append([str(func), len(x), w.shape[0],
                                                          w.shape[1], str(value.dtype)])
                    return value
            def observed_finish(state):
                self.row["head_launches"] = []
                if ex.vocab_runtime is not None and ex.vocab_runtime.stream_lm_head:
                    demand(rt.transfer_slots and all(x.numel()==rt.plan.slot_bytes and x.dtype==torch.uint8
                           for x in rt.transfer_slots), "unbound physical transfer slots")
                    self.row["head_slot_bytes"] = rt.plan.slot_bytes
                # Torch 2.4 dispatch modes on dtype-changing views of inference
                # tensors can alter version handling. Observe only F.linear.
                linear = torch.nn.functional.linear
                def observed_linear(*args, **kwargs):
                    with HeadObserver():
                        return linear(*args, **kwargs)
                with patch.object(torch.nn.functional, "linear", new=observed_linear):
                    return finish(state)
            stack.enter_context(patch.object(ex, "finish", new=observed_finish))
        writer = kv.kv_kernel_backend
        identity = writer_identity(plan.target.sm)
        commit = kv.ownership.commit
        copy_page = kv.store.copy_page

        def append(layer, actual, states, lengths, fence):
            demand(actual is writer and self.capture.current is not None,"unbound append writer")
            self.row["appends"].append(dict(
                layer=layer, writer=identity, owners=[s.request_id for s in states], lengths=list(lengths),
                phase=ex.kv_cache.work_item_meta.phase, fence=fence.operation_id,
                positions=[list(range(s.pending_append.start,s.pending_append.end)) for s in states],
                generations=[[capture.gens[s._generation],s.version] for s in states],
                cuda_event=isinstance(fence.cuda_event,torch.cuda.Event)))
            self.fences.append(fence)

        def committed(state):
            result = commit(state)
            self.row["commits"].append([state.request_id,state.sequence_length,state.version])
            return result

        def copied(*args,**kwargs):
            result = copy_page(*args,**kwargs)
            self.row["page_copies"] += 1
            return result

        def gemm(name, owners, m):
            current = self.capture.current
            demand(current and type(m) is int and m > 0, "unbound weight consumer")
            if packed:
                demand(list(owners) == current["request_ids"] and m == sum(map(len, current["ids"])),
                       "wrong packed projection owners or live rows")
            else:
                demand(len(owners) == 1, "expected requestwise GEMM")
            self.row["gemm"].setdefault(name,[]).append([list(owners) if packed else owners[0],m])

        def transfer(data):
            demand("transfers" not in self.row, "multiple transfer records")
            self.row["transfers"]=data

        stack.enter_context(patch.object(kv,"_append_observer",new=append,create=True))
        stack.enter_context(patch.object(kv.ownership,"commit",new=committed))
        stack.enter_context(patch.object(kv.store,"copy_page",new=copied))
        stack.enter_context(patch.object(ex,"_diagnostic_weight_consumer",new=gemm))
        stack.enter_context(patch.object(ex,"_diagnostic_head_projection",new=lambda r:self.row["head"].append(r)))
        rt.enable_transfer_capture(True,sink=transfer)
        stack.callback(rt.enable_transfer_capture,False)

    def begin(self, tick):
        self.before = self.runtime.transfer_stats()
        self.trace.steps.clear()
        self.trace.active = True
        self.fences=[]
        self.row = dict(tick=tick,appends=[],commits=[],gemm={},page_copies=0,head=[])

    def finish(self):
        self.trace.active = False
        self.trace.steps.clear()
        for item,fence in zip(self.row["appends"],self.fences,strict=True):
            item["completed"] = (fence.status=="completed" and fence.completion_epoch is not None)
        demand("transfers" in self.row, "no drained transfer record")
        after = self.runtime.transfer_stats()
        demand(not after["capture_errors"] and not after["failed_or_quarantined"]
               and not after["owned_transfer_slots_live"], "undrained transfer capture")
        self.row["transfers"]["counter_delta"] = [
            after[k] - self.before[k] for k in ("completed_work_items", "cumulative_completed_copy_commands",
                                               "cumulative_completed_copy_payload_bytes")]
        self.rows.append(self.row)
        self.row=None
        self.fences=[]
