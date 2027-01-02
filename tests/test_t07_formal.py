"""Synthetic CPU-only admission and physical-evidence regressions."""
from collections import Counter
from copy import deepcopy
from dataclasses import replace
from unittest import TestCase
from unittest.mock import patch

from tools import practical_kineto as kineto
from tools import t06_gemm_proof as gemm
from tools import t07_formal_capture as capture
from tools.native_d2_identity import validate_head, validate_sdpa_head
from tools.practical_device_evidence import _physical
from tools.release_d2_routes import PREFILL, SDPA, SDPA_OP, validate_sdpa_operands
from tools.t07_selection import ARMS, FUSIONS, POLICY, select
from .test_t05_independent import _fixture, _trace_fixture
from .test_t06_independent import _ledger_fixture


def p128_case():
    limits = dict(max_batch_requests=3,max_active=3,max_batch_tokens=192,
                  prefill_chunk_tokens=64,page_size=16,page_count=64,max_context_tokens=133)
    return dict(case_id="p128", schema="cascade.d2.case.v1", panel="boundary", limits=limits,
                requests=[dict(id=f"b{i}",prompt_ids=[i+1]*n,forced_ids=[4,5,6])
                          for i,n in enumerate((127,128,129))])


def _entry(model):
    return dict(profile=SDPA,checkpoint="/unused",checkpoint_sha256=model.checkpoint,
                limits=dict(page_count=64,page_size=16,max_batch_size=3,prefill_chunk_tokens=64,
                            slots=2,prefetch_depth=2,vocab_chunk_mib=4,host_budget_mib=102400,
                            pinned_budget_mib=512,gpu_weight_budget_mib=4096,safety_margin_mib=1024),
                native=dict(sm="sm89",max_context=133,prefill_batch_tokens=192,workspace_mib=128))


class Plans(TestCase):
    def test_capture_refuses_stripped_policy_on_changed_attention_or_prefetch(self):
        base = _entry(gemm._MODELS[0])
        self.assertIsNone(capture.capture_selection(base["profile"],base["native"],base["limits"]))
        for arm, depth in (("A",0),("B",0),("C",2),("D",2)):
            entry = select(base,arm,(),depth)
            native = entry["native"]
            self.assertEqual(capture.capture_selection(SDPA,native,entry["limits"]),(*ARMS[arm],(),depth))
            for name in ("fusions","dense_compute_mode","precision_sha256"):
                native.pop(name)
                with self.subTest(arm=arm,depth=depth,removed=name), self.assertRaises(ValueError):
                    capture.capture_selection(SDPA,native,entry["limits"])

    def test_descriptors_match_explicit_manifests_for_both_models_all_six_roles(self):
        case = p128_case()
        for model in gemm._MODELS:
            entry = _entry(model)
            pin = gemm._digest([{k:v for k,v in entry.items() if k!="checkpoint"},case])
            headers = tuple((str(i),sha,1,1) for i,sha in enumerate(gemm._HEADER_DIGESTS[model.family]))
            with patch.dict(gemm._CASES, {(model.family,"p128"):pin}), \
                    patch.object(gemm,"_read_headers",return_value=headers), \
                    patch.object(gemm,"_pinned_metadata",return_value=dict(rms_norm_eps=1e-6)):
                for arm,names in (("A",()),("B",()),("C",()),("D",()),("D",FUSIONS)):
                    for depth in (0,2):
                        explicit = select(entry,arm,names,depth)
                        descriptor = deepcopy(entry)
                        descriptor["limits"]["prefetch_depth"] = depth
                        mode,attention = ARMS[arm]
                        if attention == "bucketed_sdpa":
                            descriptor["native"]["attention_mode"] = attention
                        for role in gemm._ROLES[1:]:
                            with self.subTest(model=model.family,arm=arm,fusions=names,role=role,depth=depth):
                                plan = gemm.plan_for_case(explicit,case,role=role)
                                bare = gemm.plan_for_case(descriptor,case,role=role,mode=mode,fusions=names)
                                self.assertEqual(bare,plan)
                                receipt = gemm.plan_receipt(plan)
                                self.assertEqual(receipt["precision_sha256"],POLICY)
                                self.assertEqual(receipt["prefetch_depth"],depth)
                                self.assertEqual(receipt["resident_prefix_layers"],0)
                                self.assertEqual(sum(sum(t.outputs) for t in plan.steps),
                                                 12 if role.endswith("-ordinary") else 393)
                                self.assertEqual(len(receipt["projections"]),4 if names else 7)
                                self.assertEqual(len(plan.units),4*model.layers)
                                self.assertEqual(receipt["budget"]["gpu_transfer_slots_bytes"],2*plan.slot_bytes)
                                self.assertEqual([receipt["tiles"][p][-1][1] for p in ("prefill","decode")],
                                                 [4480,384] if model.family=="qwen" else [model.vocab]*2)
                wrong = dict(plan.budget,gpu_total_bytes=1)
                with self.assertRaisesRegex(ValueError,"budget"):
                    gemm.plan_for_case(explicit,case,role="teacher",budget=wrong)

    def test_reject_partial_selections_before_reading_headers(self):
        case, entry = p128_case(), _entry(gemm._MODELS[0])
        selected = select(entry,"D",FUSIONS)
        bad = []
        for key,value in (("fusions",list(FUSIONS[::-1])),("precision_sha256","0"*64),
                          ("dense_compute_mode","requestwise"),("attention_mode","requestwise")):
            bad.append((dict(selected,native=dict(selected["native"],**{key:value})),{}))
        for depth in (0,1,3,True):
            bad.append((dict(entry,limits=dict(entry["limits"],prefetch_depth=depth)),{}))
        bad.extend([(dict(entry,native=dict(entry["native"],attention_mode="bucketed_sdpa")),{}),
                    (selected,dict(mode="requestwise")), (selected,dict(fusions=())),
                    (entry,dict(mode="packed_live_rows",fusions=FUSIONS))])
        damaged = deepcopy(selected)
        damaged["limits"]["resident_prefix_layers"] = 1
        bad.append((damaged,{}))
        pin = gemm._digest([{k:v for k,v in entry.items() if k!="checkpoint"},case])
        with patch.dict(gemm._CASES, {("llama","p128"):pin}), \
                patch.object(gemm,"_read_headers",side_effect=AssertionError("unexpected file access")):
            for item,kw in bad:
                with self.subTest(native=item["native"],kw=kw), self.assertRaises(ValueError):
                    gemm.plan_for_case(item,case,role="teacher",**kw)

    def test_serial_copies_reuse_slot_zero_and_reject_rotating_ledger(self):
        doc, plan = _ledger_fixture("teacher-ordinary")
        plan = replace(plan,units=plan.units+(("second",plan.units[0][1]),))
        step = doc["steps"][0]
        ledger = step["transfers"]
        ledger.update(expected_units=2,actual_units=2,commands=2,payload_bytes=512)
        ledger["entries"].append(dict(ledger["entries"][0],unit="second",slot=1))
        step["weight_copies"].append(dict(step["weight_copies"][0],unit="second",slot=1))
        for depth in (0,2):
            for slot in (0,1):
                ledger["entries"][1]["slot"] = step["weight_copies"][1]["slot"] = slot
                p = replace(plan,prefetch_depth=depth)
                if slot == depth//2:
                    self.assertEqual(gemm._transfers(step,p.steps[0],p),("f"*32,1))
                else:
                    with self.assertRaisesRegex(ValueError,"slot"):
                        gemm._transfers(step,p.steps[0],p)
        ledger["entries"][1]["consumers"]["q"] = [[[31,5,7],6]]
        with self.assertRaisesRegex(ValueError,"consumers"):
            gemm._transfers(step,plan.steps[0],plan)

    def test_chunk_dma_cannot_be_replaced_by_projection_tile_submissions(self):
        _,plan = _ledger_fixture("teacher-ordinary")
        events = [dict(name="vocab_embedding_ready", nbytes=288)]
        events += [dict(name="vocab_copy", tile=i, slot=i, start=a, end=b, nbytes=48*(b-a))
                   for i,a,b in ((0,0,4),(0,4,8),(1,8,11))]
        capture._head_copies(plan,plan.steps[0],events)
        for item in (dict(end=10), dict(nbytes=192), dict(slot=0), dict(tile=True)):
            with self.assertRaises(ValueError):
                capture._head_copies(plan,plan.steps[0],[*events[:-1],events[-1]|item])
        with self.assertRaises(ValueError):
            capture._head_copies(plan,plan.steps[0],[events[0],dict(events[1],end=8,nbytes=384),events[3]])


def _routes():
    calls,events=[],[]
    for step in (_fixture(),_fixture(True)):
        tick, ids = step["tick"],step["owners"]
        names = [f"actor-{i}" for i in ids]
        calls.append(dict(phase=step["phase"],tick=tick,owners=names,request_ids=ids,
                          gens=[[i,tick] for i in ids], positions=step["positions"], ids=step["positions"],
                          active=[[name,i,i,tick] for name,i in zip(names,ids,strict=True)]))
        engine = SDPA if tick else PREFILL
        for layer in range(2):
            details = {k:[r for r in step[k] if r["layer"] == layer] for k in (
                "operands","operand_checks","inverse_checks","leaf_events","sdpa_events")}
            binding = [SDPA,engine,"native_decode" if tick else "configured_prefill",False,"cuda_event",
                       engine,engine,step["phase"],3,"bucketed_gather_sdpa",SDPA_OP,2,2,(2,1)]
            events.append(dict(tick=tick, layer=layer, completion_fence_id=f"f-{tick}-{layer}",
                binding=binding,ops=dict(Counter(e["op"] for e in details["leaf_events"])),
                cuda_event_observed=True,event_class="torch.cuda.streams.Event",status="completed",
                engine=engine,dispatcher_backend=engine,dispatcher_selected=engine,request_ids=ids,
                workload="decode" if tick else "full_prefill", fallback=False, unresolved_error=False,
                engine_invoked=True,route_result="engine_returned",execution_path="paged_dispatcher",**details))
    return calls,events


class Physical(TestCase):
    def test_replay_physical_segments_for_reordered_joint_decode(self):
        steps, events, segments = [], [], []
        for decode in (False, True):
            source, step, trace, card = _trace_fixture(True,decode)
            raw = list(trace["linear"])
            tick = step["tick"]
            step.update(mode="packed_live_rows",selected_rows=[],vocab_chunk_mib=4,
                        rotary_checks=[],fusions=[])
            for i,parent in enumerate(trace["linear"]):
                x,w=parent["args"]["Input Dims"][:2]
                events.append(dict(tick=tick,name="dense_gemm",input_shape=x,weight_shape=w))
                launch = dict(parent,cat="cuda_runtime",name="cudaLaunchKernel",ts=parent["ts"]+1,
                              dur=1,args={"correlation":800+i})
                kernel = dict(launch,cat="kernel",name="sm89_bf16_gemm",ts=parent["ts"]+5,
                              args=dict(correlation=800+i,device=0,stream=3))
                raw.extend((launch,kernel))
            events.append(dict(tick=tick,name="vocab_embedding_ready",nbytes=128*sum(step["q_lengths"])))
            segments.append(dict(trace["segment"],dense=kineto.select_dense(dict(traceEvents=raw))))
            steps.append(step)
        pid = source["binding"]["pid"]
        doc = dict(source,pid=pid,mode="packed_live_rows",precision_sha256=POLICY,fusion_names=[],
                   prefetch_depth=2,storage="resident",steps=steps,events=events)
        plan = gemm.synthetic_plan(layers=2,geometry=doc["geometry"],hidden=64,intermediate=128,vocab=16,
            storage="resident",mode=doc["mode"],attention=doc["attention_mode"],
            steps=[(s["phase"],s["owners"],s["q_lengths"],s["q_lengths"]) for s in steps])
        plan=replace(plan,role="teacher",page_size=16,precision_sha256=POLICY,vocab_chunk_mib=4)
        saved = dict(schema=kineto.SCHEMA,segments=segments)
        def replay():
            return kineto.replay_trace(saved,steps,layers=2,pid=pid,card=card,geometry=plan.geometry,
                                       attention_mode=plan.attention)
        rows = replay()
        probes = {(tick,layer):{} for tick in range(2) for layer in range(2)}
        for step,row in zip(steps,rows,strict=True):
            capture.record_attention(step,row,probes)
        self.assertEqual(probes[1,0]["operands"][0]["owner_ids"],[3,29])
        self.assertEqual(capture.verify(doc,saved,rows,plan)["linear_kernels"],4)
        bad = deepcopy(doc)
        bad["steps"][1]["operands"][0]["owner_ids"].reverse()
        with self.assertRaises(ValueError):
            capture.verify(bad,saved,replay(),plan)
        for event in segments[1]["traceEvents"]:
            if event["name"] == kineto.SDPA:
                event["args"]["Input Dims"][3]=[]
                break
        with self.assertRaisesRegex(ValueError,"mask"):
            replay()

    def test_six_role_bucket_route_checks_dispatch_inverse_and_ownership(self):
        def check(calls,events):
            return validate_sdpa_operands(calls,events,2,(4,2,16),attention_mode="bucketed_sdpa",page_size=16)
        calls,events = _routes()
        expected = dict(physical_width=2,physical_widths=[2,1,2,1],operator_calls=4,max_scheduled_requests=3)
        self.assertEqual(check(calls,events),dict(prefill=expected,decode=expected))
        rows = [dict(logical_batch=3, operations=[dict(physical_width=i) for i in (2,1,2,1)])]*2
        self.assertEqual(_physical(rows,calls,attention_mode="bucketed_sdpa"),check(calls,events))
        with self.assertRaises(ValueError):
            _physical(rows,calls)
        with self.assertRaises(ValueError):
            validate_sdpa_operands(calls,events,2,(4,2,16))
        for change in (lambda e:e["binding"].__setitem__(13,[1,2]),
                       lambda e:e["binding"].pop(),lambda e:e["operands"][0]["owners"].reverse(),
                       lambda e:e["inverse_checks"][0]["matches"].pop(),
                       lambda e:e["sdpa_events"][0].update(mask=[]),
                       lambda e:e["leaf_events"][0]["shapes"][0].__setitem__(0,1),
                       lambda e:e["operand_checks"][0]["matches"][0].__setitem__(1,False)):
            calls,events = _routes()
            change(events[2])
            with self.assertRaises(ValueError):
                check(calls,events)

    def test_packed_first_tile_is_cooperative_followed_by_real_aten_tail(self):
        records = [dict(storage="streamed",backend=backend,row_start=0,row_end=5,m=5,k=8,n=n,
                        vocab_start=i,vocab_end=i+n)
                   for i,n,backend in ((0,6,"cooperative"),(6,4,"torch_linear_packed_live_rows"))]
        row = dict(head=records,head_launches=[["cuLaunchCooperativeKernel",5,6,8,"torch.bfloat16"],
                                               ["aten.linear.default",5,4,8,"torch.bfloat16"]])
        def check(r):
            validate_head(r["head"],5,10,packed=True)
            validate_sdpa_head(r,"streamed",[5],[5],10,hidden_size=8,tile_rows=6,packed=True,cooperative=True)
        check(row)
        with self.assertRaises(ValueError):
            validate_head(records,5,10)
        for mutate in (lambda r:r["head"].reverse(),lambda r:r["head"][0].update(backend="torch_linear_packed_live_rows"),
                       lambda r:r["head_launches"].pop(),lambda r:r["head"][1].update(n=6),
                       lambda r:r["head_launches"][0].__setitem__(0,"aten.linear.default")):
            bad = deepcopy(row)
            mutate(bad)
            with self.assertRaises(ValueError):
                check(bad)

    def test_linear_parent_launch_and_kernel_must_match(self):
        def event(cat,name,ts,dur,**args):
            return dict(ph="X",cat=cat,name=name,ts=ts,dur=dur,pid=7,tid=8,args=args)
        marker = event("user_annotation",kineto.STEP+"0",1,100)
        linear = event("cpu_op","aten::linear",5,40,**{"Input Dims":[[1,3,4],[6,4]]})
        launch = event("cuda_runtime","cudaLaunchKernel",10,5,correlation=77)
        kernel = event("kernel","gemm",20,30,correlation=77,device=0,stream=2)
        raw = dict(traceEvents=[marker,linear,launch,kernel])
        segment = dict(traceEvents=[marker],dense=kineto.select_dense(raw))
        def check(seg):
            return kineto.replay_dense(seg,dict(tick=0,fusions=[]),7,
                                       [dict(input_shape=[1,3,4],weight_shape=[6,4])])
        self.assertEqual(check(segment)["linear_kernel_count"],1)
        for alter in (lambda d:d["linear"][0]["args"]["Input Dims"][0].__setitem__(1,4),
                      lambda d:d["launches"].clear(),lambda d:d["kernels"].clear(),
                      lambda d:d["kernels"][0]["args"].update(correlation=3),
                      lambda d:d["kernels"][0].update(name="unrelated_elementwise"),
                      lambda d:d["kernels"][0].update(name="splitk_reduction_gemm"),
                      lambda d:d["kernels"][0].update(dur=120)):
            bad = deepcopy(segment)
            alter(bad["dense"])
            with self.assertRaises(ValueError):
                check(bad)
