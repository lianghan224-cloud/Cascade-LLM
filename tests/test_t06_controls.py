"""CPU controls for G4 replay, physical weight consumers and vocabulary rows."""
from copy import deepcopy
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import patch

from tools import l40s_compute as g4, t05_factorial as factorial


def _case():
    limits = dict(max_active=3, max_batch_requests=3, max_batch_tokens=192,
                  prefill_chunk_tokens=64, page_count=64, page_size=16, max_context_tokens=133)
    return dict(schema="cascade.d2.case.v1", case_id="p128", panel="boundary", limits=limits,
                requests=[dict(id=str(n), prompt_ids=[2]*n, forced_ids=[3, 4, 5]) for n in (127,128,129)])


def _comparison_inputs(spec):
    """Only arm loading is simulated. Exercise the actual partial and final scorer."""
    import torch
    scores = {(i,j):torch.arange(16).float() for i in (1,2,3) for j in range(4)}
    result = {}
    for label,(linear,attention) in g4.r6.layout(spec)[0].items():
        requestwise = linear == "requestwise"
        names = g4.r6.variants(spec).get(label, [])
        count = 7 - 2*("qkv" in names) - ("gate_up" in names)
        steps, activity, events = [], {}, []
        for phase in ("prefill","decode"):
            steps.append(dict(phase=phase, owners=[1,2,3], positions=[[0]]*3, submitted=[[2]]*3,
                              q_lengths=[1]*3, selected_rows=[[1,0],[2,0],[3,0]], sequence_lengths=[1]*3,
                              leaf_events=[attention], operands=[attention], aten_linear_shapes=[linear,count],
                              wall_ms=2.,stream_ms=1.,device_activity=dict(h2d=[dict(us=1.)])))
            activity[phase]=dict(h2d_bytes=512,peak_allocated=2048,peak_reserved=4096,operator_calls=1)
            events.extend(dict(name="dense_gemm",phase=phase) for _ in range(count+1))
        doc = dict(identity=dict(native=dict(sm="sm89")), storage="resident", steps=steps, layers=1,
                   gemm=dict(transformer_calls=2*count*(3 if requestwise else 1),head_calls=6 if requestwise else 2),
                   matmul_policy=g4.r6.matmul_policy(True), fusion_names=names, attention=activity, events=events)
        result[label] = doc, scores
    return result


@skipUnless(find_spec("torch"), "CPU torch required")
class Controls(TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_both_families_keep_their_own_budget_through_replay(self):
        for spec in (None,"qkv+gate_up+final_head"):
            with self.subTest(spec=spec), TemporaryDirectory() as temp:
                root = Path(temp)
                arms,_,contract = g4.r6.layout(spec)
                captures = _comparison_inputs(spec)
                budgets = {key:{a:dict(budget=dict(id=key+a)) for a in "ABCD"} for key in g4.MODELS}
                report = dict(status="PASS",schema="cascade.l40s.compute.v1",scope="G4_DIAGNOSTIC_ONLY",
                              scene=g4.SCENE,qualification=False,modes=list(arms),arms=contract,panels={},pid=9,
                              name="NVIDIA L40S",sm="sm89",uuid="GPU-abc",session_id="fixture",
                              policy_sha256="d"*64,card=dict(sm="sm89",gpu_uuid="abc"))
                if spec:
                    report.update(fusion=spec,r6=dict(variants=g4.r6.variants(spec),identity=g4.r6.identities(),
                                  models={key:dict(family=family) for key,family in g4.MODELS.items()}))
                index = {}
                case = _case()
                entry = dict(profile=g4.NEW,native=dict(sm="sm89"),limits=case["limits"])
                for key in g4.MODELS:
                    folder = root/key
                    folder.mkdir()
                    panel = report["panels"][key] = dict(inputs=393,projected_rows=12,runs=dict.fromkeys(arms))
                    for name,data in (("entry",entry),("case",case)):
                        path = folder/(name+".json")
                        g4._save(path,data)
                        panel[name+"_sha256"] = index[f"{key}/p128/{path.name}"] = g4.sha(path)
                    g4._save(folder/"attention-entry.json",factorial.derive(entry))
                    partial = {}
                    for label,arm in captures.items():
                        partial[label] = arm
                        if len(partial)>1:
                            result = factorial.compare(partial,fusion=spec)
                            g4._save(folder/("through-"+label+".json"),result)
                    panel["comparison"] = result
                    g4._save(folder/"comparison.json",result)
                g4._save(root/"inputs.json",index)
                report["suite_sha256"] = g4.sha(root/"inputs.json")
                g4._save(root/"result.json",report)
                seen = []
                def load(folder,mode,panel,family,binding,requests,manifest,*,arm,budget,fusion,trials,**kw):
                    key = folder.name
                    self.assertEqual(family,g4.MODELS[key])
                    self.assertEqual(budget,dict(id=key+("D" if spec else arm)))
                    self.assertEqual(fusion,spec)
                    self.assertEqual(trials,dict(family=family) if spec else None)
                    self.assertEqual((mode,manifest["native"].get("attention_mode","requestwise")),arms[arm])
                    seen.append((key,arm))
                    return captures[arm]
                with patch.object(g4,"_load_arm",load):
                    with self.assertRaisesRegex(ValueError,"budgets"):
                        g4.verify_saved(root,report)
                    self.assertTrue(g4.verify_saved(root,report,comparison=budgets))
                    self.assertEqual(seen,[(k,a) for k in g4.MODELS for a in arms])
                    if spec:
                        captures["1"][0]["gemm"]["transformer_calls"] += 1
                        with self.assertRaisesRegex(ValueError,"physical count"):
                            g4.verify_saved(root,report,comparison=budgets)

    def test_capture_brackets_every_arm_even_on_failed_submission(self):
        # Stop at submission, before any forward or device work.
        from .test_l40s_compute import binding, _expected_plan
        class Halt(Exception):
            pass
        for label,(mode,attention) in [*((None,(m,"requestwise")) for m in g4.MODES),*factorial.ARMS.items()]:
            flags = []
            def submit(*args,**kwargs):
                self.assertEqual(flags,[True])
                raise Halt
            runtime = SimpleNamespace(enable_transfer_capture=flags.append)
            ex = SimpleNamespace(config=SimpleNamespace(hidden_size=4096,vocab_size=16,intermediate_size=8192),
                                 requestwise_linear=mode=="requestwise",vocab_runtime=None,
                                 dense_compute_mode=None if mode=="requestwise" else mode)
            kv = SimpleNamespace(layer_count=1,num_query_heads=32,num_kv_heads=8,head_dim=128,
                                 enable_attention_route_events=lambda _:None,
                                 attention_backend=SimpleNamespace(plan=SimpleNamespace(attention_mode=attention)))
            scheduler = SimpleNamespace(executor=ex,kv_runtime=kv,model_runtime=runtime,submit=submit)
            ident = dict(native=dict(attention_mode=attention),device="cuda:0",production_admitted=False,
                         phase_providers=dict(prefill="gather_sdpa_prefill",decode=g4.NEW))
            with self.subTest(arm=label,mode=mode), patch("tools.d3_operand_proof.attach"), \
                    patch("tools.t05_capture.OperandMonitor"), self.assertRaises(Halt):
                g4._observe(scheduler,ident,_case(),mode,binding(),None,arm=label,
                            expected=_expected_plan(None,None,mode=mode))
            self.assertEqual(flags,[True,False])

    def test_runtime_ledger_replays_logical_consumers_for_both_modes_and_fusion(self):
        from . import test_t06_placement_runtime as tiny
        from tools.t06_gemm_proof import _transfers
        runtime = tiny.MixedDtypeRuntime
        stats = runtime.transfer_stats
        for cls in (tiny.Llama31DecodeExecutor,tiny.Qwen3DecodeExecutor):
            cfg,weights = tiny.model(cls)
            plan = tiny.make_plan(cls,cfg)
            units = [(u.unit_id,[(t.weight_name,t.storage_region,t.host_offset,t.storage_bytes,t.device_offset)
                                  for t in u.tensors]) for u in plan.units]
            for requestwise,names in ((True,()),(False,()),(False,("qkv","gate_up"))):
                ledgers = {}
                def observe(rt):
                    row = stats(rt)
                    if row["last_work_item"]:
                        self.assertEqual(row["owned_transfer_slots_live"],0)
                        self.assertFalse(row["failed_or_quarantined"] or row["capture_errors"])
                        ledgers[row["completed_work_items"]] = json.loads(json.dumps(row["last_work_item"]))
                    return row
                with patch.object(runtime,"transfer_stats",observe):
                    tiny.PlacementExecution()._run(cls,cfg,plan,weights,0,2,names,requestwise=requestwise)
                self.assertEqual(set(ledgers),{1,2})
                p = SimpleNamespace(role="g4",device="cpu",units=units,slots=2,slot_bytes=plan.slot_bytes,
                                    mode="requestwise" if requestwise else "packed_live_rows")
                generations = set()
                for ordinal,phase,owners,lengths,starts in ((1,"prefill",(7,31),(15,17),(0,0)),
                                                            (2,"decode",(31,7),(1,1),(17,15))):
                    tick = SimpleNamespace(phase=phase,owners=owners,lengths=lengths,starts=starts)
                    row = ledgers[ordinal]
                    generations.add(_transfers(dict(transfers=row),tick,p))
                    for field,bad in (("consumers",{}),("commands",2),("events",[]),("slot",2)):
                        changed = deepcopy(row)
                        changed["entries"][0][field] = bad
                        with self.assertRaises(ValueError):
                            _transfers(dict(transfers=changed),tick,p)
                self.assertEqual(len(generations),1)

    def test_embedding_selection_and_head_chunk_boundaries(self):
        import torch
        from layer_streaming.mixed_vocab import head_tile_rows, project_by_request, stage_embedding
        for phase,mib in (("prefill",64),("decode",32)):
            cap = mib << 20
            per_row = 4096*2
            rows = cap//per_row
            for change,expected in ((-1,rows-128),(0,rows),(1,rows)):
                self.assertEqual(head_tile_rows(4096,2,cap+change,128,phase=phase),expected)
        with self.assertRaises(ValueError):
            head_tile_rows(4096,2,128*8192-1,128)
        source = (torch.arange(64*16).reshape(64,16)%7-3).bfloat16()
        buf = torch.full((8,16),float("nan"),dtype=source.dtype)
        ids = torch.tensor([63,0,31,31,2,1])
        selected = stage_embedding(source,ids,buf)
        self.assertEqual(selected.data_ptr(),buf.data_ptr())
        self.assertTrue(torch.equal(selected,source[ids]))
        self.assertTrue(torch.isnan(buf[6:]).all())
        for bad in (ids[:0],ids.int(),ids[None]):
            with self.assertRaises(ValueError):
                stage_embedding(source,bad,buf)
        for rows in (1,2,5,6):
            h = selected[:rows][None]
            before = h.clone()
            geometry = [(1,1)]*rows
            for chunks in (1,2,5,6):
                width = head_tile_rows(16,2,chunks*4*32,4)
                self.assertEqual(width,chunks*4)
                weight = source[:2*width+1]
                ref = project_by_request(h,weight,geometry,"resident",0,len(weight),None)
                for packed in (False,True):
                    events,tiles = [],[]
                    for start in range(0,len(weight),width):
                        w = weight[start:start+width]
                        tiles.append(project_by_request(h,w,geometry,"streamed",start,len(w),
                                                        events.append,packed_rows=packed))
                    self.assertTrue(torch.equal(torch.cat(tiles,dim=2),ref))
                    self.assertTrue(torch.equal(before,h))
                    self.assertEqual([e["n"] for e in events],
                                     [n for n in (width,width,1) for _ in range(1 if packed else rows)])
                    self.assertEqual([e["m"] for e in events],[rows if packed else 1]*len(events))
