"""Offline G4 contracts and rejection checks. No physical device evidence."""
from contextlib import redirect_stdout
from importlib.util import find_spec
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from unittest import TestCase, skipUnless
from unittest.mock import patch

from tools import l40s_compute as g4


def binding():
    return dict(name="NVIDIA L40S", mode="rental", sm="sm89", session_id="e"*32,
                uuid="GPU-fixture", policy_sha256="c"*64,
                authorization=dict(expires_at=int(time.time())+300), diagnostic=dict(compute_compare=True))


def _expected_plan(entry, case, *, mode, **kw):
    from tools.t06_gemm_proof import synthetic_plan
    lengths=([64]*3,[63,64,64],[1],[1]*3,[1]*3,[1]*3)
    return synthetic_plan(layers=1,geometry=[32,8,128],hidden=4096,intermediate=8192,
        vocab=16,mode=mode,storage="resident",device="cuda:0",
        steps=[("prefill" if i<3 else "decode", [3] if i==2 else [1,2,3],q,
                [[0]*3,[1,1,0],[1]][i] if i<3 else [1]*3) for i,q in enumerate(lengths)])


def _fixture_arm(folder, family, mode, report, entry, requests):
    """One simulated layer. Only the tiny logit tensors use actual CPU storage."""
    import torch
    identity = dict(device="cuda:0", model_type=family, profile=g4.NEW, production_admitted=False,
                    phase_providers=dict(prefill="gather_sdpa_prefill", decode=g4.NEW),
                    native=entry["native"], configured_limits=entry["limits"], checkpoint_sha256="c"*64)
    doc = dict(device="cuda:0", mode=mode, identity=identity, geometry=[32, 8, 128], layers=1,
               hidden_size=4096, vocab_size=16, storage="resident", gemm_schema="cascade.dense.linear.v1",
               binding={k:report[k] for k in (*g4.BOUND, "pid")}, steps=[], events=[], routes=[])
    outputs = {}
    cursor = [0]*3
    for tick, q in enumerate(([64]*3, [63,64,64], [1], [1]*3, [1]*3, [1]*3)):
        # The final 129-token owner has an extra chunk before Decode.
        ids = [3] if tick == 2 else [1, 2, 3]
        phase = "prefill" if tick < 3 else "decode"
        op = g4.NEW if phase == "decode" else "gather_sdpa_prefill"
        doc["routes"].append(dict(status="completed", fallback=False, engine=op, dispatcher_selected=op,
            dispatcher_backend=op, unresolved_error=False, engine_invoked=True, completion_fence_id=str(tick),
            request_ids=ids, layer=0, execution_path="paged_dispatcher", route_result="engine_returned"))
        step = dict(phase=phase, tick=tick, owners=ids, request_ids=ids, input_lengths=q, q_lengths=q,
                    positions=[], submitted=[], sequence_lengths=[], selected_rows=[], emitted=[], tensors=[],
                    operands=[], leaf_events=[], thread=1, started_ns=1, ended_ns=1000001, wall_ms=1., stream_ms=.1,
                    aten_linear_shapes=[])
        doc["steps"].append(step)
        for rid, length in zip(ids, q, strict=True):
            r = requests[rid-1]
            start = cursor[rid-1]
            stop = cursor[rid-1] = start+length
            index = stop-len(r["prompt_ids"])
            step["positions"].append(list(range(start, stop)))
            step["submitted"].append((r["prompt_ids"]+r["forced_ids"])[start:stop])
            step["sequence_lengths"].append(stop)
            step["emitted"].append([rid, 15 if index >= 0 else None])
            if index >= 0:
                outputs[rid, index] = torch.arange(16).float()
                step["selected_rows"].append([rid, index])
                step["tensors"].append(dict(name="logits", owner=rid, shape=[1, 16]))
            shapes = [[1, 32, length, 128], [1, 32, stop, 128], [1, 32, stop, 128]]
            step["operands"].append(dict(layer=0, owners=[rid], leaf="gather", qkv=shapes))
            step["leaf_events"].append(dict(layer=0, op="aten::_scaled_dot_product_attention_math",
                                            shapes=shapes, sdpa_input=shapes))
        for name, n, k in (("q_proj",4096,4096), ("k_proj",1024,4096), ("v_proj",1024,4096),
                           ("o_proj",4096,4096), ("gate_proj",8192,4096), ("up_proj",8192,4096),
                           ("down_proj",4096,8192), ("lm_head",16,4096)):
            head = name == "lm_head"
            rows = [(r,1) for r, _ in step["selected_rows"]] if head else list(zip(ids, q))
            for group in ([rows] if mode == "packed_live_rows" and rows else [[r] for r in rows]):
                owners, lengths = zip(*group)
                m = sum(lengths)
                prefix = [m] if head else [1, m]
                step["aten_linear_shapes"].append([[*prefix, k],[n,k]])
                doc["events"].append(dict(tick=tick, host_ns=2, phase=phase, thread=1, name="dense_gemm",
                    layer=None if head else 0, operation=name, mode=mode, logical_width=len(ids), owner_ids=owners,
                    rows_per_owner=lengths, b=None if head else 1, t=None if head else m, m=m, n=n, k=k,
                    input_shape=[*prefix,k], weight_shape=[n,k], output_shape=[*prefix,n], device="cuda:0",
                    dtype="torch.bfloat16", storage="resident" if head else None, vocab_start=0 if head else None))
        step["aten_linear_calls"] = len(step["aten_linear_shapes"])
    from tools.t06_gemm_proof import plan_receipt
    plan=_expected_plan(entry,None,mode=mode)
    doc["gemm_plan"]=plan_receipt(plan)
    doc["gemm"] = g4.validate_gemm_shapes(doc,plan=plan)
    raw = folder/(mode+".pt")
    torch.save(dict(binding=g4.binding_tag(doc), logits=outputs), raw)
    doc["logits_sha256"] = g4.sha(raw)
    g4._save(folder/(mode+".json"), doc)
    run = dict(capture_sha256=g4.sha(folder/(mode+".json")), logits_sha256=g4.sha(raw), gemm=doc["gemm"],
               storage="resident", sdpa_leaf_calls=16, work_ms={"prefill":3., "decode":3.}, actor_wall_ms=9.)
    return run, (doc, outputs)


class ComputeContracts(TestCase):
    @skipUnless(find_spec("torch"), "optional CPU archive replay")
    def test_replay_tiny_archive_and_reject_substituted_pt_and_empty_comparison(self):
        from tools import qualify_generic_decode
        profiles = {v:(v,1,32,8,16) for v in g4.MODELS.values()}
        with TemporaryDirectory() as temp, patch.object(qualify_generic_decode, "PROFILES", profiles), \
                patch("tools.t06_gemm_proof.plan_for_case",_expected_plan):
            root = Path(temp)
            report = dict(status="PASS", schema="cascade.l40s.compute.v1", scope="G4_DIAGNOSTIC_ONLY",
                          scene=g4.SCENE, qualification=False, modes=list(g4.MODES), panels={}, pid=9,
                          name="NVIDIA L40S", sm="sm89", uuid="GPU-abc", session_id="fixture",
                          policy_sha256="d"*64, card=dict(sm="sm89", gpu_uuid="abc"))
            files = {}
            for key, family in g4.MODELS.items():
                folder = root/key
                folder.mkdir()
                reqs = [dict(id=str(n), prompt_ids=[2]*n, forced_ids=[3, 4, 5]) for n in (127,128,129)]
                limits = dict(max_active=3, max_batch_requests=3, max_batch_tokens=192,
                              prefill_chunk_tokens=64, page_count=64, page_size=16, max_context_tokens=133)
                entry = dict(profile=g4.NEW, native=dict(sm="sm89"), limits=limits, checkpoint_sha256="c"*64)
                g4._save(folder/"entry.json", entry)
                g4._save(folder/"case.json", dict(schema="cascade.d2.case.v1", case_id="p128",
                                                panel="boundary", limits=limits, requests=reqs))
                panel = report["panels"][key] = dict(inputs=393, projected_rows=12, runs={}, checkpoint_sha256="c"*64)
                for name in ("case", "entry"):
                    panel[name+"_sha256"] = files[key+"/p128/"+name+".json"] = g4.sha(folder/(name+".json"))
                arms = []
                for mode in g4.MODES:
                    panel["runs"][mode], arm = _fixture_arm(folder, family, mode, report, entry, reqs)
                    arms.append(arm)
                panel["comparison"] = g4._pair(*arms)
                g4._save(folder/"comparison.json", panel["comparison"])
            g4._save(root/"inputs.json", files)
            report["suite_sha256"] = g4.sha(root/"inputs.json")
            g4._save(root/"result.json", report)
            self.assertTrue(g4.verify_saved(root, report))
            saved = panel["comparison"]
            panel["comparison"] = None
            g4._save(root/"result.json", report)
            g4._save(folder/"comparison.json", None)
            with self.assertRaises(ValueError):
                g4.verify_saved(root, report)
            panel["comparison"] = saved
            g4._save(folder/"comparison.json", saved)
            raw = folder/"packed_live_rows.pt"
            raw.write_bytes((folder/"requestwise.pt").read_bytes())
            log = folder/"packed_live_rows.json"
            run = panel["runs"]["packed_live_rows"]
            run["logits_sha256"] = g4.sha(raw)
            g4._save(log, dict(g4.read(log), logits_sha256=g4.sha(raw)))
            run["capture_sha256"] = g4.sha(log)
            g4._save(root/"result.json", report)
            with self.assertRaisesRegex(ValueError, "do not belong"):
                g4.verify_saved(root, report)

    def test_opt_in_and_unchanged_live_rental(self):
        original = binding()
        for change in (dict(mode="direct"), dict(sm="sm86"), dict(name="NVIDIA L40"),
                       dict(authorization={"expires_at": 0}), dict(diagnostic=None),
                       dict(diagnostic={}), dict(diagnostic={"compute_compare": 1})):
            with self.subTest(change=change), patch.object(g4, "active", return_value=original | change), \
                    self.assertRaises(ValueError):
                g4._lease()
        with patch.object(g4, "active", return_value=original):
            self.assertEqual(g4._lease(), original)
            with self.assertRaisesRegex(ValueError, "changed"):
                g4._lease(dict(original, session_id="d"*32))

    def test_plan_only_and_bad_digest_do_not_authorize_or_probe(self):
        with TemporaryDirectory() as temp, patch.object(g4, "active", side_effect=AssertionError("lease")), \
                patch.object(g4, "visible_identity", side_effect=AssertionError("driver")):
            root = Path(temp)
            args = ["--inputs", temp, "--sha256", "0"*64, "--plan-only"]
            with self.assertRaisesRegex(ValueError, "suite digest"):
                g4.main(args)
            for model in g4.MODELS:
                folder = root/model/g4.SCENE
                folder.mkdir(parents=True)
                limits = dict(max_active=3, max_batch_requests=3, max_batch_tokens=192,
                              prefill_chunk_tokens=64, page_count=64, page_size=16, max_context_tokens=133)
                g4._save(folder/"case.json", dict(schema="cascade.d2.case.v1", case_id="p128",
                    panel="boundary", limits=limits, requests=[
                        dict(id=str(n), prompt_ids=[2]*n, forced_ids=[3, 4, 5]) for n in (127, 128, 129)]))
                g4._save(folder/"entry.json", dict(profile=g4.NEW, limits=limits,
                    native=dict(sm="sm89", prefill_batch_tokens=192), checkpoint_sha256="b"*64))
            with patch.object(g4, "verify") as check, redirect_stdout(StringIO()) as buf:
                g4.main(args)
            check.assert_called_once_with(root, "0"*64)
            data = json.loads(buf.getvalue())
            self.assertEqual(data["status"], "PLAN_ONLY")
            self.assertFalse(data["qualification"])
            self.assertEqual(data["modes"], ["requestwise", "packed_live_rows"])
            self.assertEqual([p["projected_rows"] for p in data["panels"].values()], [12, 12])

    def test_failure_never_publishes_pass_and_cannot_overwrite(self):
        with TemporaryDirectory() as temp, patch.object(g4, "active", return_value=binding()), \
                patch.object(g4, "plan", return_value=dict(qualification=False)), \
                patch.object(g4, "_run", side_effect=ValueError("operator drift")) as run:
            path = Path(temp)/"g4"
            args = ["--inputs", str(Path(temp)/"inputs"), "--sha256", "a"*64, "--out", str(path)]
            with self.assertRaisesRegex(ValueError, "operator drift"):
                g4.main(args)
            self.assertFalse((path/"result.json").exists())
            fail = g4.read(path/"failure.json")
            self.assertEqual(fail["status"], "FAIL")
            self.assertFalse(fail["qualification"])
            with self.assertRaises(FileExistsError):
                g4.main(args)
            run.assert_called_once()

    def test_route_coverage_is_per_layer_with_unique_fences(self):
        step = dict(owners=[1, 2], phase="decode")
        events = [dict(status="completed", fallback=False, unresolved_error=False, engine_invoked=True,
                       execution_path="paged_dispatcher", route_result="engine_returned",
                       engine=g4.NEW, dispatcher_backend=g4.NEW, dispatcher_selected=g4.NEW, layer=i,
                       request_ids=[1, 2], completion_fence_id=str(i)) for i in range(2)]
        g4._routes([step], events, 2)
        for change in (dict(fallback=True), dict(layer=0), dict(completion_fence_id="0"), dict(route_result="raised"),
                       dict(request_ids=[2, 1]), dict(status="submitted"), dict(engine="other")):
            with self.subTest(change=change), self.assertRaises(ValueError):
                g4._routes([step], [events[0], events[1] | change], 2)
        with self.assertRaises(ValueError):
            g4._routes([step], events[:1], 2)

    def test_no_saved_pass_from_empty_captures_or_null_comparison(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            g4._save(root/"inputs.json", {})
            r = dict(status="PASS", schema="cascade.l40s.compute.v1", scope="G4_DIAGNOSTIC_ONLY",
                     qualification=False, scene=g4.SCENE, modes=list(g4.MODES), uuid="GPU-abc", name="NVIDIA L40S",
                     sm="sm89", card=dict(sm="sm89", gpu_uuid="abc"), suite_sha256=g4.sha(root/"inputs.json"),
                     session_id="fixture", policy_sha256="a"*64, pid=4,
                     panels={k:dict(runs={}, inputs=393, projected_rows=12, comparison=None) for k in g4.MODELS})
            g4._save(root/"result.json", r)
            with self.assertRaises(ValueError):
                g4.verify_saved(root, r)

    @skipUnless(find_spec("torch"), "optional CPU tensor comparison")
    def test_full_vocab_fork_is_counted_and_missing_rows_refused(self):
        import torch
        x = {(i, j):torch.arange(16).float() for i in range(1, 4) for j in range(4)}
        y = {k:v.clone() for k, v in x.items()}
        step = dict(phase="decode", owners=[1, 2, 3], q_lengths=[1]*3,
                    sequence_lengths=[128, 129, 130], selected_rows=list(x), operands=[], leaf_events=[])
        left, right = [dict(identity={"example":1}, mode=mode, steps=[step], storage="streamed",
                            gemm=dict(transformer_calls=7*n, head_calls=n))
                       for mode, n in zip(g4.MODES, (3, 1))]
        y[3, 2][3] = 51
        result = g4._pair((left, x), (right, y))
        self.assertFalse(result["passed"])
        self.assertEqual(result["phases"]["decode"]["rows"], 9)
        self.assertEqual(result["top1_differences"][0]["request_id"], 3)
        del y[3, 3]
        with self.assertRaises(ValueError):
            g4._pair((left, x), (right, y))
