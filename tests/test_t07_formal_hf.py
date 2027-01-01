"""CPU tensor tests for direct p128 scoring and full-row fused qualification."""
from contextlib import ExitStack
from copy import deepcopy
from importlib.util import find_spec
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import patch

from tools.t05_factorial import compare_hf
from tools.t06_gemm_proof import _schedule
from tools.t07_formal_hf import Reference, load_reference, score_arm, _context
from tools.practical_device_evidence import digest
from .test_t07_formal import p128_case


def _attach_rows(doc, outputs):
    from tools.practical_cuda_capture import _hash_rows
    for step in doc["steps"]:
        keys = step["selected_rows"]
        step["selected_sha256"] = [_hash_rows(outputs[key][None])[0] for key in keys]
        selected = {i:int(outputs[i,j].argmax()) for i,j in keys}
        step["emitted"] = [(i,selected.get(i)) for i in step["owners"]]


def _sample():
    import torch
    case, teacher, outputs = p128_case(), {}, {}
    doc = dict(vocab_size=16, steps=[])
    for i,r in reversed(list(enumerate(case["requests"],1))):
        ids = r["prompt_ids"] + r["forced_ids"]
        # Distinct values at each row, but the same winner. Argmax alone cannot
        # identify a silent swap between two rows.
        x = torch.arange(16,dtype=torch.float32)[None,:] + torch.arange(len(ids))[:,None]/100 + i
        teacher[r["id"]] = dict(inputs=ids, positions=list(range(len(ids))), logits=x,
                                 tokens=x[-4:].argmax(-1).tolist(), stop="fixed_trajectory")
        for j,row in enumerate(x[-4:]):
            outputs[i,j] = row.clone()
    for t in _schedule(case,"g4"):
        positions = [list(range(s,s+n)) for s,n in zip(t.starts,t.lengths,strict=True)]
        doc["steps"].append(dict(phase=t.phase, owners=list(t.owners), q_lengths=list(t.lengths),
                                 start_positions=list(t.starts), positions=positions,
                                 submitted=list(map(list,t.tokens)), selected_rows=list(t.selected)))
    _attach_rows(doc,outputs)
    return case, teacher, doc, outputs


class Launch(TestCase):
    def test_g2_and_g4_original_p128_receipt_chain(self):
        def save(path,obj):
            path.write_text(json.dumps(obj,allow_nan=False), encoding="utf8")
            return digest(path)
        precision = run_path(str(Path(__file__).resolve().parents[1]/"layer_streaming"/"execution_precision.py"))["contract"]()
        for matrix in ("g2","g4"):
            with self.subTest(matrix=matrix), TemporaryDirectory() as tmp:
                root=Path(tmp)
                stage=root/"head"/"uuid"/"session"
                folder=stage/"llama"/"new"/"p128"
                path=folder/"hf"
                path.mkdir(parents=True)
                (folder/"score").mkdir()
                entry=dict(checkpoint="model",checkpoint_sha256="ckpt",limits={"slots":2},native={"sm":"sm89"})
                panel=dict(case_sha256="case",entry_sha256="entry",checkpoint_sha256="ckpt")
                pin=dict(checkpoint="model",checkpoint_sha256="ckpt",controls=entry["limits"],native=entry["native"],
                         files={"case.json":"case","entry.json":"entry"})
                plan=dict(panels={"llama/p128":pin}, suite_sha256="suite",version=["head","tree"],
                          models={"llama":"model"},precision=precision,wheel={"sha256":"whl"})
                save(stage/"plan.json",plan)
                grant=dict(out=str(root),order=[["llama","p128"]],plan=str(root/"plan.json"),
                           compute_compare=True,plan_sha256=save(root/"plan.json",plan),matrix=matrix)
                same=dict(policy_sha256="policy",sm="sm89",uuid="uuid")
                report=dict(same,session_id="session",suite_sha256="suite",started_ns=100,
                            producer={"wheel":plan["wheel"]},card={"gpu_uuid":"uuid"})
                allocation=dict(same,session_id="session",diagnostic=grant)
                if matrix=="g2":
                    allocation["g5"]={"arm":"D"}
                save(stage/"allocation.json",allocation)
                env=dict(same,version=plan["version"],models=plan["models"],card=report["card"],suite="suite")
                save(stage/"environment.json",env)
                run=dict(allocation=allocation,inputs="suite")
                done=dict(status="PASS",finished_ns=99,hf=str(path),
                          run_sha256=save(folder/"run.json",run),
                          hf_receipt_sha256=save(path/"receipt.json",dict(run_id="independent")),
                          report_sha256=save(folder/"score"/"report.json",dict(passed=True)))
                evidence=dict(passed=True,session_id="session",report_sha256=done["report_sha256"],
                              complete_sha256=save(folder/"complete.json",done),
                              device_sha256=save(folder/"device-review.json",dict(passed=True)))
                summary=dict(scope="DIAGNOSTIC_ONLY",status="COMPLETED",qualification=False,not_run=[],
                             uuid="uuid",session_id="session",plan_sha256=grant["plan_sha256"],order=grant["order"],
                             completed=[dict(model="llama",scene="p128",evidence=evidence)])
                summary_sha=save(stage/"summary.json",summary)
                original=_context(stage,"llama",entry,panel,report)
                self.assertEqual(original[:2],(env,done))
                self.assertEqual(original[2]["summary_sha256"],summary_sha)
                for change in (dict(session_id="other"), dict(policy_sha256="different"),dict(sm="sm90"),
                               dict(card={"gpu_uuid":"other"}),dict(started_ns=89),dict(suite_sha256="other")):
                    with self.subTest(change=change),self.assertRaises(ValueError):
                        _context(stage,"llama",entry,panel,dict(report,**change))
                for name in (root/"plan.json", folder/"run.json", path/"receipt.json",
                             folder/"score"/"report.json",folder/"device-review.json",folder/"complete.json"):
                    original=name.read_bytes()
                    name.write_bytes(original+b" ")
                    with self.subTest(changed=name),self.assertRaises(ValueError):
                        _context(stage,"llama",entry,panel,report)
                    name.write_bytes(original)


@skipUnless(find_spec("torch"),"CPU torch required")
class ShortHF(TestCase):
    def test_reopen_original_receipt_and_tensor_archive(self):
        import torch
        from tools.practical_cuda_capture import _hash_rows
        case, teacher, _, _ = _sample()
        free = deepcopy(teacher)
        for request in case["requests"]:
            r = free[request["id"]]
            r["inputs"] = request["prompt_ids"] + r["tokens"][:-1]
            r["stop"] = "max_new_tokens_eos_disabled"
        observed = {}
        for track, stream in (("teacher",teacher),("free",free)):
            for owner,req in enumerate(case["requests"],1):
                saved = stream[req["id"]]
                observed[track,owner] = dict(inputs=saved["inputs"],tokens=saved["tokens"],
                                             logits=dict(enumerate(_hash_rows(saved["logits"]))))
        card = dict(torch="2.4.1+cu121",gpu_uuid="one")
        packages = dict(transformers="4.51.3",numpy="pkg")
        native = dict(dependencies=dict(packages,torch=card["torch"]),sources={"worker":"src"})
        producer = dict(source={"head":"h","tree":"t"},native=native,python="python",wheel={"sha256":"wheel"})
        report = dict(producer=producer,pid=12,card=card,session_id="session",policy_sha256="policy")
        entry = dict(checkpoint_sha256="checkpoint")
        panel = dict(entry,case_sha256="case",entry_sha256="entry")
        text = json.dumps(dict(num_hidden_layers=1,vocab_size=16))
        ident = dict(producer,checkpoint={"config.json":sha256(text.encode()).hexdigest()},
                     layers=1,checkpoint_config_utf8=text,case=case,entry_manifest_sha256="entry",
                     entry_checkpoint_sha256="checkpoint",case_sha256="case",device=card,dtype="bf16",
                     transformers="4.51.3",session_id="session",policy_sha256="policy")
        raw = dict(arm="hf",run_id="id",identity=ident,
                   data=dict(teacher=teacher,free=free,producer="transformers.independent.cache",
                             reference_execution={"device":"cuda:0"}))
        done = dict(actors={"hf":34},finished_ns=99)
        env = dict(packages=packages,wheel="wheel",version=["h","t"],python="python",
                   models={"llama":{"entry_checkpoint_sha256":"checkpoint"}})
        review = dict(roles={"hf":{"precision":"bf16"}})
        with TemporaryDirectory() as tmp, ExitStack() as stack:
            root = Path(tmp)
            folder = root/"llama"/"new"/"p128"
            path = folder/"hf"
            path.mkdir(parents=True)
            (folder/"hf-device-review.json").write_text(json.dumps(review),encoding="utf8")
            stack.enter_context(patch("tools.t07_formal_hf._context",return_value=(env,done,{})))
            stack.enter_context(patch("tools.t07_formal_hf._stage",return_value=(review,{"hf":observed})))
            stack.enter_context(patch("tools.qualify_generic_decode.source_id",return_value=producer["source"]))
            stack.enter_context(patch("tools.native_d2_identity.native_identity",return_value=deepcopy(native)))
            stack.enter_context(patch("tools.d2_reference_execution.verify_reference"))
            stack.enter_context(patch("tools.d2_reference_execution.verify_hf_implementation"))
            stack.enter_context(patch("tools.practical_score.check_practical_reference"))
            def archive():
                torch.save(raw,path/"raw.pt")
                receipt = dict(scope="REAL_CUDA_DIAGNOSTIC_NOT_PRODUCTION",arm="hf",run_id="id",identity=ident,
                               pid=34,started_ns=3,ended_ns=98,raw_sha256=digest(path/"raw.pt"),
                               device_sha256="device",trace_sha256="trace")
                (path/"receipt.json").write_text(json.dumps(receipt),encoding="utf8")
                done["hf_receipt_sha256"] = digest(path/"receipt.json")
            def read():
                return load_reference(root,"llama",case,entry,panel,report)
            archive()
            ref = read()
            self.assertEqual(ref.receipt["raw_sha256"],digest(path/"raw.pt"))
            self.assertTrue(torch.equal(ref.teacher["b0"]["logits"],teacher["b0"]["logits"]))
            with (path/"raw.pt").open("ab") as f:
                f.write(b"substituted")
            with self.assertRaisesRegex(ValueError,"changed raw"):
                read()
            ident["entry_manifest_sha256"] = "different"
            archive()
            with self.assertRaisesRegex(ValueError,"unmatched"):
                read()
            ident["entry_manifest_sha256"] = "entry"
            teacher["b1"]["logits"][-1,0] += 0.5
            archive()
            with self.assertRaisesRegex(ValueError,"worker observations"):
                read()

    def test_absolute_positions_and_two_independent_gates(self):
        case, teacher, doc, outputs = _sample()
        result = compare_hf(case,teacher,doc,outputs)
        self.assertIs(result["passed"],True)
        self.assertEqual([result["phases"][p]["rows"] for p in ("prefill","decode")],[3,9])
        self.assertEqual([(v["request_id"],v["output_index"],v["position"]) for v in result["rows"]],
                         [(f"b{i}",j,126+i+j) for indexes in ((0,), (1,2,3))
                          for i in range(3) for j in indexes])
        self.assertTrue(all(v["bitwise"] for v in result["rows"]))
        for j,phase in ((0,"prefill"), (2,"decode")):
            different = deepcopy(outputs)
            different[1,j][0] = 1000
            _attach_rows(doc,different)
            result = compare_hf(case,teacher,doc,different)
            self.assertIs(result["passed"],False)
            self.assertEqual([p for p,v in result["phases"].items() if not v["practical_pass"]],[phase])

    def test_nonfinite_gaps_relabeling_and_same_argmax_swaps(self):
        for change in ("hf_nan","nan","inf","truncated","dtype","swapped","extra","missing",
                       "owner","offset","submitted","positions","hash","selected","token","phase",
                       "hf_owner","hf_position","hf_input","hf_token","hf_stop"):
            case, teacher, doc, outputs = _sample()
            last, ref = doc["steps"][-1], teacher["b1"]
            if change=="hf_nan": ref["logits"][0,0] = float("nan")
            elif change in ("nan","inf"): outputs[3,2][0] = float(change)
            elif change=="truncated": outputs[2,1] = outputs[2,1][:-1]
            elif change=="dtype": outputs[1,1] = outputs[1,1].double()
            elif change=="swapped": outputs[1,1],outputs[3,3] = outputs[3,3],outputs[1,1]
            elif change=="extra": outputs[1,4] = outputs[1,1]
            elif change=="missing": outputs.pop((1,2))
            elif change=="owner": last["owners"][0] = 4
            elif change=="offset": last["start_positions"][0] -= 1
            elif change=="submitted": last["submitted"][0][0] += 1
            elif change=="positions": last["positions"][0][0] += 1
            elif change=="hash": last["selected_sha256"][0] = "0"*64
            elif change=="selected": last["selected_rows"][0] = (1,5)
            elif change=="token": last["emitted"][0] = (1,0)
            elif change=="phase": last["phase"] = "prefill"
            elif change=="hf_owner": teacher["b1"],teacher["b2"] = teacher["b2"],teacher["b1"]
            elif change=="hf_position": ref["positions"][-1] -= 1
            elif change=="hf_input": ref["inputs"][0] += 1
            elif change=="hf_token": ref["tokens"][-1] = 0
            elif change=="hf_stop": ref["stop"] = "max_new_tokens_eos_disabled"
            with self.subTest(change=change), self.assertRaises(ValueError):
                compare_hf(case,teacher,doc,outputs)

    def test_same_card_independent_process_and_precision(self):
        case, teacher, doc, outputs = _sample()
        report = dict(card=dict(gpu_uuid="gpu-one"),producer={"tree":"t"},pid=188,uuid="gpu-one")
        identity = dict(policy_sha256="p", device=report["card"])
        receipt = dict(precision="fp",vocab_size=16,session_id="s",pid=55,checkpoint_sha256="c")
        ref = Reference(identity,receipt,teacher)
        entry = dict(limits={"prefetch_depth":2})
        doc.update(card=report["card"], producer=report["producer"], logits_sha256="a"*64,
                   identity=dict(dtype="torch.bfloat16",configured_limits=entry["limits"],checkpoint_sha256="c"),
                   binding=dict(pid=188,session_id="s",policy_sha256="p",uuid="gpu-one"))
        def run(d):
            return score_arm(ref, report, case, entry, "D", d, outputs)
        with patch("layer_streaming.execution_precision.verify_observations",return_value="fp") as precision, \
                patch("tools.practical_score.check_planned_arguments"), patch("tools.practical_score.check_weights"):
            self.assertTrue(run(doc)["passed"])
            for k,v in (("binding",dict(pid=55)),("binding",dict(session_id="changed")),
                        ("binding",dict(uuid="gpu-two")),("card",dict(gpu_uuid="gpu-two")),
                        ("identity",dict(dtype="torch.float16")),("identity",dict(checkpoint_sha256="d")),
                        ("producer",dict(tree="other"))):
                with self.subTest(key=k,value=v), self.assertRaises(ValueError):
                    run(dict(doc,**{k:doc[k]|v}))
            precision.return_value = "different"
            with self.assertRaises(ValueError):
                run(doc)

    def test_full_fused_head_is_bound_once_then_gathered(self):
        import torch
        from layer_streaming.dense_fusion import fusion_scope
        from tools.release_d2_capture import ActualCapture
        calls = []
        def begin(input_ids,position_ids=None,output_positions=None):
            calls.append(("begin",output_positions,e.return_full_logits))
            return SimpleNamespace(output_positions=output_positions)
        def finish(state):
            calls.append(("finish",state.output_positions,e.return_full_logits))
            state.logits = torch.arange(96,dtype=torch.float32).view(1,6,16)
            e.logits_observer(state.logits)
            return state
        e = SimpleNamespace(begin=begin,finish=finish,return_full_logits=False,config=SimpleNamespace(vocab_size=16),
                            top_k=1,logits_observer=None)
        scheduler = SimpleNamespace(executor=e,model_runtime=object(),_hybrid=None)
        cap = ActualCapture(scheduler,[],cuda=False)
        cap.current = dict(ids=[[1,2,3],[4,5],[6]],output_indices=[0,2])
        with fusion_scope(("final_head",)), ExitStack() as stack:
            cap.attach(stack)
            with self.assertRaises(ValueError):
                e.begin(None,output_positions=(2,4))
            state = e.finish(e.begin(None,output_positions=(2,5)))
            self.assertEqual(calls,[("begin",None,True),("finish",None,True)])
            self.assertEqual(cap.raw.shape,(1,6,16))
            self.assertTrue(torch.equal(state.logits,cap.raw[:,[2,5]]))
            self.assertEqual(state.topk_indices.tolist(),[[[15],[15]]])
        self.assertFalse(e.return_full_logits)
        self.assertIs(e.begin,begin)
        self.assertIs(e.finish,finish)
