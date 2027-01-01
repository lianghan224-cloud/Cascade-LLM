"""Offline input and budget contracts. No model loading or GPU access."""
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tools import practical_long_inputs as gen
from tools.d2_coverage import check_calls, check_contract


class Tokenizer:
    """Reversible test tokenizer with two different paragraph boundary rules."""
    def __init__(self, fused):
        self.parts = {}
        self.lookup = []
        self.regex = re.compile(r" ?\w+|[.?,](?:\n\n)?|." if fused else r"\n\n| ?\w+|[.?,]|.")

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        result = []
        for p in self.regex.findall(text):
            if p not in self.parts:
                self.parts[p] = len(self.lookup)
                self.lookup.append(p)
            result.append(self.parts[p])
        return result

    def decode(self, ids, *, skip_special_tokens, clean_up_tokenization_spaces):
        assert not skip_special_tokens and not clean_up_tokenization_spaces
        return "".join(self.lookup[i] for i in ids)


def freeze_base(parent):
    frozen = parent/"frozen"
    frozen.mkdir()
    pins = []
    for model, kind in gen.MODELS.items():
        checkpoint = parent/model
        checkpoint.mkdir()
        cfg = dict(model_type=kind,max_position_embeddings=4096,num_attention_heads=32,
                   num_key_value_heads=8,hidden_size=4096,vocab_size=8192)
        mapping = {"model.norm.weight":"one.safetensors"}
        shards = {"one.safetensors":"1"*64}
        gen.save(checkpoint/"config.json",cfg)
        gen.save(checkpoint/"model.safetensors.index.json",dict(weight_map=mapping))
        gen.save(checkpoint/"tokenizer.json",dict(model=model))
        for name in ("config.json","model.safetensors.index.json"):
            pins.append(f"{gen.digest(checkpoint/name)}  {model}/{name}")
        pins.append(f"{shards['one.safetensors']}  {model}/one.safetensors")
        identity = gen.fingerprint(dict(weights=gen.fingerprint(dict(weight_map=mapping,shards=shards)),
            config=gen.digest(checkpoint/"config.json"),
            tokenizer=gen.fingerprint({"tokenizer.json":gen.digest(checkpoint/"tokenizer.json")})))
        template = dict(schema="cascade.entry.v1",checkpoint=str(checkpoint),checkpoint_sha256=identity,
                        profile=gen.NEW,limits=dict(gpu_weight_budget_mib=3072),
                        native=dict(sm="sm86",workspace_mib=128))
        for scene in gen.BASE:
            dest = frozen/model/scene
            dest.mkdir(parents=True)
            case = dict(schema="cascade.d2.case.v1",panel="boundary",case_id=scene,
                        requests=[dict(id="a",prompt_ids=[2],forced_ids=[3])],
                        limits=dict(max_active=1,max_batch_requests=1,max_batch_tokens=8,
                                    prefill_chunk_tokens=8,page_count=1,page_size=16,max_context_tokens=16))
            gen.save(dest/"case.json",case)
            for prefix,profile in (("",gen.NEW),("c8-",gen.OLD)):
                entry = dest/(prefix+"entry.json")
                gen.save(entry,dict(template,profile=profile))
                gen.save(dest/(prefix+"contract.json"),dict(schema="cascade.d2.capacity.v1",
                         mode="fixed_chunks",case_sha256=gen.digest(dest/"case.json"),
                         entry_sha256=gen.digest(entry),prefill_peak=1,decode_peak=1))
    (frozen/"weights.sha256").write_text("\n".join(pins))
    (frozen/"tokenizer.sha256").write_text("test inventory")
    gen.save(frozen/"inputs.json",{f.relative_to(frozen).as_posix():gen.digest(f)
                                    for f in frozen.rglob("*") if f.is_file()})
    return frozen,gen.digest(frozen/"inputs.json")


def synthetic_schedule(case):
    chunk = case["limits"]["prefill_chunk_tokens"]
    rows = case["requests"]
    active = [[r["id"],i+1,i+1,0] for i,r in enumerate(rows)]
    calls = []
    for phase,field,stride in (("prefill","prompt_ids",chunk),("decode","forced_ids",1)):
        for offset in range(0,max(len(r[field]) for r in rows),stride):
            subset = [r for r in rows if offset < len(r[field])]
            ids = [r[field][offset:offset+stride] for r in subset]
            starts = [offset+(0 if phase=="prefill" else len(r["prompt_ids"])) for r in subset]
            calls.append(dict(phase=phase,tick=len(calls),owners=[r["id"] for r in subset],active=active,
                              ids=ids,positions=[list(range(p,p+len(x))) for p,x in zip(starts,ids)]))
    return calls


class LongInputsTest(unittest.TestCase):
    def test_complete_paragraphs_and_fresh_evidence(self):
        for fused in (True,False):
            tok = Tokenizer(fused)
            corpus = set()
            for target in (512,1024,2048,193,257):
                ids, forced, source = gen.prompt(tok,target)
                self.assertEqual(len(ids),target)
                self.assertEqual(len(forced),7)
                self.assertEqual(gen.decode(tok,ids),source["prompt_text"])
                self.assertEqual(gen.encode(tok,source["prompt_text"]+source["forced_text"]),ids+forced)
                self.assertTrue(source["forced_text"].strip().startswith(source["expected_answer"]))
                self.assertEqual(source["prompt_ids_sha256"],gen.ids_hash(ids))
                self.assertEqual(source["prompt_sha256"],gen.text_hash(source["prompt_text"]))
                paragraphs = source["prompt_text"].split("\n\n")
                self.assertTrue(corpus.isdisjoint(paragraphs))
                corpus.update(paragraphs)
                self.assertEqual(len(set(paragraphs)),len(paragraphs))
                self.assertEqual([paragraphs[1],paragraphs[-2]],source["evidence"])
                notes = gen.TASKS[target][2].splitlines()
                self.assertEqual(paragraphs[2:-2],[notes[i] for i in source["retained_note_indices"]])

    def test_c8_square_workspace(self):
        # Values checked against f277da2 estimate_ragged_prefill_bound with
        # align_causal_suffix=True for both Prefill and Decode.
        cfg = dict(num_attention_heads=32,num_key_value_heads=8,head_dim=128)
        for context,bound,mib in ((520,204293440,256),(1032,676636992,704),
                                  (2056,2428596544,2368),(265,69428212,128)):
            self.assertEqual(gen.workspace(context,cfg),(bound,mib))
            self.assertGreaterEqual(mib*gen.MIB,bound)

    def test_extended_manifest_entries_coverage_and_d3_inputs(self):
        # d3_observe imports the POSIX resource module only for runtime telemetry.
        with patch.dict(sys.modules,{"resource":object()} if sys.platform=="win32" else {}):
            from tools.d3_capture import workload
        with TemporaryDirectory() as tmp:
            parent = Path(tmp).resolve()
            frozen,pin = freeze_base(parent)
            out = parent/"new"
            with patch.object(gen,"local_tokenizer",side_effect=lambda p:(Tokenizer(p.name=="llama"),{})):
                sha = gen.prepare(frozen,pin,out)
                self.assertEqual(sha,gen.prepare(frozen,pin,parent/"again"))
            self.assertEqual(gen.digest(frozen/"inputs.json"),pin)
            self.assertEqual(gen.digest(out/"inputs.json"),sha)
            files = gen.load(out/"inputs.json")
            self.assertEqual(sum(k.endswith("/case.json") for k in files),18)
            self.assertTrue(gen.load(frozen/"inputs.json").items() <= files.items())
            for key,value in files.items():
                self.assertEqual(value,gen.digest(out/key))
            for model in gen.MODELS:
                for scene,lengths in gen.SCENES.items():
                    dest = out/model/scene
                    case = gen.load(dest/"case.json")
                    rows = gen.case_check(case,8192)
                    self.assertEqual(tuple(len(r["prompt_ids"]) for r in rows),lengths)
                    self.assertEqual(case["case_id"],scene)
                    source = gen.load(dest/"source.json")
                    self.assertEqual(source["purpose"]=="independent_holdout",scene=="fresh")
                    self.assertEqual(source["workload_sha256"],gen.digest(dest/"workload.json"))
                    bench = workload(gen.load(dest/"workload.json"))
                    self.assertEqual(bench,[dict(id=r["id"],input_ids=r["prompt_ids"],max_new_tokens=8)
                                            for r in rows])
                    entry = gen.load(dest/"entry.json")
                    self.assertEqual(gen.load(dest/"c8-entry.json"),dict(entry,profile=gen.OLD))
                    self.assertEqual(entry["native"]["max_context"],max(lengths)+8)
                    lim = case["limits"]
                    self.assertGreaterEqual(lim["page_count"]*16,len(rows)*lim["max_context_tokens"])
                    self.assertEqual(entry["native"]["prefill_batch_tokens"],lim["max_batch_tokens"])
                    self.assertEqual(entry["limits"]["max_batch_size"],len(rows))
                    for prefix in ("","c8-"):
                        contract = gen.load(dest/(prefix+"contract.json"))
                        check_contract(case,contract,gen.digest(dest/"case.json"),
                                       gen.digest(dest/(prefix+"entry.json")))
                        seen = check_calls(case,synthetic_schedule(case),contract,False)
                        self.assertEqual(max(seen["prefill_widths"]),len(rows))
                        self.assertEqual(max(seen["decode_widths"]),len(rows))

    def test_refuse_drift_before_encoding(self):
        with TemporaryDirectory() as tmp:
            parent = Path(tmp).resolve()
            frozen,pin = freeze_base(parent)
            with self.assertRaisesRegex(ValueError,"digest"):
                gen.prepare(frozen,"0"*64,parent/"invalid")
            (parent/"llama"/"tokenizer.json").write_text("{}")
            with self.assertRaisesRegex(ValueError,"tokenizer"):
                gen.prepare(frozen,pin,parent/"other")
            self.assertFalse((parent/"other"/"inputs.json").exists())
            (frozen/"qwen"/"whole"/"case.json").write_text("{}")
            with self.assertRaisesRegex(ValueError,"input drift"):
                gen.prepare(frozen,pin,parent/"third")

    def test_first_layer_replay_has_no_missing_tail_or_duplicate_teacher(self):
        from tools.practical_cpu_replay import case_calls
        owners=[dict(id="a",prompt_ids=[1]*257,forced_ids=[2,3]),
                dict(id="b",prompt_ids=[2]*128,forced_ids=[5])]
        case=dict(limits=dict(page_size=16,prefill_chunk_tokens=128),requests=owners)
        schedule=list(case_calls(case))
        self.assertEqual(schedule[0],("full","prefill",[("a",0,257),("b",0,128)]))
        self.assertEqual(schedule[3],("chunk_256","prefill",[("a",256,257)]))
        self.assertEqual(schedule[-1],("teacher_2","decode",[("a",258,259)]))
        for r in owners:
            indices=[i for _,_,spans in schedule[1:] for k,a,b in spans if k==r["id"] for i in range(a,b)]
            self.assertEqual(indices,list(range(len(r["prompt_ids"])+len(r["forced_ids"]))))
        owners[0]["cancel_tick"]=1
        with self.assertRaisesRegex(ValueError,"non-dynamic"):
            list(case_calls(case))


if __name__ == "__main__":
    unittest.main()
