"""Independent CPU checks on the T07 extension and physical-coverage decisions."""
from copy import deepcopy
from types import SimpleNamespace
from unittest import TestCase

from tools.d2_coverage import SCHEMA, check_calls, check_contract
from tools.t05_attention_proof import _buckets
from tools.t06_gemm_proof import _schedule
from tools.t07_scenes import (_CASES, _IDS, _TEXT, CASES, EXTRA, MODELS, ORIGINAL, ROLES,
                              build, pin, verify_text)
from tools.t07_scene_evidence import cancellation, witness
from tools.t07_selection import select


def panel(scene, model="llama", arm="D"):
    template=dict(profile="native_practical_sdpa",native=dict(sm="sm89"),checkpoint="frozen",
                  limits=dict(prefetch_depth=2))
    one=dict(prompt_ids=list(range(1024)),forced_ids=list(range(1024,1031)))
    two=dict(prompt_ids=list(range(3000,5048)))
    entry,case,source=build(model,scene,template,one,two)
    return select(entry,arm),case,source


def streams(case,role="teacher"):
    data=[]
    rs=case["requests"]
    for i,tick in enumerate(_schedule(case,role)):
        ends=[a+b for a,b in zip(tick.starts,tick.lengths)]
        groups=[[tick.owners[k] for k in g] for g in _buckets(tick.lengths,ends)]
        labels=[rs[k-1]["id"] for k in tick.owners]
        ops=[dict(owner_ids=g,owners=g,verified=True,layer=l,batch_size=len(g),qkv=[[len(g)]])
             for l in range(2) for g in groups]
        data.append(dict(tick=i,phase=tick.phase,owners=list(tick.owners),labels=labels,
                         start_positions=list(tick.starts),q_lengths=list(tick.lengths),operands=ops,
                         ids=[list(x) for x in tick.tokens],
                         positions=[list(range(a,b)) for a,b in zip(tick.starts,ends)]))
    return dict(steps=data,role=role,layers=2)


class Workloads(TestCase):
    def test_complete_roster(self):
        self.assertEqual(len(CASES),30)
        self.assertEqual(len(CASES)*len(ROLES),180)
        self.assertEqual(set(CASES),{(m,s) for m in MODELS for s in (*ORIGINAL,*EXTRA)})
        self.assertEqual(set(_CASES),{(m,s) for m in MODELS for s in EXTRA})
        self.assertEqual(sum(len(panel(s,m)[1]["requests"]) for m in MODELS for s in EXTRA),52)
        self.assertEqual([s for _,s in CASES[:4]],["dynamic","dynamic","mixed1025","mixed1025"])
        self.assertEqual(CASES[-2:],(("llama","blind"),("qwen","blind")))

    def test_original_coverage_contract_applies_to_all_extra_roles(self):
        for m in MODELS:
            for s in EXTRA:
                entry,case,_=panel(s,m)
                peak=case["limits"]["max_batch_requests"]
                policy=dict(schema=SCHEMA,mode="dynamic" if s=="late" else "fixed_chunks",
                            case_sha256="1"*64,entry_sha256="2"*64,prefill_peak=peak,decode_peak=peak)
                check_contract(case,policy,"1"*64,"2"*64)
                for role in ROLES:
                    with self.subTest(model=m,scene=s,role=role):
                        doc=streams(case,role)
                        measured=witness(case,entry,role,doc)
                        serial=role.startswith("serial")
                        calls=[dict(t,owners=t["labels"],active=[[k] for k in t["labels"]]) for t in doc["steps"]]
                        obs=check_calls(case,calls,policy,serial)
                        self.assertEqual(obs["decode_widths"],measured["decode_widths"])

    def test_same_tick_mixed_prefill_and_restoration(self):
        entry,case,_=panel("mixed1025")
        doc=streams(case)
        self.assertEqual(doc["steps"][0]["q_lengths"],[1025,17])
        self.assertEqual(witness(case,entry,"teacher",doc)["physical_decode_widths"],[1])
        doc["steps"][0]["operands"][0]["owner_ids"]=[1]
        with self.assertRaises(ValueError):
            witness(case,entry,"teacher",doc)

    def test_late_arrival_follows_32_real_decode_steps(self):
        entry,case,_=panel("late")
        doc=streams(case)
        got=witness(case,entry,"teacher",doc)
        self.assertEqual(got["prior_decode"],32)
        self.assertEqual(got["joint_decode_ticks"],[36,37,38,39])
        self.assertEqual(got["physical_decode_widths"],[1,2])
        doc["steps"][36]["operands"]=streams(case)["steps"][2]["operands"]
        with self.assertRaises(ValueError):
            witness(case,entry,"teacher",doc)

    def test_physical_coverage_separate_from_scheduling(self):
        for scene in ("wide5","wide7","reorder7"):
            for arm in "ABCD":
                entry,case,_=panel(scene,arm=arm)
                observed=witness(case,entry,"free",streams(case,"free"))
                widths=list(range(1,len(case["requests"])+1))
                self.assertEqual(observed["decode_widths"],widths)
                self.assertEqual(observed["physical_decode_widths"],widths if arm in "CD" else [1])

    def test_wide_reorder_keeps_logical_owners(self):
        entry,case,_=panel("wide7")
        other,reverse,_=panel("reorder7")
        self.assertEqual(case["requests"][::-1],reverse["requests"])
        self.assertEqual(entry,other)
        self.assertNotEqual(pin(entry,case),pin(other,reverse))
        doc=streams(reverse)
        doc["steps"][0]["labels"].reverse()
        with self.assertRaises(ValueError):
            witness(reverse,entry,"teacher",doc)

    def test_independent_text_can_be_reencoded(self):
        inputs=set()
        for model in MODELS:
            entry,case,source=panel("blind",model)
            self.assertEqual(source["purpose"],"independent_holdout")
            mapping={text:ids for texts,both in zip(_TEXT[model],_IDS[model]) for text,ids in zip(texts,both)}
            for row,(text,continuation) in zip(case["requests"],source["texts"]):
                self.assertNotIn(text,inputs)
                inputs.add(text)
                self.assertEqual((row["prompt_ids"],row["forced_ids"]),(mapping[text],mapping[continuation]))
            tokenizer=SimpleNamespace(encode=lambda text,**kw:mapping[text],
                                      decode=lambda ids,**kw:next(k for k,v in mapping.items() if v==ids))
            verify_text(model,tokenizer)
            tokenizer.encode=lambda text,**kw:[9]
            with self.assertRaises(ValueError):
                verify_text(model,tokenizer)
        self.assertEqual(len(inputs),4)


class Cancellation(TestCase):
    def setUp(self):
        old=dict(pool="pool",page_id=0,generation=1,owner_id=1,logical_block=0)
        new=dict(old,generation=2,owner_id=5,logical_block=1)
        self.events=[dict(name="kv_last_read",pages=[old],sequence=19,tick=1),
                     dict(name="kv_release",sequence=20,**old),
                     dict(name="kv_allocate",sequence=21,**new),
                     dict(name="kv_write",pages=[new],sequence=22,tick=2)]
        self.steps=[dict(owners=x) for x in ([1,2,3,4],[5,6,1,2],[3,4,5,6],[2,7])]

    def test_reallocated_page_need_not_go_to_the_joining_owner(self):
        result,=cancellation(self.events,self.steps)
        self.assertEqual(result["new_owner"],5)
        self.assertEqual(result["old_generation"]+1,result["new_generation"])

    def test_stale_generation_missing_write_or_late_cancellation(self):
        for i,k,value in ((1,"sequence",18),(2,"generation",1),(2,"generation",3),
                          (2,"owner_id",1),(3,"tick",1),(3,"sequence",20)):
            events=deepcopy(self.events)
            events[i][k]=value
            with self.subTest(i=i,k=k),self.assertRaises(ValueError):
                cancellation(events,self.steps)
        with self.assertRaises(ValueError):
            cancellation(self.events[:-1],self.steps)
        with self.assertRaises(ValueError):
            cancellation(self.events,self.steps[:-1])
