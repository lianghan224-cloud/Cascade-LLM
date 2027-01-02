"""A new checkpoint vocabulary of opaque keys; shared planner/loader/executor, CPU only."""
from dataclasses import replace
from pathlib import Path
import json,tempfile,unittest
from unittest.mock import patch
import torch
from safetensors.torch import save_file
from transformers import LlamaConfig
from layer_streaming.adapter import (LlamaModelAdapter,ExecutionPolicy,PlacementMode,
                                     register_model_adapter,unregister_model_adapter,adapter_for_config)
from layer_streaming.dense_weight_layout import conventional_bindings
from layer_streaming.execution_plan import ExecutionPlan,build_execution_plan
from layer_streaming.model_contracts import StandardAttentionLayer
from layer_streaming.model_inspection import weight_bindings
from layer_streaming.model_registry import resolve_model
from layer_streaming.llama31 import Llama31DecodeExecutor
from layer_streaming.multi_dtype_store import MultiDtypeWeightStore
from tests.test_plan import tiny_config

NAME="opaque_dense_binding_fixture"

class Opaque(LlamaModelAdapter):
    """Fixture adapter alone owns the bijection; runtime never parses obj_XXXX."""
    def build_geometry(self,c):
        if c["model_type"]!=NAME:raise ValueError("wrong adapter")
        return replace(super().build_geometry(dict(c,model_type="llama")),model_type=NAME)

    def _catalog(self,c,policy):
        g=self.build_geometry(c)
        logical=super().enumerate_weights(c,policy=policy)
        physical={w.key:f"obj_{len(logical)-i:04d}" for i,w in enumerate(logical)}
        return g,logical,physical

    def enumerate_weights(self,c,index=None,policy=None):
        _,w,keys=self._catalog(c,policy)
        return tuple(replace(v,name=keys[v.key],alias_of=keys[v.alias_of] if v.alias_of else None) for v in w)

    def dense_weight_bindings(self,c,policy,geometry,specs,layers):
        g,w,keys=self._catalog(c,policy)
        for b in conventional_bindings(g,w,layers):
            yield replace(b,source=keys[b.source],alias_of=keys[b.alias_of] if b.alias_of else None)


class TypedDenseWeightsTest(unittest.TestCase):
    def setUp(self):
        register_model_adapter(NAME,Opaque,layer_semantics=StandardAttentionLayer("dense","none"))
        self.addCleanup(unregister_model_adapter,NAME)
        self.c=tiny_config(model_type=NAME,num_hidden_layers=2,tie_word_embeddings=True)
        self.policy=ExecutionPolicy(embedding_mode=PlacementMode.RESIDENT,lm_head_mode=PlacementMode.RESIDENT)

    def test_opaque_physical_checkpoint_load_and_common_executor(self):
        c=self.c;p=self.policy
        ref=LlamaModelAdapter().build_execution_plan(dict(c,model_type="llama"),p)
        mapped=adapter_for_config(c).build_execution_plan(c,p)
        data=mapped.as_dict()
        self.assertEqual(2,data["schema_version"])
        self.assertLessEqual(set(v[:4] for v in data["source_names"].values()),{"obj_"})
        self.assertTrue(all(not w.source.startswith("model.") for w in weight_bindings(resolve_model(c),p)))
        roundtrip=ExecutionPlan.from_dict(json.loads(json.dumps(data)))
        self.assertEqual(roundtrip.as_dict(),data)
        self.assertEqual(tuple(u.as_dict() for u in ref.units),tuple(u.as_dict() for u in mapped.units))
        gen=torch.Generator().manual_seed(431)
        original={k:(torch.ones(w.logical_shape).bfloat16() if w.role=="norm" else
                    (.15*torch.randn(w.logical_shape,generator=gen)).bfloat16()) for k,w in ref.weights.items() if not w.alias_of}
        with tempfile.TemporaryDirectory() as location:
            path=Path(location)
            (path/"config.json").write_text(json.dumps(c))
            save_file({mapped.source_name(k):v for k,v in original.items()},str(path/"model.safetensors"))
            # Only allocator substitute: pageable CPU instead of pinned GPU transfer buffers.
            empty=torch.empty
            def pageable(*a,**kw):kw.pop("pin_memory",None);return empty(*a,**kw)
            with patch("torch.empty",side_effect=pageable):store=MultiDtypeWeightStore(roundtrip,"full_pinned")
            try:
                manifest=store.load_checkpoint(path);self.assertEqual(set(manifest.tensors),set(mapped.source_names.values())-{mapped.source_name("lm_head.weight")})
                for k,v in original.items(): self.assertTrue(torch.equal(store.view(k),v))
                self.assertEqual(store.view("lm_head.weight").data_ptr(),store.view("model.embed_tokens.weight").data_ptr())
                def execute(plan,load):
                    class Resident(dict):device=torch.device("cpu")
                    resident=Resident({k:load(k) for k in plan.weights if k in plan.aliases or k in {r.weight_name for r in plan.resident}})
                    cfg=LlamaConfig(**dict(c,model_type="llama"))
                    ex=Llama31DecodeExecutor(cfg,resident,max_cache_length=12,top_k=10,return_full_logits=True,
                                             allow_kv_reference=True,kv_dtype=torch.bfloat16)
                    logits=[]
                    with torch.inference_mode():
                        for row in ([2,5,8],[11]):
                            state=ex.begin(torch.tensor([row]))
                            for unit in plan.units:
                                state=ex(unit,{t.weight_name:load(t.weight_name) for t in unit.tensors},state)
                            logits.append(ex.finish(state).logits.clone())
                    ex.close()
                    return logits
                gold=execute(ref,lambda k:original[ref.aliases.get(k,k)])
                actual=execute(roundtrip,store.view)
                self.assertEqual(tuple(t.shape[1] for t in actual),(3,1))
                for x,y in zip(actual,gold):
                    self.assertTrue(torch.isfinite(x).all())
                    self.assertTrue(torch.equal(x,y))
                    self.assertTrue(torch.equal(x.topk(10).indices,y.topk(10).indices))
                def packed(plan,load):
                    from layer_streaming.batch_scheduler import ContinuousBatchScheduler
                    from layer_streaming.chat import SamplingConfig
                    from layer_streaming.kv import PagedKVRuntime
                    cfg=LlamaConfig(**dict(c,model_type="llama"))
                    rows=[];run_units=[]
                    class Resident(dict):device=torch.device("cpu")
                    weights=Resident({k:load(k) for k in plan.weights})
                    class CPURuntime:
                        device=torch.device("cpu")
                        def run(self,executor,state):
                            owners=tuple(s.request_id for s in executor.kv_cache.states)
                            run_units.append((owners,tuple(u.unit_id for u in plan.units)))
                            for u in plan.units:state=executor(u,{t.weight_name:weights[t.weight_name] for t in u.tensors},state)
                            return state
                    with PagedKVRuntime(layer_count=2,num_query_heads=4,num_kv_heads=2,head_dim=16,page_count=24,
                                        page_size=16,dtype=torch.bfloat16,device="cpu",allow_reference=True) as kv,torch.inference_mode():
                        ex=Llama31DecodeExecutor(cfg,weights,kv_cache=kv,top_k=10)
                        sc=ContinuousBatchScheduler(kv,ex,CPURuntime(),max_active=3,max_batch_size=3,prefill_chunk_tokens=4)
                        sampling=SamplingConfig(top_k=1,max_new_tokens=4,temperature=0)
                        sc.submit(5,(2,5),sampling);sc.submit(8,(11,),sampling)
                        rows.append(sc.step());sc.submit(12,(3,8,9),sampling)
                        while sc.active or sc.queued: rows.append(sc.step())
                        sc.close();self.assertEqual(kv.page_pool.allocated_pages,0)
                    return rows,run_units
                expected=packed(ref,lambda k:original[ref.aliases.get(k,k)])
                observed=packed(roundtrip,store.view)
                self.assertEqual(observed,expected)
                self.assertEqual([len(rows) for rows,_ in observed[1]][:2],[2,3])
            finally: store.close()

    def test_incomplete_or_inconsistent_semantics_rejected(self):
        a=Opaque();c=self.c;p=self.policy
        g=a.build_geometry(c);ws=a.enumerate_weights(c,policy=p);layers=resolve_model(c).layers
        decl=tuple(a.dense_weight_bindings(c,p,g,ws,layers)); idx=next(i for i,b in enumerate(decl) if b.role=="mlp_gate")
        x=decl[idx]
        for bad in (replace(x,source=decl[0].source),replace(x,target="invented"),replace(x,layer=99),
                    replace(x,role="mlp_up"),replace(x,axis_order=(1,0)),replace(x,axis_order=(False,True)),
                    replace(x,expert=1),replace(x,source_slice=((0,1),)),replace(x,shape=(1,1)),
                    replace(x,dtype="float32"),replace(x,alias_of=decl[0].source)):
            with self.subTest(bad=bad),self.assertRaises(ValueError):
                build_execution_plan(g,ws,p,bindings=decl[:idx]+(bad,)+decl[idx+1:],layers=layers)
        for bad in (decl[:-1],(*decl,decl[0])):
            with self.assertRaises(ValueError): build_execution_plan(g,ws,p,bindings=bad,layers=layers)
        for change in ({"ffn":"routed_moe"},{"qk_norm":"unknown"},{"attention":"delta"},{"state_kinds":("paged_kv","tail")},
                       {"heads":replace(layers[0].heads,index_heads=3)}):
            with self.assertRaises(ValueError):
                build_execution_plan(g,ws,p,bindings=decl,layers=(replace(layers[0],**change),*layers[1:]))

    def test_serialized_same_shape_swap_rejected_before_payload_read(self):
        c=self.c;original=Opaque().build_execution_plan(c,self.policy).as_dict()
        data=json.loads(json.dumps(original))
        names=data["source_names"]
        up="model.layers.0.mlp.up_proj.weight"; gate="model.layers.0.mlp.gate_proj.weight"
        names[up],names[gate]=names[gate],names[up]
        tampered=ExecutionPlan.from_dict(data)
        with tempfile.TemporaryDirectory() as loc:
            path=Path(loc);(path/"config.json").write_text(json.dumps(c))
            store=MultiDtypeWeightStore.__new__(MultiDtypeWeightStore);store.plan=tampered
            with patch("layer_streaming.multi_dtype_store.safe_open",side_effect=AssertionError("payload read")):
                with self.assertRaisesRegex(ValueError,"registered checkpoint"):
                    store.load_checkpoint(path)
                with self.assertRaisesRegex(ValueError,"packed-int4"):
                    store.load_packed_int4_checkpoint(path,layout="gptq",group_size=32)
        names[gate]=names[up]
        with self.assertRaisesRegex(ValueError,"duplicate physical"): ExecutionPlan.from_dict(data)
        data["schema_version"]=1
        with self.assertRaisesRegex(ValueError,"schema version 2"): ExecutionPlan.from_dict(data)

    def test_schema_downgrade_cannot_bypass_registered_same_shape_permutation(self):
        from layer_streaming import BackendSelection, build_backend_phase_plan
        class Permutation(Opaque):
            def _catalog(self,c,policy):
                g,ws,_ = super()._catalog(c,policy)
                keys={w.key:w.key for w in ws}
                if c.get("swap",True):
                    a,b="model.layers.0.mlp.gate_proj.weight","model.layers.0.mlp.up_proj.weight"
                    keys[a],keys[b]=keys[b],keys[a]
                return g,ws,keys
        unregister_model_adapter(NAME)
        register_model_adapter(NAME,Permutation,layer_semantics=StandardAttentionLayer("dense","none"))
        def sidecar(plan):
            sel=BackendSelection("bf16_linear","bf16_linear")
            return build_backend_phase_plan(plan,sel).as_dict()["execution_plan_schema_version"]
        plain=LlamaModelAdapter().build_execution_plan(dict(self.c,model_type="llama"),self.policy)
        self.assertEqual(sidecar(plain),1)
        for swap in (False,True):
            cfg=dict(self.c,swap=swap)
            mapped=Permutation().build_execution_plan(cfg,self.policy)
            self.assertEqual((mapped.schema_version,sidecar(mapped)),(2,2))
            self.assertEqual(len(mapped.source_names),2 if swap else 0)
            data=mapped.as_dict()
            self.assertEqual(ExecutionPlan.from_dict(data).as_dict(),data)
            data.pop("source_names");data.pop("source_policy");data["schema_version"]=1
            downgraded=ExecutionPlan.from_dict(data)
            with tempfile.TemporaryDirectory() as loc:
                path=Path(loc);(path/"config.json").write_text(json.dumps(cfg))
                mapped.verify_checkpoint_binding(path)
                store=MultiDtypeWeightStore.__new__(MultiDtypeWeightStore);store.plan=downgraded
                with patch("layer_streaming.multi_dtype_store.safe_open",side_effect=AssertionError("payload read")):
                    with self.assertRaisesRegex(ValueError,"requires schema version 2"):
                        store.load_checkpoint(path)
                    with self.assertRaisesRegex(ValueError,"requires schema version 2"):
                        store.load_packed_int4_checkpoint(path,layout="gptq",group_size=32)

    def test_unchanged_legacy_v1_bytes(self):
        # Recorded with the independent 6ec685dc baseline, not regenerated on test.
        import hashlib
        from tests.test_qwen3_adapter import tiny_config as qwen
        values=[]
        for cfg in (tiny_config(),tiny_config(tie_word_embeddings=True),qwen()):
            result=adapter_for_config(cfg).build_execution_plan(cfg,ExecutionPolicy()).as_dict()
            self.assertEqual(result["schema_version"],1)
            values.append(hashlib.sha256(json.dumps(result,sort_keys=True,separators=(",",":")).encode()).hexdigest())
        self.assertEqual(tuple(values),('4d15a0c7158de5d95d3ca94b3836a77d6165c42a49eb469a68b7ac05e65fdf07', '18b4720d89201df5b14223112080e30471553de6cfeb6330c52305a6815861c5', '7d96a5caf69527a6bb1c252a58f76598fae47d2305f692d7d8fe75d4ab7af0ae'))
