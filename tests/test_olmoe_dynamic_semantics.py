"""OLMoE decisions and actual common CPU scheduling; not CUDA qualification."""
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
from pathlib import Path
import json,tempfile,unittest
from unittest.mock import patch
import torch
from safetensors.torch import load_file,save_file
from transformers import OlmoeForCausalLM
from layer_streaming import ExecutionPolicy
from layer_streaming.batch_scheduler import ContinuousBatchScheduler
from layer_streaming.batch_generation import run_batch_work_item
from layer_streaming.chat import SamplingConfig
from layer_streaming.kv import PagedKVRuntime
from layer_streaming.kv_policy import KVPolicy
from layer_streaming.moe.adapters import OlmoeModelAdapter
from layer_streaming.moe.cpu_eager_reference import TinyCPUEagerReference,registry as eager_registry
from layer_streaming.moe.olmoe_engine import OlmoeAttentionExecutor,execute_sparse_layers
from layer_streaming.moe.research import _CPUBlock
from tests.test_moe_adapter import tiny_olmoe_config

class DynamicSparse(unittest.TestCase):
    def test_legacy_and_research_domains_do_not_delegate_to_each_other(self):
        m=OlmoeModelAdapter()
        base=tiny_olmoe_config(hidden_size=2048,intermediate_size=1024,num_hidden_layers=16,vocab_size=50304,
            num_attention_heads=16,num_key_value_heads=16,num_experts=64,num_experts_per_tok=8,
            max_position_embeddings=4096,architectures=["OlmoeForCausalLM"],norm_topk_prob=False)
        self.assertEqual(m.declare_phased_batch_model(base).geometry,(16,16,128))
        for change in ({"vocab_size":50305},{"num_hidden_layers":17}):
            c=deepcopy(base)
            for k,v in change.items():setattr(c,k,v)
            with self.assertRaisesRegex(ValueError,"0924"):m.declare_phased_batch_model(c)
            with patch.object(OlmoeModelAdapter,"declare_phased_batch_model",side_effect=AssertionError("legacy recipe")):
                r=m.declare_research_batch_model(c)
            self.assertEqual(r.geometry,(16,16,128))
            self.assertEqual(r.decode_providers,("native_flash_sdpa_decode_varlen_research",))
        for k,v in (("norm_topk_prob",True),("num_key_value_heads",8),("clip_qkv",1.),
                    ("router_type","sigmoid"),("routed_scaling_factor",2.),("has_shared_expert",True),
                    ("num_shared_experts",1),("expert_weight_layout","packed_gate_up"),
                    ("architectures",["MixtralForCausalLM"]),("torch_dtype",torch.float16),
                    ("rope_scaling",{"rope_type":"linear","factor":2}),("tie_word_embeddings",True)):
            bad=deepcopy(base);setattr(bad,k,v)
            with self.subTest(k=k),self.assertRaises((ValueError,NotImplementedError)):m.declare_research_batch_model(bad)

    def test_checkpoint_and_common_scheduler_hf_rows(self):
        from contextlib import ExitStack
        from layer_streaming import aligned_bf16
        from layer_streaming.attention.paged import native_flash_sdpa as n1, native_flash_sdpa_b2_2k as n2
        with tempfile.TemporaryDirectory() as t,ExitStack() as stack:
            for owner,symbol in ((OlmoeModelAdapter,"declare_phased_batch_model"),(aligned_bf16,"check_plan"),
                    (aligned_bf16,"packed_projection"),(aligned_bf16.AlignedLlamaBF16,"_norm"),
                    (n1,"validate_request_length"),(n2.NativeFlashSDPAB2_2KDecodeBackend,"decode_route")):
                stack.enter_context(patch.object(owner,symbol,side_effect=AssertionError("legacy call "+symbol)))
            for vocab,layers in ((103,2),(107,3)):
                root=Path(t)/str(vocab);root.mkdir()
                c=tiny_olmoe_config(vocab_size=vocab,num_hidden_layers=layers,hidden_size=64,intermediate_size=32,
                    num_attention_heads=2,num_key_value_heads=2,num_experts=4,num_experts_per_tok=2,
                    norm_topk_prob=False,max_position_embeddings=128,architectures=["OlmoeForCausalLM"])
                with torch.random.fork_rng(devices=[]):
                    torch.random.default_generator.manual_seed(8741)
                    model=OlmoeForCausalLM(c).to(torch.bfloat16).eval()
                c.save_pretrained(root);save_file(model.state_dict(),root/"model.safetensors",metadata={"format":"pt"})
                del model
                from transformers import OlmoeConfig
                cfg=OlmoeConfig.from_pretrained(root,local_files_only=True);cfg._attn_implementation="eager"
                hf=OlmoeForCausalLM(cfg).to(torch.bfloat16).eval()
                hf.load_state_dict(load_file(root/"model.safetensors"),strict=True)
                self.run_case(root,c,hf)

    def run_case(self,root,c,hf):
        m=OlmoeModelAdapter();facts=m.declare_research_batch_model(c)
        self.assertEqual(facts.geometry,(2,2,32))
        from tools.serve_native_varlen_research import main
        cap=StringIO()
        with redirect_stdout(cap):
            main(["--research-sm","sm89","--research-max-context","64","--research-max-requests","2",
                  "--research-workspace-mib","128","--research-prefill-batch-tokens","16","--",
                  "--checkpoint",str(root),"--page-count","32","--page-size","16","--max-active","2",
                  "--max-batch-size","2","--gpu-memory-budget-mib","2048","--prefill-chunk-tokens","8","--plan-only"])
        native=json.loads(cap.getvalue())
        self.assertIn("native_flash_sdpa_decode_varlen_research",json.dumps(native))
        policy=ExecutionPolicy(vocab_chunk_bytes=1<<16)
        m.validate_checkpoint(root,c,policy).raise_for_error()
        side=m.build_moe_plan(c,policy);plan=side.execution_plan
        class Resident(dict): device=torch.device("cpu")
        weights=Resident(load_file(root/"model.safetensors",device="cpu"))
        by_id={u.unit_id:u for u in plan.units}
        units=tuple(tuple(by_id[i] for i in side.attention_unit_ids_by_layer[n]) for n in range(c.num_hidden_layers))
        routes=[]
        def observe(n,op,value):
            if op=="ids":routes.append((n,value.flatten().tolist()))
        blocks=tuple(_CPUBlock(n,side,weights,observe) for n in range(c.num_hidden_layers))
        name=TinyCPUEagerReference.name
        with PagedKVRuntime(c.num_hidden_layers,2,2,32,16,page_size=16,dtype=torch.bfloat16,device="cpu",
                allow_reference=True,policy=KVPolicy(attention_backend=name),prefill_backend=name,provider_registry=eager_registry()) as manager:
            class Host:
                device=torch.device("cpu")
                def run(self,ex,state):
                    def run_units(ex,st,units):
                        for u in units:st=ex(u,weights,st)
                        return st
                    return execute_sparse_layers(ex,state,units,run_units,weights,blocks,requestwise_decode=ex.kv_cache.work_item_meta.phase=="decode")
            with torch.inference_mode(),OlmoeAttentionExecutor(c,weights,kv_cache=manager,top_k=c.vocab_size,requestwise_linear=True) as ex:
                schedule=ContinuousBatchScheduler.scheduled(manager,ex,Host(),max_queued=4,max_active=2,max_batch_size=2,
                        max_context_tokens=32,prefill_chunk_tokens=8)
                inputs={11:[2,5,9],23:[3,8]}; nrows=[];topfails=0;maxerr=0.;past={};details=[]
                def capture(ex,rt,ids,tokens,positions):
                    nonlocal topfails,maxerr
                    meta=ex.kv_cache.work_item_meta
                    out=run_batch_work_item(ex,rt,ids,tokens,positions)
                    for rid,row in zip(ids,tokens):
                        if meta.phase=="decode": inputs[rid].extend(int(k) for k in row)
                        expected=hf(torch.tensor([inputs[rid]])).logits[0,-1].float()
                        present=hf(torch.tensor([list(row)]),past_key_values=past.get(rid),use_cache=True)
                        past[rid]=present.past_key_values;cached=present.logits[0,-1].float()
                        values,idx=out[rid];actual=torch.empty_like(expected);actual.scatter_(0,idx,values.float())
                        torch.testing.assert_close(actual,expected,rtol=.05,atol=.05)
                        self.assertEqual(actual.argmax().item(),expected.argmax().item())
                        torch.testing.assert_close(actual,cached,rtol=.05,atol=.05)
                        details.append(dict(phase=meta.phase,request=rid,logits=actual.tolist(),hf_full=expected.tolist(),
                            hf_cached=cached.tolist(),actual_top10=actual.topk(10).indices.tolist(),
                            full_top10=expected.topk(10).indices.tolist(),cached_top10=cached.topk(10).indices.tolist()))
                        topfails+=int(not torch.equal(actual.topk(10).indices,expected.topk(10).indices))
                        maxerr=max(maxerr,float((actual-expected).abs().max()))
                    nrows.append((meta.phase,meta.request_ids,meta.query_lengths))
                    return out
                try:
                    with patch("layer_streaming.batch_scheduler.run_batch_work_item",side_effect=capture):
                        for rid,p in inputs.items():schedule.submit(rid,p,SamplingConfig(top_k=1,max_new_tokens=3))
                        for _ in range(4):schedule.step()
                finally:schedule.close()
                self.assertEqual(manager.page_pool.allocated_pages,0)
                self.assertEqual([v[0] for v in nrows],["prefill","decode","decode"])
                self.assertTrue(all(len(p[1])==2 for p in nrows));self.assertTrue(routes)
                print("OLMOE_CPU_RECEIPT",json.dumps(dict(vocab=c.vocab_size,layers=c.num_hidden_layers,rows=nrows,
                       max_abs=maxerr,ordered_top10_failures=topfails,decisions=routes,provider=name,
                       step_logits=details,native_plan=native,native_qualification="NOT_RUN",profile_0924="disabled")))
        broken=dict(weights);k="model.layers.0.self_attn.q_norm.weight";broken[k]=broken[k][:-1].contiguous()
        save_file(broken,root/"model.safetensors")
        with self.assertRaises((ValueError,RuntimeError)):m.validate_checkpoint(root,c,policy).raise_for_error()

    def test_registered_sparse_plan_capability_not_an_olmoe_class_registration(self):
        from layer_streaming.moe.adapters import SparsePlanAdapter,moe_adapter_for_config
        from layer_streaming.adapter import register_model_adapter,unregister_model_adapter
        class External(SparsePlanAdapter):
            def build_moe_config(self,config,policy=None):
                return OlmoeModelAdapter().build_moe_config(config,policy)
            def build_moe_plan(self,config,policy=None):
                # Example maps this fixture's source identity to the same tensor roles.
                clone=deepcopy(config);clone.model_type="olmoe";clone.architectures=["OlmoeForCausalLM"]
                return OlmoeModelAdapter().build_moe_plan(clone,policy)
        register_model_adapter("hc_sparse_contract",External,architectures=("HCSparse",))
        self.addCleanup(unregister_model_adapter,"hc_sparse_contract")
        c=tiny_olmoe_config(num_key_value_heads=4);c.model_type="hc_sparse_contract";c.architectures=["HCSparse"]
        a=moe_adapter_for_config(c);self.assertIs(type(a),External)
        self.assertFalse(isinstance(a,OlmoeModelAdapter))
        self.assertGreater(a.build_moe_plan(c).expert_unit(0,0).transfer_bytes,0)
        with self.assertRaisesRegex(ValueError,"no MoE adapter"):moe_adapter_for_config({"model_type":"llama"})
        with self.assertRaisesRegex(ValueError,"no MoE adapter"):moe_adapter_for_config({"model_type":"unregistered"})

    def test_legacy_boundaries_still_reject_without_governing_dynamic_entries(self):
        from types import SimpleNamespace as NS
        from layer_streaming.aligned_bf16 import check_plan,packed_projection,AlignedLlamaBF16
        from layer_streaming.attention.paged.native_flash_sdpa import validate_request_length
        from layer_streaming.attention.paged.native_flash_sdpa_b2_2k import NativeFlashSDPAB2_2KDecodeBackend
        from layer_streaming.kv.errors import KVUnsupportedError
        c=NS(model_type="llama",num_hidden_layers=32,hidden_size=4096,intermediate_size=14336,
             num_attention_heads=32,num_key_value_heads=8,vocab_size=128256,hidden_act="silu",
             rope_scaling={"rope_type":"llama3"},tie_word_embeddings=False)
        p=NS(weights={},units=[NS(layer_index=i,operation=op,tensors=()) for i in range(32) for op in ("qkv","o_proj","gate_up","down_proj")])
        def call(page=16,tokens=1):return check_plan(p,None,c,page_size=page,requestwise_linear=True,max_batch_tokens=tokens)
        for limit in (1,8192):call(tokens=limit)
        for page,limit in ((32,1),(16,0),(16,8193)):
            with self.assertRaises(ValueError):call(page,limit)
        for key,value in (("model_type","olmoe"),("rope_scaling",{"rope_type":"linear"})):
            with patch.object(c,key,value),self.assertRaises(ValueError):call()
        slab=torch.ones(4,8,dtype=torch.bfloat16);self.assertEqual(tuple(packed_projection([slab[:2],slab[2:]]).shape),(4,8))
        with self.assertRaises((ValueError,RuntimeError)):packed_projection([slab[:2],slab[2:,:3]])
        aligned=object.__new__(AlignedLlamaBF16);aligned.config=NS(hidden_size=8,rms_norm_eps=1e-5)
        aligned.kv_cache=NS(query_lengths=(1,));aligned.resident={"w":torch.ones(8)}
        with self.assertRaises((ValueError,RuntimeError)):aligned._norm(torch.ones(1,2,8),None,"w")
        for length in (1,64):validate_request_length(length)
        for length in (0,65,True):
            with self.assertRaises(KVUnsupportedError):validate_request_length(length)
        backend=object.__new__(NativeFlashSDPAB2_2KDecodeBackend)
        routes=[backend.decode_route(NS(batch_view=NS(batch_size=n))) for n in (1,2)]
        self.assertNotEqual(*routes)
