"""Adversarial CPU-only contracts for the research branches in the v1.1 CSV.

Successful operator/fixture runs below are not GPU or whole-checkpoint qualification.
"""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import torch
from .test_deepseek_v2_weights import tiny_config as v2
from .test_deepseek_v3_weights import v3_config as v3
from .test_qwen35_text_weights import tiny_config as q35
from .test_qwen35_moe_cpu import moe_config as q35m

class AdvancedReferenceContracts(unittest.TestCase):
    def test_public_run_serve_refuse_all_four_research_families(self):
        from tools.run_llama31 import main as run
        from tools.serve_gloo_pp_cpu import main as serve
        from layer_streaming.cpu_reference import run_cpu_reference
        for cfg in (v2(),v3(),q35(),q35m()):
            with self.subTest(model=cfg["model_type"]),TemporaryDirectory() as d:
                p=Path(d);(p/"config.json").write_text(json.dumps(cfg))
                with self.assertRaisesRegex(ValueError,"only"):
                    run_cpu_reference(p,SimpleNamespace(**cfg),None,"x",max_new_tokens=1,top_k=1)
                with patch("sys.argv",["run","--checkpoint",d,"--device","cpu","--prompt","x"]),self.assertRaises(SystemExit) as exc:
                    run()
                self.assertRegex(str(exc.exception).lower(),r"metadata|not.*(support|connect|implement)|no.*(run|executable)")
                err=StringIO()
                with redirect_stderr(err),self.assertRaises(SystemExit) as exc:
                    serve(["--checkpoint",d,"--mode","single","--device","cpu"])
                self.assertRegex(err.getvalue().lower(),r"metadata|not.*(support|connect|implement)|no.*(serve|executable)")
                self.assertTrue(list(p.glob("*.json"))==[p/"config.json"])

    def test_bounded_cpu_reference_exact_context_and_invalid_input(self):
        from layer_streaming.cpu_reference import run_cpu_reference
        from tools.make_manifest_tiny_checkpoint import fixture
        class Tokens:
            def __init__(self,ids):self.ids=ids
            def __call__(self,*args,**kw):return SimpleNamespace(input_ids=self.ids)
            def decode(self,*args,**kw):return "token"
        with TemporaryDirectory() as d:
            m,manifest=fixture(d,shape=(16,4,2));ck=manifest.parent/"tiny";n=m.config.max_position_embeddings
            ids=torch.ones((1,n-1),dtype=torch.long)
            def go(x,k=1,n=1):return run_cpu_reference(ck,m.config,Tokens(x),"p",max_new_tokens=n,top_k=k)
            r=go(ids);self.assertEqual(r["backend"],"cpu_reference_hf")
            self.assertEqual(len(r["generated_token_ids"]),1)
            with self.assertRaisesRegex(ValueError,"context"):go(torch.ones((1,n),dtype=torch.long))
            for x in (ids.float(),ids.expand(2,-1),ids[:,0],torch.tensor([[-1]]),torch.tensor([[m.config.vocab_size]])):
                with self.subTest(shape=x.shape),self.assertRaisesRegex(ValueError,"token"):
                    go(x)
            for k,count in ((0,1),(True,1),(1,0),(1,-2),(1,True)):
                with self.subTest(k=k,count=count),self.assertRaises(ValueError):go(ids,k,count)
    def test_family_and_weight_identity_rejected_before_any_file_read(self):
        from layer_streaming.deepseek_fp8 import _block
        from layer_streaming.deepseek_v2_weights import deepseek_v2_lite_weight_shapes
        from layer_streaming.deepseek_v3_weights import deepseek_v3_weight_shapes
        from layer_streaming.qwen35_text_weights import qwen35_text_weight_shapes
        from layer_streaming.advanced_text_cpu import load_tiny_advanced_text_checkpoint_cpu
        for fn,c in ((_block,v2()),(deepseek_v2_lite_weight_shapes,v3()),(deepseek_v3_weight_shapes,v2()),
                     (qwen35_text_weight_shapes,v2())):
            with self.subTest(fn=fn),self.assertRaises(ValueError):fn(c)
        with self.assertRaisesRegex(ValueError,"does not support"):
            load_tiny_advanced_text_checkpoint_cpu("no-such-checkpoint",{"model_type":"invented"})
        from layer_streaming.deepseek_fp8 import dequantize_fp8_block_cpu
        e4=torch.ones(2,2).to(torch.float8_e4m3fn); scale=torch.ones(2,2)
        torch.testing.assert_close(dequantize_fp8_block_cpu(e4,scale,(1,1)).float(),scale)
        for block in ((True,1),(1.5,1),(0,1)):
            with self.subTest(block=block),self.assertRaisesRegex(ValueError,"block"):
                dequantize_fp8_block_cpu(e4,scale,block)
        b=v3();b["quantization_config"]={**b["quantization_config"],"weight_block_size":[True,2]}
        with self.assertRaisesRegex(ValueError,"block"): _block(b)
        dense,moe=q35_text(q35()),q35_text(q35m())
        self.assertTrue(any(k.endswith("mlp.gate_proj.weight") for k in dense))
        self.assertFalse(any("experts.gate_up_proj" in k for k in dense))
        self.assertTrue(any("experts.gate_up_proj" in k for k in moe))
        self.assertFalse(any(k.endswith(".mlp.gate_proj.weight") for k in moe))

    def test_v3_router_uses_unbiased_values_and_honors_normalization_flag(self):
        from layer_streaming.deepseek_routing import route_deepseek_cpu as f
        from .test_deepseek_routing import config
        h=torch.tensor([[1.,0.],[.5,1.]])
        w=torch.tensor([[1.,.2],[-1.,-.3],[3.,1.],[2.,.4]])
        bias=torch.tensor([12.,13.,0.,0.])
        base=config(model_type="deepseek_v3",hidden_size=2,topk_method="noaux_tc",scoring_func="sigmoid",n_group=2,routed_scaling_factor=2.5)
        for normalize in (False,True):
            r=f(h,w,dict(base,norm_topk_prob=normalize),bias)
            for i in range(2):
                self.assertEqual(set(r.expert_ids[i].tolist()),{0,1})
                vals=torch.tensor([1/(1+math.exp(-float(h[i].double()@w[j].double()))) for j in r.expert_ids[i]])
                if normalize:vals=vals/vals.sum()
                torch.testing.assert_close(r.expert_weights[i],vals*2.5)
        tiny_w = torch.full((4,2), -46.)
        r = f(h[:1],tiny_w,dict(base,norm_topk_prob=True),bias)
        prob = 1 / (1 + math.exp(46.))
        torch.testing.assert_close(r.expert_weights,torch.full((1,2),2.5*prob/(2*prob+1e-20)))
        for bad in ({"model_type":"alien"},{"topk_method":"greedy"},{"norm_topk_prob":"false"},{"n_group":True},{"hidden_size":3}):
            with self.subTest(bad=bad),self.assertRaises(ValueError): f(h,w,{**base,**bad},bias)
        with self.assertRaises(ValueError):f(h,w,config(scoring_func="sigmoid"))

    def test_mla_geometry_yarn_previous_state_and_model_identity(self):
        from layer_streaming.deepseek_mla import _yarn_parameters, MLAState, mla_v2_cpu, mla_v3_cpu
        c=v2();g=torch.Generator().manual_seed(334)
        hidden=torch.randn(1,2,4,generator=g)
        w={k:torch.randn(*s,generator=g)/4 for k,s in {
            "q_proj":(8,4),"kv_a_proj_with_mqa":(4,4),"kv_a_layernorm":(2,),
            "kv_b_proj":(8,2),"o_proj":(4,4)}.items()}
        full,st=mla_v2_cpu(hidden,w,c);self.assertEqual(st.sequence_length,2)
        self.assertTrue(full.isfinite().all())
        for fun,h,cfg,state,why in (
              (mla_v2_cpu,hidden[:,:,:3],c,None,"hidden|input shape"),
              (mla_v2_cpu,hidden,dict(c,q_lora_rank=1),None,"direct Q"),
              (mla_v3_cpu,hidden,c,None,"requires deepseek_v3"),
              (mla_v2_cpu,hidden,c,MLAState(st.compressed.expand(2,-1,-1),st.rope_keys),"prior state")):
            with self.subTest(why=why),self.assertRaisesRegex(ValueError,why):fun(h,w,cfg,state)
        with self.assertRaisesRegex(ValueError,"scaling"):
            _yarn_parameters({"rope_scaling":{"type":"yarn","factor":2}},1,10000.,hidden.device)
        f,s,a=_yarn_parameters({"rope_scaling":{"type":"yarn","factor":2}},2,10000.,hidden.device)
        self.assertEqual(f.numel(),1);self.assertGreater(s,0)
    def test_moe_invalid_source_geometry_or_routed_token_count(self):
        from layer_streaming.deepseek_moe import compose_deepseek_moe_cpu as f
        from layer_streaming.moe import RoutingResult
        c=dict(v2(),moe_intermediate_size=4);I=torch.eye(4);exp={i:(I,I,I) for i in (0,1)}
        r=RoutingResult(torch.tensor([[0,1]]),torch.tensor([[.4,.6]]))
        x=torch.tensor([[1.,2.,3.,4.]])
        expected=2*torch.nn.functional.silu(x)*x
        torch.testing.assert_close(f(x,r,exp,(I,I,I),c),expected)
        for cfg,h,why in ((dict(c,model_type="unknown"),x,"requires"),(c,x[:,:3],"shape"),
                          (c,x.expand(2,-1),"shape")):
            with self.subTest(why=why),self.assertRaisesRegex(ValueError,why):f(h,r,exp,(I,I,I),cfg)
    def test_tokens_invalid_shapes_values_and_unchanged_state(self):
        from layer_streaming.deepseek_v2_cpu import run_deepseek_v2_lite_text_tokens_cpu
        from layer_streaming.deepseek_v3_cpu import run_deepseek_v3_text_tokens_cpu
        from layer_streaming.qwen35_text_cpu import run_qwen35_text_tokens_cpu
        from .test_qwen35_text_tokens_cpu import request_state
        st=request_state();rot=dict(cos=torch.ones(1,1,2),sin=torch.zeros(1,1,2))
        for cfg,call in ((v2(),lambda x,c:run_deepseek_v2_lite_text_tokens_cpu(x,c,{})),
                         (v3(),lambda x,c:run_deepseek_v3_text_tokens_cpu(x,c,{})),
                         (q35(),lambda x,c:run_qwen35_text_tokens_cpu(x,c,{},st,**rot)),
                         (q35m(),lambda x,c:run_qwen35_text_tokens_cpu(x,c,{},st,**rot))):
            for x in (torch.tensor([1]),torch.empty((1,0),dtype=torch.long),torch.tensor([[-1]]),
                      torch.tensor([[16]]),torch.tensor([[1.]]),torch.empty((0,1),dtype=torch.long)):
                with self.subTest(model=cfg["model_type"],x=x.shape),self.assertRaisesRegex(ValueError,"token IDs"):
                    call(x,cfg)
            # Isolate each boundary: 0/vocab-1 accepted by ID guard (then fail on missing weights).
            for i in (0,15):
                with self.assertRaisesRegex(ValueError,"embed_tokens"):call(torch.tensor([[i]]),cfg)
            for bad in (0,True):
                c=dict(cfg)
                if "text_config" in c:c["text_config"]={**c["text_config"],"hidden_size":bad}
                else:c["hidden_size"]=bad
                with self.assertRaisesRegex(ValueError,"token IDs"):call(torch.tensor([[0]]),c)
        self.assertEqual(st.step,0);self.assertFalse(st.values)
    def test_qwen_dense_decoder_and_packed_weight_boundaries(self):
        from layer_streaming.qwen35_decoder_cpu import decoder_block_cpu
        from layer_streaming.qwen35_delta import gated_delta_layer_cpu as delta
        from layer_streaming.qwen35_moe_cpu import qwen35_packed_moe_cpu as moe
        x=torch.tensor([[1.,0.,0.,0.],[2.,0.,0.,0.]])
        with self.assertRaisesRegex(ValueError,"gate_proj"):
            decoder_block_cpu(x[None],{"mlp.gate_proj.weight":torch.ones(2,3)},kind="full_attention",attention_args={})
        for bad in (0,-1,True,1.5):
            with self.subTest(head=bad),self.assertRaisesRegex(ValueError,"head dimensions"):
                delta(x[None],{},key_heads=bad,key_width=2,value_heads=2,value_width=2)
        stem="model.language_model.layers.0."
        w={k[len(stem):]:torch.ones(v) for k,v in q35_text(q35m()).items() if k.startswith(stem)}
        w["mlp.gate.weight"][:,0]=torch.tensor([4.,2.,0.]);w["mlp.experts.gate_up_proj"][2]=float("nan")
        # Unselected expert is not read; a poisoned selected expert would affect results.
        self.assertTrue(moe(x,w,2).isfinite().all())
        for key,shape in (("mlp.gate.weight",(3,3)),("mlp.experts.gate_up_proj",(3,4,3)),
                          ("mlp.experts.down_proj",(3,3,2)),("mlp.shared_expert_gate.weight",(2,4)),
                          ("mlp.shared_expert.gate_proj.weight",(3,3))):
            with self.subTest(key=key),self.assertRaisesRegex(ValueError,"shape"):
                moe(x,{**w,key:torch.ones(shape)},2)
        for k in (0,4,True):
            with self.subTest(top_k=k),self.assertRaisesRegex(ValueError,"top-k"):moe(x,w,k)

def q35_text(cfg):
    from layer_streaming.qwen35_text_weights import qwen35_text_weight_shapes
    return qwen35_text_weight_shapes(cfg)
