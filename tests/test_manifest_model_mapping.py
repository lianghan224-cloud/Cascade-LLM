"""Unlisted Dense checkpoint end-to-end through registered operator/weight declarations."""
from dataclasses import replace
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import torch
from safetensors.torch import load_file,save_file
from tests.entry_manifest_fixture import fixture,body,hf_ids
from layer_streaming.adapter import LlamaModelAdapter,register_model_adapter,unregister_model_adapter
from layer_streaming.dense_weight_layout import conventional_bindings
from layer_streaming.model_contracts import StandardAttentionLayer
from layer_streaming.entry_manifest import load_manifest,checkpoint_digest,serve_manifest,execute_requests

NAME="manifest_unlisted_dense"
class MapOnly(LlamaModelAdapter):
    """Only family head/weight mappings, no scheduler, backend, or batch functions."""
    def build_geometry(self,c):
        data=dict(c if isinstance(c,dict) else vars(c))
        geometry=super().build_geometry(dict(data,model_type="llama",architectures=["LlamaForCausalLM"]))
        return replace(geometry,model_type=NAME)
    def catalog(self,c,policy):
        ws=super().enumerate_weights(c,policy=policy)
        return ws,{w.key:"local_tensor_"+str(i+1) for i,w in enumerate(ws)}
    def enumerate_weights(self,c,index=None,policy=None):
        ws,names=self.catalog(c,policy);return tuple(replace(w,name=names[w.key],alias_of=names.get(w.alias_of)) for w in ws)
    def dense_weight_bindings(self,c,p,g,specs,layers):
        ws,names=self.catalog(c,p)
        return tuple(replace(b,source=names[b.source],alias_of=names.get(b.alias_of)) for b in conventional_bindings(g,ws,layers))

class UnlistedDense(unittest.TestCase):
    def setUp(self):
        register_model_adapter(NAME,MapOnly,architectures=("UnlistedDenseForCausalLM",),
                               layer_semantics=StandardAttentionLayer("dense","none"))
        self.addCleanup(unregister_model_adapter,NAME)
        tmp=tempfile.TemporaryDirectory();self.addCleanup(tmp.cleanup);self.root=Path(tmp.name)
        self.model,self.mpath=fixture(self.root,shape=(128,4,2),seed=513)
        self.cp=self.root/"tiny";self.config=json.loads((self.cp/"config.json").read_text())
        self.config.update(model_type=NAME,architectures=["UnlistedDenseForCausalLM"])
        self.data=json.loads(self.mpath.read_text())
    def remap(self, *, drop=False, malformed=False):
        from layer_streaming.adapter import ExecutionPolicy
        ws,names=MapOnly().catalog(self.config,ExecutionPolicy())
        shards=load_file(self.cp/"model.safetensors")
        indexed={names[name]:value for name,value in shards.items()}
        if drop or malformed:
            key=names["model.layers.0.self_attn.k_proj.weight"]
            if drop:del indexed[key]
            else:indexed[key]=indexed[key][:-1].contiguous()
        save_file(indexed,self.cp/"model.safetensors");(self.cp/"config.json").write_text(json.dumps(self.config))
        self.data["checkpoint_sha256"]=checkpoint_digest(self.cp);self.mpath.write_text(json.dumps(self.data))
    def test_unlisted_same_scheduler_compared_to_original_hf_without_new_model_runner(self):
        bodies=[body([3,5,6]),body([19,3]),body([17,8,7,4])]
        run=lambda:serve_manifest(load_manifest(self.mpath),on_ready=lambda s,i:execute_requests(s,i,bodies))
        original=run();self.remap();mapped=run()
        for result in (original,mapped):
            self.assertEqual([r["token_ids"] for r in result["results"]],[hf_ids(self.model,b["prompt_tokens"],3) for b in bodies])
            self.assertEqual(result["identity"]["qualification"],"cpu_reference_only")
        self.assertEqual(original["identity"]["executor"],mapped["identity"]["executor"])
        self.assertEqual(original["identity"]["runtime"],mapped["identity"]["runtime"])
        self.assertEqual(original["identity"]["phase_providers"],mapped["identity"]["phase_providers"])
        self.assertNotEqual(original["identity"]["weights_sha256"],mapped["identity"]["weights_sha256"])
        with self.assertRaisesRegex(ValueError,"Llama 3.1 8B"):
            MapOnly().declare_phased_batch_model(self.config)
    def test_missing_weight_rejected_before_loading(self):
        self.remap(drop=True);self.reject()
    def test_wrong_physical_shape_rejected_before_loading(self):
        self.remap(malformed=True);self.reject()
    def test_wrong_rope_rejected_before_loading(self):
        self.config["rope_scaling"]={"rope_type":"yarn","factor":2.0}
        self.remap();self.reject()
    def test_conflicting_architecture_rejected_before_loading(self):
        self.config["architectures"]=["Qwen3ForCausalLM"];self.remap();self.reject()
    def reject(self):
        with patch("tools.serve_gloo_pp_cpu.load_rank_host_arena",side_effect=AssertionError("loaded invalid weights")):
            with self.assertRaises((ValueError,RuntimeError,SystemExit)):
                serve_manifest(load_manifest(self.mpath),on_ready=lambda *a:self.fail("executed"))

    def test_explicit_native_plan_two_mappings_never_confers_gpu_qualification(self):
        from contextlib import redirect_stdout
        from io import StringIO
        from tools.serve_native_varlen_research import main
        def plan():
            stdout=StringIO()
            with redirect_stdout(stdout):
                main(["--research-sm","sm89","--research-max-context","64","--research-max-requests","3",
                      "--research-workspace-mib","128","--research-prefill-batch-tokens","24","--",
                      "--checkpoint",str(self.cp),"--page-count","48","--page-size","16",
                      "--max-active","3","--max-batch-size","3","--prefill-chunk-tokens","8","--plan-only"])
            return json.loads(stdout.getvalue())
        base=plan();self.remap();mapped=plan()
        k="native_phased_decode"
        self.assertEqual(base[k]["decode"],mapped[k]["decode"])
        self.assertEqual(base[k]["prefill"],mapped[k]["prefill"])
        self.assertEqual(base["kv"],mapped["kv"])
        self.assertEqual(base["ranks"],mapped["ranks"])
        self.assertNotEqual(base[k]["model_type"],mapped[k]["model_type"])

    def test_invalid_llama3_scaling_rejected_before_loading(self):
        self.config["rope_scaling"]={"rope_type":"llama3","factor":2.0,"low_freq_factor":2.0,
                                     "high_freq_factor":1.0,"original_max_position_embeddings":16}
        self.remap();self.reject()

    def test_qk_norm_declaration_conflicting_with_executor_rejected(self):
        unregister_model_adapter(NAME)
        register_model_adapter(NAME, MapOnly, architectures=("UnlistedDenseForCausalLM",),
                               layer_semantics=StandardAttentionLayer("dense","per_head"))
        self.remap();self.reject()

    def test_renamed_reordered_resharded_relocated_same_logical_plan_and_tokens(self):
        bodies=[body([3,9,4]), body([10,5])]
        def run():return serve_manifest(load_manifest(self.mpath),on_ready=lambda s,i:execute_requests(s,i,bodies))
        original=run()
        self.remap()
        cp=self.cp.rename(self.root/"arbitrary-dir"); weights=load_file(cp/"model.safetensors")
        (cp/"model.safetensors").unlink()
        items=tuple(reversed(sorted(weights)))
        index={}
        for fname,names in (("z.safetensors",items[::2]),("a.safetensors",items[1::2])):
            save_file({n:weights[n] for n in names}, cp/fname)
            index.update({n:fname for n in names})
        (cp/"model.safetensors.index.json").write_text(json.dumps({"metadata":{},"weight_map":index}))
        self.data.update(checkpoint=cp.name,checkpoint_sha256=checkpoint_digest(cp))
        self.mpath.write_text(json.dumps(self.data))
        changed=run()
        for field in ("logical_weight_layout_sha256","phase_providers","executor","runtime","kv","configured_limits"):
            self.assertEqual(original["identity"][field],changed["identity"][field], field)
        self.assertNotEqual(original["identity"]["checkpoint_sha256"], changed["identity"]["checkpoint_sha256"])
        expected=[hf_ids(self.model,b["prompt_tokens"],3) for b in bodies]
        for result in (original,changed):
            self.assertEqual([r["token_ids"] for r in result["results"]],expected)
            self.assertGreater(result["observation"]["dispatch"]["total_calls"],0)
