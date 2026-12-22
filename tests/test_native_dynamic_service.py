"""Native varlen routing and admission: CPU-only contracts, never CUDA evidence."""
from contextlib import redirect_stdout, redirect_stderr
from dataclasses import replace
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from layer_streaming.adapter import LlamaModelAdapter, ExecutionPolicy
from layer_streaming.backend_capability import BackendSelection, build_backend_phase_plan
from layer_streaming.backend_plan import resolve_backend_plan
from layer_streaming.batch_schedule import WorkItemMeta
from layer_streaming.batch_service_plan import resolve_phased_batch_service
from layer_streaming.attention_target import AttentionTarget
from layer_streaming.attention.paged.native_varlen_research import NAME, NativeVarlenResearchPlan
from layer_streaming.attention.paged.dispatcher import default_paged_registry
from tests.test_phased_qwen import CONFIG
from tests.test_plan import tiny_config
from tools import serve_native_varlen_research

PRE = "gather_sdpa_prefill"


def plan(**changes):
    opts = dict(device_index=0, geometry=(32,8,128), page_size=16, max_visible_length=129,
                max_prefill_tokens=32, max_batch_requests=7, workspace_bytes=128<<20)
    return NativeVarlenResearchPlan(AttentionTarget("sm89"), **(opts | changes))


class DynamicResearchService(unittest.TestCase):
    def test_dynamic_domain_mixed_readiness_and_fairness(self):
        p = plan()
        cap = p.resolve_service(p.registry()).capability
        self.assertEqual(cap.width_report(), {"policy":"contiguous_research", "min":1, "max":7})
        for width in range(1,8):
            self.assertEqual(cap.choose([False]*11,width,0)[0],tuple(range(width)))
        self.assertEqual(cap.choose([False,True,False,True,False,False],7,2)[0],(0,2,4,5))
        self.assertEqual(cap.choose([False,True,False,True,False,False],7,1)[0],(1,))
        self.assertTrue(cap.permits_limits(9,5))
        for a,b in [(5,7),(12,8),(True,1),(8,0)]: self.assertFalse(cap.permits_limits(a,b))

    def test_not_a_production_route_or_checkpoint_qualification(self):
        p = plan()
        private = p.registry()
        with self.assertRaises((KeyError,ValueError)): resolve_phased_batch_service(
            default_paged_registry(), decode=NAME, prefill=PRE)
        with self.assertRaises(ValueError): resolve_phased_batch_service(private,decode=NAME,prefill=PRE)
        s = p.resolve_service(private)
        config=dict(CONFIG,num_hidden_layers=4,intermediate_size=1408,vocab_size=2049)
        q = resolve_backend_plan(config, "serve", plan_only=True, device="cuda:0", width=5,
                                 phased=NAME, decode=NAME, prefill=PRE).with_phased_service(
                                     private,decode=NAME,prefill=PRE,research_plan=p)
        self.assertTrue(q.qualify_service_model(config,device="cuda:0").dense_numerics.stream_lm_head)
        self.assertEqual((s.min_pages,q.as_dict()["hardware_status"]),(1,"UNVERIFIED"))
        for fields in [dict(attention_bias=True),dict(quantization_config={}),dict(tie_word_embeddings=True),
                       dict(partial_rotary_factor=.5),dict(head_dim=64),dict(sliding_window=128),dict(max_position_embeddings=128),dict(use_cache=False)]:
            with self.subTest(fields=fields),self.assertRaises(ValueError):
                s.qualify_model(config|fields,device="cuda:0")
        with self.assertRaises(ValueError): p.resolve_service(plan().registry())

    def test_actual_linear_m_checked_for_nonbaseline_widths(self):
        p = LlamaModelAdapter().build_execution_plan(tiny_config(),ExecutionPolicy(linear_backend="bf16_linear"))
        for rw in (False,True):
            side=build_backend_phase_plan(p,BackendSelection("bf16_linear","bf16_linear"),
                device="cpu",prefill_m_values=(1,8),prefill_m_limit=8,decode_widths=range(1,8),
                requestwise_linear=rw)
            meta=WorkItemMeta("decode",tuple(range(5)),(1,)*5,(1,)*5,((0,0),)*5)
            self.assertEqual(side.check_item(meta,rw),(1,)*5 if rw else (5,))
            with self.assertRaises(ValueError):side.check_item(replace(meta,request_ids=tuple(range(8))),rw)
            if not rw:
                backend=side._registry["bf16_linear"]
                with patch.object(type(backend),"workspace_bytes",return_value=side.workspace_bytes+1):
                    with self.assertRaisesRegex(ValueError,"workspace"):side.check_item(meta,False)
            else:
                with self.assertRaises(ValueError):side.check_item(meta,False)

    def test_plan_only_shared_entry_labels_bounds_not_receipts(self):
        with TemporaryDirectory() as directory:
            Path(directory,"config.json").write_text(json.dumps(dict(CONFIG,num_hidden_layers=2)))
            args=["--research-sm","sm89","--research-max-context","129","--research-max-requests","7",
                  "--research-workspace-mib","128","--","--checkpoint",directory,"--max-active","9",
                  "--max-batch-size","5","--prefill-chunk-tokens","32","--page-count","32","--plan-only"]
            with patch("tools.serve_gloo_pp_cpu.CheckpointManifest.from_path"),redirect_stdout(StringIO()) as out:
                serve_native_varlen_research.main(args)
            meta=json.loads(out.getvalue())
            r=meta["native_phased_decode"]
            self.assertEqual((r["decode"],r["requested_max_batch_size"],r["decode_widths"]["max"]),
                             (NAME,5,7))
            self.assertFalse(r["fallback"])
            self.assertEqual(r["status"],"experimental_not_device_qualified")
            self.assertEqual(meta["scheduler"]["max_active"],9)
            with self.assertRaises(SystemExit),redirect_stderr(StringIO()):
                serve_native_varlen_research.main(args+["--native-b2"])
