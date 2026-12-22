"""CPU-only; no real CUDA leaf or model is exercised here."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,mock

import torch

from tools.acceptance_matrix_v1 import freeze_matrix,encoded
from tools.a4_operator_capture import guard,main,plans,validate
from tools.a4_operator_fixture import logical_inputs,oracle


def matrix(geom=(4,2,16),target="sm86",context=33):
    return freeze_matrix(geometry=geom,vocab=97,model_context=4096,target_sm=target,max_active=3,
        max_width=2,page_size=16,max_context=context,max_chunk=min(128,context),max_batch_tokens=2*min(128,context),
        workspace_bytes=16<<20,include_fa2=True)


class OperatorCapture(TestCase):
    def test_real_cpu_runtime_layout_and_oracle_all_geometries(self):
        for geom in ((4,4,16),(4,2,16),(4,1,16)):
            with self.subTest(geometry=geom),TemporaryDirectory() as tmp:
                root=Path(tmp); inp=root/"matrix.json"; out=root/"out"
                buf=encoded(matrix(geom,context=2052)); inp.write_bytes(buf)
                self.assertEqual(main(["--arm","cpu-reference","--matrix",str(inp),"--matrix-sha256",
                    hashlib.sha256(buf).hexdigest(),"--out",str(out)]),0)
                report=json.loads((out/"result.json").read_text())
                self.assertEqual(report["GPU"],"NOT_RUN")
                self.assertEqual([c["visible_tokens"] for c in report["cases"]],[15,16,17,63,64,65,2047,2048,2049,2050,2051,2052])
                self.assertEqual(report["cases"][-1]["service_expected_not_tested_here"],"REJECT")
                for entry in report["cases"]:
                    data=(out/entry["file"]).read_bytes()
                    self.assertEqual(hashlib.sha256(data).hexdigest(),entry["sha256"])
                    case=json.loads(data);pre,dec=case["stages"]
                    self.assertEqual(case["after_release"],{"requests":0,"pages":0})
                    self.assertEqual(pre["route"]["engine"],"reference_paged_exact")
                    self.assertEqual(pre["cpu_operand_checks"]["cpu_fa2_tables"],pre["physical_pages"])
                    self.assertGreater(dec["cpu_operand_checks"]["cpu_native_packed_bytes"],0)
                    if entry["visible_tokens"]>16: self.assertEqual(dec["physical_pages"][0][:2],[2,0])
                    self.assertIn("actual_cpu_gather_sdpa_max_abs",pre["cpu_operand_checks"])

    def test_changed_matrix_and_gate_are_rejected(self):
        original=matrix(context=2052)
        expected=[15,16,17,63,64,65,2047,2048,2049,2050,2051,2052,2053]
        self.assertEqual([c["visible_tokens"] for c in validate(original)[1]],expected)
        for change in ("remove","reserve","geometry","gate"):
            m=deepcopy(original)
            if change=="remove": del m["attention_boundaries"][7]
            if change=="reserve": m["attention_boundaries"][-2]["service_expected"]="ACCEPT"
            if change=="geometry": m["scope"]["geometry_class"]="MHA"
            if change=="gate": m["gates"]["strict"]["atol"]=.051
            with self.assertRaises(ValueError): validate(m)

    def test_real_provider_host_bounds_and_hardware_gate(self):
        m=matrix(context=2052)
        for arm in ("native","fa2"):
            self.assertEqual([x["visible"] for x in plans(m,arm)[4]],[2053])
        with self.assertRaisesRegex(ValueError,"SM86"): plans(matrix(target="sm89"),"fa2")
        for mask in ("","0,1","-1"):
            with mock.patch.dict("os.environ",{"CUDA_VISIBLE_DEVICES":mask}):
                with self.assertRaises(ValueError):guard("native",True)
        with self.assertRaises(ValueError): guard("fa2",False)
        with self.assertRaises(ValueError): guard("cpu-reference",True)

    def test_oracle_detects_wrong_group_and_causal_lookahead(self):
        q,k,v=logical_inputs(65,(4,2,16),900)
        correct=oracle([(q,k,v)],[61],[65])
        wrong=oracle([(q,k.roll(1,1),v.roll(1,1))],[61],[65])
        self.assertFalse(torch.allclose(correct,wrong,atol=.05,rtol=.05))
        self.assertFalse(torch.allclose(oracle([(q,k,v)],[1],[9]),
            oracle([(q,k.roll(1,1),v)],[1],[9]),atol=.05,rtol=.05))
        qbad=q.clone(); qbad[-1]=q[61]
        lookahead=oracle([(qbad,k,v)],[64],[65])[0]
        self.assertFalse(torch.allclose(correct[0],lookahead,atol=.05,rtol=.05))

    def test_direct_auditor_exposes_gather_even_without_gpu(self):
        from tools.a4_cuda_observation import PoolObserver
        slabs=[torch.randn(4,2,16,16).bfloat16() for _ in range(2)]
        audit=PoolObserver(slabs)
        with audit:
            view=slabs[0].transpose(1,2)
            view[0].copy_(torch.ones_like(view[0]))
            gathered=slabs[1].index_select(0,torch.tensor([2,0]))
        self.assertEqual(audit.copies,[1,0])
        self.assertIn("aten::index_select",audit.materialized)
        self.assertEqual(gathered.shape[0],2)
