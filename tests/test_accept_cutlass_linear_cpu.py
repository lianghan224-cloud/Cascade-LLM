from dataclasses import replace
from hashlib import sha256
from io import BytesIO
import unittest
import torch
from layer_streaming.hardware import ProviderBuildMetadata
from layer_streaming.providers.cutlass.artifact import FORMATS, check_runtime_abi, sass_targets, verify
from layer_streaming.providers.cutlass.provider import CutlassW8A16Provider
from layer_streaming.specs import WeightSpec, QuantizationSpec
from tools.accept_cutlass_linear import sample


class CutlassCPU(unittest.TestCase):
    def setUp(self):
        self.data=b"isolated-fixture-not-a-GPU-binary"
        self.man=ProviderBuildMetadata("cutlass_w8a16","2",2,("sm86",),FORMATS,("bf16","fp16"),
            {"cuda":"test","compiler":"test","cutlass":"test","binary_sha256":sha256(self.data).hexdigest()})
        self.listing="ELF file    1: test.sm_86.cubin"

    def test_identity_is_one_artifact_not_unions(self):
        def check(meta, targets=(86,), data=None, listing=None):
            return verify(BytesIO(self.data if data is None else data),meta,targets,listing or self.listing,12)
        self.assertEqual(check(self.man).sm,86)
        for meta, targets, data, listing in (
                (self.man,(80,),None,None),(self.man,(80,86),None,None),
                (replace(self.man,abi=1),(86,),None,None),
                (replace(self.man,compiled_architectures=("sm80",)),(86,),None,None),
                (self.man,(86,),b"changed",None),(self.man,(86,),None,"sm_86.ptx")):
            with self.subTest(meta=meta,targets=targets,data=data,listing=listing), self.assertRaises(ValueError):
                check(meta,targets,data,listing)
        with self.assertRaises(RuntimeError):
            check_runtime_abi(11,"12.1")
        check_runtime_abi(12,"12.1")
        with self.assertRaises(ValueError):
            sass_targets("ELF file 1: unknown.sm_99.cubin")

    def test_real_tensors_quantized_reference_not_bitwidth_quality(self):
        for dtype in (torch.float16,torch.bfloat16):
            for g in (0,32,64,128):
                x,q,s,ref=sample(3,g,dtype,dtype)
                # Separate scalar group reduction, no broadcast/dequantization helper.
                values=[[sum(float(x[i,c])*int(q[j,c])*float(s[j,c//(g or 128)])
                    for c in range(128)) for j in range(24)] for i in range(3)]
                self.assertTrue(torch.equal(ref,torch.tensor(values,dtype=torch.float64)))
                if g in (32,64):
                    incorrect=x.double() @ (q.double()*s.double().flip(1).repeat_interleave(g,dim=1)).T
                    self.assertFalse(torch.equal(incorrect,ref))

    def test_typed_operator_contract(self):
        provider=object.__new__(CutlassW8A16Provider)
        w=WeightSpec("q",(24,128),(24,128),"int8","bf16","attention_q",
                     QuantizationSpec(8,granularity="per_group",group_size=32))
        provider.validate(w,"bf16")
        self.assertIsNone(provider.unsupported_reason(w,1,sm=86))
        for m,sm in ((2,86),(1,80),(0,86)):
            self.assertIsNotNone(provider.unsupported_reason(w,m,sm=sm))
        with self.assertRaises(ValueError):
            provider.validate(replace(w,quantization=replace(w.quantization,scale_dtype="float32")),"bf16")
        for n,k in ((23,128),(24,120)):
            with self.assertRaises(ValueError):
                provider.validate(replace(w,logical_shape=(n,k),storage_shape=(n,k)),"bf16")
