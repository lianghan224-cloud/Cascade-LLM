"""CPU-only contracts for the cooperative final RMS and head entry point."""
import hashlib
from unittest import TestCase

import torch

from layer_streaming import dense_fusion, fused_head_kernel as kernel
from layer_streaming.providers.generic_cuda.nvrtc import compile_options


def operands(h=24, rows=7, vocab=17, selected=(1, 2, 6)):
    pos = None if selected is None else torch.tensor(selected, dtype=torch.long)
    x = torch.ones(1,rows,h,dtype=torch.bfloat16)
    scale = torch.ones(h,dtype=x.dtype)
    out = torch.full((1,rows if pos is None else len(pos),h), -3, dtype=x.dtype)
    w = torch.ones(vocab,h,dtype=x.dtype)
    return [x, pos, scale, 1e-6, out, w]


class CooperativeHead(TestCase):
    def test_identity_is_stable_without_driver_or_discovering_headers(self):
        info = kernel.identity()
        self.assertEqual((info["architecture"],info["launch"],info["threads"]),
                         ("sm89","cuLaunchCooperativeKernel",256))
        self.assertEqual(info["symbols"],list(kernel.HEAD_SYMBOLS))
        self.assertEqual(info["source_sha256"],hashlib.sha256(kernel.HEAD_SOURCE.encode()).hexdigest())
        options = compile_options("sm89") + (b"--include-path={nvidia.cuda_runtime}/include",)
        self.assertEqual(info["options_sha256"],hashlib.sha256(b"\0".join(options)).hexdigest())
        self.assertEqual(kernel.HEAD_SOURCE.count("__global__"),1)
        self.assertEqual(kernel.HEAD_SOURCE.count("cooperative_groups::this_grid().sync()"),1)

    def test_cooperative_shape_limit_exact_rms_and_vocab_coverage(self):
        # Enumerate the allocation of rows, vocabulary words and partial groups
        # independently of the CUDA driver. Even a one-block grid must progress.
        for m, n, sms, occupancy in ((1,1,1,1), (3,1003,2,3), (17,13,1,2), (4,64,300,4),
                                      (5,100,7,1), (41,3,3,4)):
            blocks = kernel._grid(m, n, sms, occupancy)
            self.assertEqual(blocks,min(sms*occupancy,max(m,(n+7)//8)))
            rms = [0]*m
            calls = [[0]*n for _ in range(m)]
            for cta in range(blocks):
                for row in range(cta,m,blocks):
                    rms[row] += 1
                for lane_group in range(8):
                    for word in range(8*cta+lane_group,n,8*blocks):
                        for base in range(0,m,4):
                            for row in range(base,min(m,base+4)):
                                calls[row][word] += 1
            self.assertEqual(rms,[1]*m)
            self.assertEqual(calls,[[1]*n for _ in range(m)])
        self.assertEqual(kernel._grid(3,2**31-1,142,6),142*6)
        for bad in ((True,1,1,1),(1,1,0,1),(1,1,1,0),(0,1,1,1),(1,2**31,1,1),(1,1,2,-1)):
            with self.assertRaises(ValueError):
                kernel._grid(*bad)

    def test_geometry_of_two_families_and_cpu_never_enters_live_route(self):
        for h, selected in ((4096,(1,2,6)),(8192,(6,)),(24,None)):
            args = operands(h,selected=selected)
            m = len(selected) if selected else 7
            self.assertEqual(kernel._check_inputs(*args),(7,m,h,17))
            with dense_fusion.fusion_scope(("final_head",)), self.assertRaisesRegex(ValueError,"SM89"):
                kernel.launch(*args)
            self.assertTrue((args[4] == -3).all())

    def test_bad_index_shape_dtype_hidden_width_alias_and_epsilon(self):
        args = operands()
        x, p, norm, _, out, w = args
        for index,bad in ((0,x.float()),(0,x.expand(2,-1,-1)),(0,torch.cat((x,x),-1)[:,:,::2]),
                          (1,p.int()),(1,p.view(1,-1)),(1,p[:0]),(1,torch.tensor([0,-1,2])),
                          (1,torch.tensor([1,2,7])),(2,norm[:-1]),(2,norm.float()),
                          (3,True),(3,0.0),(3,-1e-6),(3,1e-80),(3,float("nan")),(3,float("inf")),
                          (4,x[:,1:4]),(4,w[:3].unsqueeze(0)),(4,out[:,:2]),(4,out.half()),
                          (5,w[:0]),(5,w[:,:16].contiguous()),(5,w.float())):
            params = list(args)
            params[index] = bad
            with self.subTest(index=index), self.assertRaises(ValueError):
                kernel._check_inputs(*params)
        self.assertTrue((out == -3).all())
