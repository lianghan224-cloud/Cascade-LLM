"""R6 CPU-only split-half and placement oracles. No driver or kernel mocks."""
import hashlib
from unittest import TestCase
from unittest.mock import patch

import torch

from layer_streaming import dense_fusion
from layer_streaming.attention.paged.native_varlen_research import PREFILL, SDPA
from layer_streaming.batch_schedule import WorkItemMeta
from layer_streaming.kv import PagedKVRuntime, RaggedBatchKVCache
from layer_streaming.kv.errors import KVLifecycleError, KVUnsupportedError
from layer_streaming.kv.rope_kv import append_rotary, capture_rope_inputs, cpu_reference, cpu_rotary
from layer_streaming.kv.rope_kv_source import (
    ROPE_KV_SOURCE, ROPE_KV_SYMBOLS, rope_kv_identity, rope_kv_workspace,
)
from layer_streaming.providers.generic_cuda.nvrtc import compile_options
from tests.test_bucketed_kv import grouped


def operands(heads=4, kv=2, dim=8, page=16, qwen=False):
    # One cached suffix crosses a page. The second owner starts at zero.
    pos = torch.tensor([page-1, page, page+1, 0, 1, 2, 3])
    n = len(pos)
    g = torch.Generator().manual_seed(61)
    x = torch.randn(n, heads+2*kv, dim, generator=g).bfloat16()
    q, k, v = x.split((heads, kv, kv), dim=1)
    if qwen:
        def norm(t):
            u = t.float()
            return (u * (u.square().mean(-1, keepdim=True)+1e-6).rsqrt()).bfloat16().contiguous()
        q, k = norm(q), norm(k)
    # Distinct frequencies in the second half also catch accidental reuse
    # of a first-half sample when the model supplies a full-width table.
    angles = pos[:, None] * torch.linspace(.001, 1, dim)
    cos, sin = (f(angles).unsqueeze(0).bfloat16() for f in (torch.cos, torch.sin))
    pages = torch.tensor([3, 1, 1, 4, 4, 4, 4], dtype=torch.int32)
    offsets = torch.tensor([page-1, 0, 1, 0, 1, 2, 3], dtype=torch.int32)
    pools = [torch.full((5, kv, page, dim), v, dtype=torch.bfloat16) for v in (-7, -11)]
    return [q, k, v, cos, sin, pages, offsets, *pools]


def oracle(t, cos, sin):
    left, right = t.float().chunk(2, -1)
    a, b = cos[0, :, None].float().chunk(2, -1)
    c, d = sin[0, :, None].float().chunk(2, -1)
    def pair(x, y):
        return (x.bfloat16().float() + y.bfloat16().float()).bfloat16()
    return torch.cat((pair(left*a, -right*c), pair(right*b, left*d)), dim=-1)


class RopeKV(TestCase):
    def test_exact_bf16_rounds_mha_gqa_mqa_split_and_norm_inputs(self):
        for h, kv, d in ((4, 1, 8), (4, 4, 16), (6, 2, 16), (32, 8, 128)):
            for page, qwen in ((16, False), (32, True)):
                with self.subTest(h=h, kv=kv, d=d, page=page, qwen=qwen):
                    q,k,v,c,s,p,o,kp,vp = operands(h, kv, d, page, qwen)
                    actual_q, actual_k = cpu_reference(q,k,v,c,s,p,o,kp,vp)
                    ref_q, ref_k = oracle(q,c,s), oracle(k,c,s)
                    self.assertTrue(torch.equal(actual_q.view(torch.int16), ref_q.view(torch.int16)))
                    self.assertTrue(torch.equal(actual_k.view(torch.int16), ref_k.view(torch.int16)))
                    for pool, source, sentinel in ((kp,ref_k,-7), (vp,v,-11)):
                        expected = torch.full_like(pool, sentinel)
                        for i, (block, slot) in enumerate(zip(p.tolist(), o.tolist())):
                            expected[block,:,slot,:] = source[i]
                        self.assertTrue(torch.equal(pool.view(torch.int16), expected.view(torch.int16)))

    def test_no_float_accumulation_shortcut_or_source_overwrite(self):
        q,k,v,c,s,p,o,kp,vp = operands(32,8,128)
        before = [t.clone() for t in (q,k,v,c,s)]
        rotated, _ = cpu_rotary(q,k,c,s)
        a,b = q.float().chunk(2,dim=-1)
        fused = (q.float()*c.transpose(0,1).float() +
                 torch.cat((-b,a),dim=-1)*s.transpose(0,1).float()).bfloat16()
        self.assertTrue((rotated != fused).any())
        self.assertTrue(all(torch.equal(t, old) for t,old in zip((q,k,v,c,s),before)))

    def test_bad_final_slot_layout_and_overlap_leave_both_pools_untouched(self):
        full = operands()
        q,k,v,c,s,p,o,kp,vp = full
        for index, bad in ((5,p.long()), (5,p.clone().index_fill_(0, torch.tensor([6]), 5)),
                           (6,torch.tensor([15,0,1,0,1,2,2],dtype=torch.int32)),
                           (6,torch.tensor([15,0,1,0,1,2,16],dtype=torch.int32)),
                           (0,q.float()), (0,torch.cat((q,q),-1)[:,:,::2]),
                           (1,k[:,:1]), (3,c[:,:,:4]), (4,s.float()), (8,kp),
                           (0,kp.reshape(-1)[:q.numel()].view(q.shape))):
            args = list(full)
            args[index] = bad
            with self.subTest(index=index), self.assertRaises(ValueError):
                cpu_reference(*args)
            self.assertTrue((kp==-7).all() and (vp==-11).all())

    def test_only_explicit_native_route_may_mutate_kv(self):
        with PagedKVRuntime(1,4,2,8,4,16,dtype=torch.bfloat16,device="cpu",allow_reference=True) as r:
            row = r.create_request(16)
            cache = RaggedBatchKVCache(r,(row,))
            cache.work_item_meta = WorkItemMeta.capture("prefill",(row,),(7,))
            cache.use_sdpa_projection = True
            cache.set_work_item((7,))
            pos = cache.create_work_positions(torch.device("cpu"))
            q,k,v = operands()[:3]
            bhtd = tuple(t.transpose(0,1).unsqueeze(0) for t in (q,k,v))
            def forbidden(*args):
                raise AssertionError("non-SM89 route reached the model")
            for names in ((), ("rope_kv",)):
                with dense_fusion.fusion_scope(names), capture_rope_inputs(forbidden):
                    with self.assertRaises(KVUnsupportedError):
                        append_rotary(cache,0,*bhtd,forbidden,pos)
                    with self.assertRaises(KVLifecycleError):
                        r.append((row,),0,k,v,(7,),_rotary=object())
                    self.assertEqual((row.sequence_length, row.pending_append, r.page_pool.allocated_pages),
                                     (0,None,0))
            with self.assertRaises(TypeError), capture_rope_inputs(None):
                pass

    def test_writer_methods_kernel_identity_and_workspace(self):
        p = grouped()
        registry = p.registry()
        writer = registry.get(SDPA).kv_kernel_backend
        p.verify_registry(registry, SDPA, PREFILL)
        for name in ("append_rotary_kv", "_rope_module"):
            with patch.object(writer,name,None), self.assertRaisesRegex(ValueError,"writer"):
                p.verify_registry(registry, SDPA, PREFILL)
        info = rope_kv_identity()
        self.assertEqual((info["name"],), ROPE_KV_SYMBOLS)
        self.assertEqual(info["source_sha256"], hashlib.sha256(ROPE_KV_SOURCE.encode()).hexdigest())
        self.assertEqual(info["options_sha256"],
                         hashlib.sha256(b"\0".join(compile_options("sm89"))).hexdigest())
        self.assertEqual(ROPE_KV_SOURCE.count("__global__"), 1)
        for arch in ("sm80","sm86","sm90",None):
            with self.assertRaises(ValueError):
                rope_kv_identity(arch)
        for mirror in (False,True):
            parts = rope_kv_workspace(192,32,8,128,mirror=mirror)
            total = parts.pop("total_bytes")
            self.assertEqual(total,sum(parts.values()))
            self.assertEqual(total,192*(2*128*(32+16+2+32+8*mirror)+16))
        for args in ((0,4,1,8),(1,4,3,8),(True,4,1,8),(1,4,1,7),(1,65535,1,8)):
            with self.assertRaises(ValueError):
                rope_kv_workspace(*args)
