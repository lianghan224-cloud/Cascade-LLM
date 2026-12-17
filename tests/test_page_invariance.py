"""CPU GQA equivalence across two physical page sizes."""
import unittest

import torch

from tests import test_active_tier_runtime as fixtures


def paged(q, k, v, page_size):
    f = fixtures.ActiveTierRuntimeTest()
    f.page_size, f.head_dim, f.query_heads, f.kv_heads = page_size, 128, 4, 1
    r = f.make_runtime(False, dtype=q.dtype)
    outputs, normalizers = [], []
    try:
        state = r.create_request(len(q))
        start = 0
        for end in (16, 17, 32, 33, 35, 64, 65, 96, 97):
            n = end - start
            for layer in range(f.layers):
                r.append((state,), layer, k[start:end], v[start:end], (n,))
            result = r.attend((state,), 0, q[start:end], (n,),
                              return_logsumexp=True)
            outputs.append(result.output.clone())
            normalizers.append(result.logsumexp.clone())
            start = end
        return torch.cat(outputs), torch.cat(normalizers)
    finally:
        r.close()


class PageInvarianceTest(unittest.TestCase):
    def test_reference_gqa_page_invariance(self):
        for dtype in (torch.bfloat16, torch.float16):
            for seed in (77, 1229):
                gen = torch.Generator(device="cpu").manual_seed(seed)
                k, v, q = (torch.randn(97, heads, 128, generator=gen).to(dtype)
                           for heads in (1, 1, 4))
                scores = (q.double().transpose(0, 1) @ k[:, 0].double().T) / (128 ** .5)
                scores.masked_fill_(torch.ones(97, 97, dtype=torch.bool).triu(1), -torch.inf)
                oracle = (scores.softmax(-1) @ v[:, 0].double()).transpose(0, 1)
                lse = scores.logsumexp(-1).T
                small, large = (paged(q, k, v, size) for size in (16, 32))
                for size, (y, z) in ((16, small), (32, large)):
                    with self.subTest(seed=seed, dtype=dtype, page=size):
                        self.assertEqual(y.dtype, dtype)
                        self.assertEqual(z.dtype, torch.float32)
                        torch.testing.assert_close(y.double(), oracle, atol=2e-6,
                                                   rtol=torch.finfo(dtype).eps)
                        torch.testing.assert_close(z.double(), lse, atol=2e-6, rtol=1e-6)
                for name, a, b in zip(("output", "logsumexp"), small, large):
                    with self.subTest(seed=seed, dtype=dtype, field=name):
                        bits = torch.int32 if a.dtype == torch.float32 else torch.int16
                        neq = a.contiguous().view(bits) != b.contiguous().view(bits)
                        self.assertFalse(neq.any().item(), "unequal={} maxabs={}".format(
                            neq.sum().item(), (a.double() - b.double()).abs().max().item()))


if __name__ == "__main__":
    unittest.main()
