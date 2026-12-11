import unittest

import torch
import torch.nn.functional as F

from layer_streaming.kv.api import RequestKVCacheV1
from layer_streaming.kv.errors import KVUnsupportedError
from layer_streaming.kv.runtime import PagedKVRuntime
from layer_streaming.kv_policy import KVPolicy


class PageLocalSDPATest(unittest.TestCase):
    def test_cuda_ragged_batch_request_isolation(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA numerical regression requires CUDA")
        torch.manual_seed(20261205)
        device = torch.device("cuda:0")
        runtime = PagedKVRuntime(
            layer_count=1, num_query_heads=4, num_kv_heads=2,
            head_dim=32, page_count=4, page_size=16,
            dtype=torch.bfloat16, device=device,
            policy=KVPolicy(attention_backend="page_local_sdpa", page_size=16, dtype="bf16"),
            prefill_backend="page_local_sdpa",
        )
        requests = tuple(runtime.create_request(8) for _ in range(4))
        lengths = (1, 2, 3, 4)
        total = sum(lengths)
        key = torch.randn(total, 2, 32, device=device, dtype=torch.bfloat16)
        value = torch.randn_like(key)
        query = torch.randn(total, 4, 32, device=device, dtype=torch.bfloat16)
        try:
            runtime.append(requests, 0, key, value, lengths)
            output = runtime.attend(requests, 0, query, lengths, phase="prefill").output
            with self.assertRaisesRegex(
                KVUnsupportedError, "page_local_sdpa rejected.*multi_page_or_logsumexp"
            ):
                runtime.attend(
                    requests, 0, query, lengths, phase="prefill",
                    return_logsumexp=True,
                )
            cursor = 0
            for length in lengths:
                q = query[cursor:cursor + length].transpose(0, 1)[None]
                k = key[cursor:cursor + length].transpose(0, 1)[None].repeat_interleave(2, dim=1)
                v = value[cursor:cursor + length].transpose(0, 1)[None].repeat_interleave(2, dim=1)
                expected = F.scaled_dot_product_attention(
                    q, k, v, dropout_p=0.0, is_causal=length > 1)
                self.assertTrue(torch.equal(output[cursor:cursor + length],
                                            expected[0].transpose(0, 1)))
                cursor += length
        finally:
            for request in requests:
                runtime.release(request)
            runtime.close()

    def test_page_local_prefill_decode_and_boundary(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA numerical regression requires CUDA")
        torch.manual_seed(20261204)
        device = torch.device("cuda:0")
        runtime = PagedKVRuntime(
            layer_count=1, num_query_heads=4, num_kv_heads=2,
            head_dim=32, page_count=2, page_size=16,
            dtype=torch.bfloat16, device=device,
            policy=KVPolicy(attention_backend="page_local_sdpa", page_size=16, dtype="bf16"),
            prefill_backend="page_local_sdpa",
        )
        cache = RequestKVCacheV1(runtime, runtime.create_request(18))
        keys = []
        values = []
        try:
            for length in (2, 13, 1, 1):
                past = cache.sequence_length()
                q = torch.randn(1, 4, length, 32, device=device, dtype=torch.bfloat16)
                k = torch.randn(1, 2, length, 32, device=device, dtype=torch.bfloat16)
                v = torch.randn_like(k)
                cache.append_only(0, k, v)
                keys.append(k)
                values.append(v)
                if past + length > 16:
                    with self.assertRaisesRegex(
                        KVUnsupportedError, "page_local_sdpa rejected.*multi_page_or_logsumexp"
                    ):
                        cache.attend(
                            0, q, kv_groups=2,
                            position_ids=torch.arange(past, past + length, device=device)[None, :],
                        )
                    continue
                got = cache.attend(
                    0, q, kv_groups=2,
                    position_ids=torch.arange(past, past + length, device=device)[None, :],
                )
                all_k = torch.cat(keys, dim=2).repeat_interleave(2, dim=1)
                all_v = torch.cat(values, dim=2).repeat_interleave(2, dim=1)
                mask = torch.arange(past + length, device=device)[None, :] <= (
                    past + torch.arange(length, device=device)[:, None])
                expected = F.scaled_dot_product_attention(
                    q, all_k, all_v, attn_mask=mask[None, None], dropout_p=0.0)
                self.assertTrue(torch.equal(got, expected), (past, length))
        finally:
            cache.close()
            runtime.close()


if __name__ == "__main__":
    unittest.main()
