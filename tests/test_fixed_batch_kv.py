"""Equal-length batches match serial paged attention on CPU."""

import unittest

import torch

from layer_streaming.kv import FixedBatchKVCache, PagedKVRuntime, RequestKVCacheV1


def runtime(page_count):
    return PagedKVRuntime(
        layer_count=1, num_query_heads=2, num_kv_heads=1, head_dim=4,
        page_count=page_count, page_size=16, dtype=torch.float16,
        device="cpu", allow_reference=True,
    )


class FixedBatchKVTest(unittest.TestCase):
    def test_batch_sizes_match_serial_prefill_and_decode(self):
        for batch_size in (1, 2, 4, 8):
            with self.subTest(batch_size=batch_size), runtime(batch_size) as batched:
                states = [batched.create_request(4) for _ in range(batch_size)]
                cache = FixedBatchKVCache(batched, states)
                serial = []
                for _ in range(batch_size):
                    owner = runtime(1)
                    serial.append((owner, RequestKVCacheV1(owner, owner.create_request(4))))
                try:
                    for step, token_count in enumerate((2, 1)):
                        generator = torch.Generator().manual_seed(100 + step)
                        key = torch.randn(batch_size, 1, token_count, 4, generator=generator).half()
                        value = torch.randn(batch_size, 1, token_count, 4, generator=generator).half()
                        query = torch.randn(batch_size, 2, token_count, 4, generator=generator).half()
                        positions = torch.arange(step * 2, step * 2 + token_count).expand(batch_size, -1)
                        cache.append_only(0, key, value)
                        actual = cache.attend(0, query, kv_groups=2, position_ids=positions)
                        expected = []
                        for index, (_, one) in enumerate(serial):
                            one.append_only(0, key[index:index + 1], value[index:index + 1])
                            expected.append(one.attend(
                                0, query[index:index + 1], kv_groups=2,
                                position_ids=positions[index:index + 1],
                            ))
                        torch.testing.assert_close(actual, torch.cat(expected), atol=1e-3, rtol=1e-3)
                finally:
                    cache.close()
                    for owner, one in serial:
                        one.close()
                        owner.close()
                self.assertEqual(batched.page_pool.allocated_pages, 0)


if __name__ == "__main__":
    unittest.main()
