"""First token uses prefill even when its query length is one."""

from types import SimpleNamespace
import unittest

import torch

from layer_streaming.attention.paged.routing import (
    PagedWorkload,
    classify_paged_workload,
)
from layer_streaming.kv.api import RequestKVCacheV1


class FirstTokenPrefillTest(unittest.TestCase):
    def test_paged_shape_routing_distinguishes_first_token(self):
        batch = SimpleNamespace(
            query_lengths=torch.tensor([1]),
            sequence_lengths=torch.tensor([1]),
        )
        request = SimpleNamespace(batch_view=batch)
        self.assertEqual(classify_paged_workload(request), PagedWorkload.FULL_PREFILL)
        batch.sequence_lengths = torch.tensor([2])
        self.assertEqual(classify_paged_workload(request), PagedWorkload.DECODE)

    def test_request_adapter_passes_prefill_then_decode_phase(self):
        class Runtime:
            num_query_heads = 1
            num_kv_heads = 1

            def __init__(self):
                self.phases = []

            def append(self, states, layer, key, value, query_lengths):
                del layer, key, value
                states[0].sequence_length += query_lengths[0]
                return (None,)

            def attend(self, states, layer, query, lengths, **kwargs):
                del states, layer, query, lengths
                self.phases.append(kwargs["phase"])
                return SimpleNamespace(output=torch.zeros(1, 1, 2))

        state = SimpleNamespace(sequence_length=0, pending_append=None)
        runtime = Runtime()
        cache = RequestKVCacheV1(runtime, state)
        tensor = torch.zeros(1, 1, 1, 2)
        for position in (0, 1):
            cache.append_only(0, tensor, tensor)
            cache.attend(0, tensor, position_ids=torch.tensor([[position]]))
        self.assertEqual(runtime.phases, ["prefill", "decode"])


if __name__ == "__main__":
    unittest.main()
