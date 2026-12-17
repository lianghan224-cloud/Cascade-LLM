"""CPU-only differential and rejection probes for prepared workload routing."""
from dataclasses import replace
from itertools import product
from unittest import TestCase, mock
import torch
import layer_streaming.kv.execution as execution
from layer_streaming.attention.paged import classify_paged_workload, PagedWorkload
from tests import test_orca_paged_contract as f


class IndependentP0(TestCase):
    def test_ragged_boundary_matrix(self):
        rows = list(product((1, 2, 4, 5), (0, 1, 9)))
        for (a, p), (b, r) in product(rows, repeat=2):
            batch = f._batch((a, b), (a+p, b+r))
            full = not (p or r)
            decode = not full and a == b == 1
            expected = ('full_prefill' if full else 'chunked_prefill'
                        if a > 4 or b > 4 else 'short_suffix')
            self.assertEqual(classify_paged_workload(batch, 'prefill').value, expected)
            self.assertEqual(classify_paged_workload(batch).value,
                             'decode' if decode else expected)
            for kind in PagedWorkload:
                if kind.value == expected or (decode and kind.value == 'decode'):
                    self.assertIs(classify_paged_workload(batch, kind), kind)
                else:
                    with self.assertRaises(ValueError):
                        classify_paged_workload(batch, kind)

    def test_device_rejects_partial_metadata_after_success(self):
        backend = f._Backend()
        dispatch = f._dispatcher(backend)
        good = f._request()
        dispatch.execute_device(good, phase='decode')
        summary = dispatch.routing_summary()
        for q, s in ((None, (25,)), ((1,), None), (None, None), ((1,), (1,)),
                     ((True,), (25,)), ((1,), (False,)), ((1,), (25.0,))):
            batch = replace(good.batch_view)
            # Simulate a malformed external ABI producer independently of BatchView validation.
            object.__setattr__(batch, "host_query_lengths", q)
            object.__setattr__(batch, "host_sequence_lengths", s)
            with self.assertRaises((TypeError, ValueError)):
                dispatch.execute_device(replace(good, batch_view=batch), phase='decode')
            self.assertEqual(backend.calls, 1)
            self.assertEqual(dispatch.routing_summary(), summary)

    def test_preparation_order_and_rejection(self):
        fixture = f.active_fixtures.ActiveTierRuntimeTest()
        runtime = fixture.make_runtime(tiered=True)
        self.addCleanup(runtime.close)
        state = runtime.create_request(16)
        runtime.append((state,), 0, *fixture.payload(0, 0, 6), (6,))
        prepare = runtime.prepare_batch
        events = []
        def prepared(*args, **kwargs):
            view = prepare(*args, **kwargs)
            events.append(('prepare', id(view)))
            return view
        def classify(view, **kwargs):
            events.append(('classify', id(view)))
            return classify_paged_workload(view, **kwargs)
        with mock.patch.object(runtime, 'prepare_batch', side_effect=prepared), \
             mock.patch.object(execution, 'classify_paged_workload', side_effect=classify), \
             mock.patch.object(runtime.selection, 'select', side_effect=AssertionError) as select, \
             mock.patch.object(runtime.active_tier, 'begin_hot_cache_execution',
                               side_effect=AssertionError) as guard:
            for count, phase in ((6, 'decode'), (1, 'full-prefill'), (5, 'short_suffix'),
                                 (4, 'chunked_prefill'), (1, 'decode '), (1, 0)):
                events.clear()
                query = torch.zeros(count, fixture.query_heads, fixture.head_dim)
                with self.assertRaises(ValueError):
                    runtime.attend((state,), 0, query, iter([count]), phase=phase)
                self.assertEqual([e[0] for e in events], ['prepare', 'classify'])
                self.assertEqual(events[0][1], events[1][1])
                select.assert_not_called()
                guard.assert_not_called()
        source = [1]
        batch = prepare((state,), source, 0)
        source[0] = 6
        batch.query_lengths.fill_(6)
        batch.sequence_lengths.fill_(1)
        self.assertEqual((batch.host_query_lengths, batch.host_sequence_lengths), ((1,), (6,)))
        self.assertIs(classify_paged_workload(batch), PagedWorkload.DECODE)
