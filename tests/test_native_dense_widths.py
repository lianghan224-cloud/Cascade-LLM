"""CPU BF16 model/scheduler receipts, independent serial owner histories and context limits."""
from contextlib import contextmanager
import json
from unittest import TestCase

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from layer_streaming import ContinuousBatchScheduler, Llama31DecodeExecutor, SamplingConfig
from layer_streaming.kv import PagedKVRuntime
from layer_streaming.kv.api import RequestKVCacheV1
from tests.test_tiny_ragged_batch_e2e import ResidentCPUModelRuntime, ResidentWeights


def pool():
    return PagedKVRuntime(layer_count=2, num_query_heads=4, num_kv_heads=2, head_dim=4,
        page_count=32, page_size=16, device="cpu", dtype=torch.bfloat16, allow_reference=True)


def model():
    config = LlamaConfig(hidden_size=16, intermediate_size=32, num_attention_heads=4,
        num_key_value_heads=2, num_hidden_layers=2, vocab_size=64, max_position_embeddings=132)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(2471)
        weights = ResidentWeights(LlamaForCausalLM(config).bfloat16().eval().state_dict())
    return config, weights


@contextmanager
def scheduled(config, weights):
    with pool() as kv, torch.inference_mode():
        ex = Llama31DecodeExecutor(config, weights, kv_cache=kv, top_k=3, requestwise_linear=True)
        rt = ResidentCPUModelRuntime(weights)
        scheduler = ContinuousBatchScheduler(kv, ex, rt, max_active=10, max_batch_size=10,
            prefill_chunk_tokens=64, require_explicit_phase=True, max_context_tokens=132)
        try:
            yield scheduler
        finally:
            scheduler.close()
            ex.close()


def serial(config, weights, prompt):
    """Independent allocator, unbatched adapter, complete prompt, then greedy continuation."""
    rows = []
    with pool() as kv, torch.inference_mode():
        cache = RequestKVCacheV1(kv, kv.create_request(132))
        ex = Llama31DecodeExecutor(config, weights, kv_cache=cache, top_k=3)
        rt = ResidentCPUModelRuntime(weights)
        for i in range(3):
            ids = prompt if i == 0 else [int(rows[-1].argmax())]
            state = ex.begin(torch.tensor([ids]))
            rows.append(ex.finish(rt.run(ex, state)).logits[0, -1].clone())
        cache.close()
        ex.close()
    return torch.stack(rows)


class DynamicWidths(TestCase):
    def check_drain(self, s):
        self.assertFalse(s.active or s.queued or s.requests)
        kv = s.kv_runtime
        kv.quiesce()
        self.assertEqual(len(kv.request_table), 0)
        self.assertEqual(kv.page_pool.allocated_pages, 0)
        self.assertEqual(kv.profile_stats()["total_pin_count"], 0)

    def test_serial_logits_per_owner_across_widths_order_and_id_reuse(self):
        config, weights = model()
        prompts = {101+i: tuple((3*j+7*i+1)%63 for j in range(1+2*i)) for i in range(10)}
        expected = {rid: serial(config, weights, ids) for rid, ids in prompts.items()}
        previous = {}
        events = []
        completed = []
        consumers = []
        with scheduled(config, weights) as s:
            def consumer(key, owners, m):
                consumers.append((key, owners, m))

            def observe(rows):
                m = s.executor.kv_cache.work_item_meta
                self.assertEqual(rows.shape, (1, m.width, 64))
                self.assertEqual(len(s.active), m.width)
                self.assertEqual(len(consumers), config.num_hidden_layers * 7 * m.width)
                self.assertEqual([(ids, count) for _, ids, count in consumers],
                    [((rid,), q) for rid, q in zip(m.request_ids, m.query_lengths)] * (config.num_hidden_layers*7))
                events.append(dict(phase=m.phase, active=len(s.active), selected=m.request_ids, starts=m.starts,
                                   lengths=m.query_lengths, gemm_m=[count for _, _, count in consumers[:m.width]],
                                   weight_consumers=len(consumers)))
                consumers.clear()
                for rid, row in zip(m.request_ids, rows[0], strict=True):
                    actual[rid].append(row.detach().clone())
            s.executor.logits_observer = observe
            s.executor.set_weight_consumer_observer(consumer)
            for n in (1, 2, 3, 5, 7, 9, 10, 10):
                order = tuple(prompts)[:n]
                if n == 10 and 110 in previous:
                    order = order[::-1]
                actual = {rid: [] for rid in order}
                for rid in order:
                    s.submit(rid, prompts[rid], SamplingConfig(top_k=3, max_new_tokens=3))
                for i in range(3):
                    result = s.step()
                    self.assertEqual(tuple(result), order)
                    self.assertEqual(events[-1]["phase"], "prefill" if i == 0 else "decode")
                    self.assertEqual(events[-1]["selected"], order)
                    self.assertEqual(len(s.active), n if i < 2 else 0)
                for rid in order:
                    req = s.requests[rid]
                    self.assertEqual(req.status, "finished")
                    self.assertTrue(torch.equal(torch.stack(actual[rid]), expected[rid]))
                    self.assertEqual(req.generated, expected[rid].argmax(-1).tolist())
                    self.assertNotEqual(req.state._generation, previous.get(rid))
                    previous[rid] = req.state._generation
                    completed.append(rid)
                    s.retire(rid)
                self.check_drain(s)
            self.assertEqual(s.model_runtime.calls, len(events))
        observed_rows = sum(len(e["selected"]) for e in events)
        self.assertEqual(observed_rows, 3*len(completed))
        print("CPU_DENSE_WIDTHS", json.dumps(dict(seed=2471, events=events, complete_rows=observed_rows,
                                               finished=completed,
                                               serial="bitwise", device="cpu")))

    def test_context_reservation_and_real_64_64_1_prefill(self):
        config, weights = model()
        prompt = tuple(1 + i%60 for i in range(129))
        control = serial(config, weights, prompt)
        generation = SamplingConfig(top_k=3, max_new_tokens=3)
        with scheduled(config, weights) as s:
            with self.assertRaisesRegex(ValueError, "context"):
                s.submit(18, prompt+(17,), generation)
            self.check_drain(s)
            s.submit(18, prompt, generation)
            seen, rows = [], []
            def capture(x):
                meta = s.executor.kv_cache.work_item_meta
                seen.append((meta.phase, meta.starts[0], meta.query_lengths[0]))
                rows.append(x[0, 0].clone())
            s.executor.logits_observer = capture
            for _ in range(5):
                s.step()
            self.assertEqual(seen, [("prefill", 0, 64), ("prefill", 64, 64), ("prefill", 128, 1),
                                    ("decode", 129, 1), ("decode", 130, 1)])
            self.assertTrue(torch.equal(torch.stack(rows[2:]), control))
            self.assertEqual(s.requests[18].generated, control.argmax(-1).tolist())
            self.assertEqual(s.retire(18), "finished")
            self.check_drain(s)
            print("CPU_DENSE_CONTEXT", json.dumps(dict(reserved=132, rejected=133, events=seen)))

    def test_consumer_failure_after_commit_isolated_then_retry_same_ids(self):
        config, weights = model()
        prompts = {7: (3, 4), 2: (5, 9, 7)}
        generation = SamplingConfig(top_k=3, max_new_tokens=3)
        with scheduled(config, weights) as s:
            def fail(key, owners, m):
                if key == "model.layers.1.mlp.down_proj.weight" and owners == (2,):
                    self.assertEqual(m, 3)
                    self.assertEqual([st.sequence_length for st in s.executor.kv_cache.states], [2, 3])
                    raise RuntimeError("failed last weight consumer")
            for rid, ids in prompts.items():
                s.submit(rid, ids, generation)
            s.executor.set_weight_consumer_observer(fail)
            with self.assertRaisesRegex(RuntimeError, "last weight consumer"):
                s.step()
            for rid in prompts:
                self.assertFalse(s.requests[rid].generated)
                self.assertEqual(s.retire(rid), "cancelled")
            self.check_drain(s)
            s.executor.set_weight_consumer_observer(None)
            for rid, ids in prompts.items():
                s.submit(rid, ids, generation)
            for _ in range(3):
                s.step()
            for rid, ids in prompts.items():
                self.assertEqual(s.requests[rid].generated, serial(config, weights, ids).argmax(-1).tolist())
                self.assertEqual(s.retire(rid), "finished")
            self.check_drain(s)
