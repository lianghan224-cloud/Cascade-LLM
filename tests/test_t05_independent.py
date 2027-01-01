"""T05 independent CPU reference, real CPU SDPA and synthetic CUDA receipt negatives.

No device discovery or CUDA activity. Only the synthetic receipt tests run
without PyTorch. Live operator checks use the actual product implementation.
"""
from copy import deepcopy
from dataclasses import dataclass, replace
from itertools import accumulate
import math
import random
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools import t05_attention_proof as proof


# Fixed, hand-specified schedules. No product planner or physical capture is
# called to create these synthetic records. Their purpose is rejection tests.
def _fixture(decode=False):
    if decode:
        tick, phase, owners = 1, "decode", [3, 29, 17]
        q, s, workspace = [1, 1, 1], [16, 17, 33], 322739
        buckets = [([0, 1], "suffix"), ([2], "none")]
    else:
        tick, phase, owners = 0, "prefill", [17, 3, 29]
        q = s = [32, 15, 16]
        workspace = 438656
        buckets = [([1, 2], "causal"), ([0], "causal")]
    row = dict(tick=tick, phase=phase, page_size=16, owners=owners, request_ids=owners.copy(), q_lengths=q.copy(),
               input_lengths=q.copy(), sequence_lengths=s.copy(), attention_mode="bucketed_sdpa",
               positions=[list(range(y-x, y)) for x, y in zip(q, s)],
               start_positions=[y-x for x, y in zip(q, s)], operands=[], sdpa_events=[],
               leaf_events=[], operand_checks=[], inverse_checks=[])
    for layer in range(2):
        row["inverse_checks"].append(dict(layer=layer, matches=[True, True, True]))
        for indices, kind in buckets:
            ids = [owners[i] for i in indices]
            a, b = [q[i] for i in indices], [s[i] for i in indices]
            n, t, length = len(ids), max(a), max(b)
            qkv = [[n, 4, size, 16] for size in (t, length, length)]
            mask = [n, 1, t, length] if kind == "suffix" else None
            live = sum(4*x*y for x, y in zip(a, b))
            valid = sum(sum(4*j for j in range(y-x+1, y+1)) for x, y in zip(a, b))
            full = n*4*t*length
            backend = "efficient" if mask else "flash"
            row["operands"].append(dict(layer=layer, leaf="bucketed_gather_sdpa", owners=ids.copy(),
                verified=True, phase=phase, indices=indices.copy(), owner_ids=ids.copy(), q_lengths=a, kv_lengths=b,
                positions=[y-x for x, y in zip(a, b)], batch_size=n, qkv=deepcopy(qkv), q_shape=qkv[0].copy(),
                k_shape=qkv[1].copy(), v_shape=qkv[2].copy(), output_shape=qkv[0].copy(), groups=2,
                mask_shape=mask, mask_kind=kind, is_causal=kind == "causal", scale=0.25, backend=backend,
                dropout_p=0.0, enable_gqa=False, q_padding_tokens=n*t-sum(a), kv_padding_tokens=n*length-sum(b),
                logical_score_elements=live, valid_score_elements=valid, physical_score_elements=full,
                extra_score_elements=full-live, kv_gather_bytes=128*n*length, gqa_expansion_bytes=256*n*length,
                mask_bytes=2*n*t*math.ceil(length/8)*8 if mask else 0, workspace_bytes=workspace))
            op = "aten::_scaled_dot_product_" + backend + "_attention"
            row["sdpa_events"].append(dict(layer=layer, qkv=deepcopy(qkv), mask=list(mask or [])))
            row["leaf_events"].append(dict(layer=layer, op=op, shapes=deepcopy(qkv), sdpa_input=deepcopy(qkv)))
            if not mask:
                row["leaf_events"].append(dict(layer=layer, op="aten::_flash_attention_forward",
                    shapes=[[n, size, 4, 16] for size in (t, length, length)] + [[], []],
                    flash_parent=True, sdpa_input=deepcopy(qkv)))
            row["operand_checks"].append(dict(layer=layer, owners=ids.copy(), matches=[[True]*4 for _ in ids]))
    return row


class ProofReplay(unittest.TestCase):
    geometry = (4, 2, 16)

    def test_synthetic_schedules_and_permuted_owners(self):
        rows = [_fixture(), _fixture(True)]
        self.assertEqual(proof.verify_steps(rows, 2, self.geometry), [[[2, 1], [2, 1]]]*2)
        # Flash may be observed with or without its nested implementation.
        r = rows[0]
        r["leaf_events"] = [x for x in r["leaf_events"] if "flash_parent" not in x]
        self.assertEqual(proof.verify_tick(r, 1, self.geometry), [2, 1])

    def test_reject_missing_repeated_unbound_and_reordered_evidence(self):
        for stream in ("operands", "operand_checks", "inverse_checks", "sdpa_events", "leaf_events"):
            for op in ("missing", "extra", "layer", "reorder", "bool"):
                with self.subTest(stream=stream, change=op):
                    row = _fixture()
                    items = row[stream]
                    if op == "missing":
                        items.pop(0)
                    elif op == "extra":
                        items.append(deepcopy(items[-1]))
                    elif op == "reorder":
                        items.reverse()
                    else:
                        items[0]["layer"] = False if op == "bool" else 2
                    with self.assertRaises(ValueError):
                        proof.verify_steps([row], 2, self.geometry)

    def test_reject_individual_changes_to_actual_operations(self):
        # Keep logical schedule and reported successful flags unchanged.
        for path, wrong in [
            (("attention_mode",), "requestwise"), (("page_size",), 8), (("input_lengths", 1), True),
            (("owners", 1), 17), (("sequence_lengths", 2), 32), (("q_lengths", 0), 2),
            (("positions", 0, 0), 14), (("start_positions", 0), 17),
            (("sdpa_events", 0, "qkv", 1, 2), 18), (("sdpa_events", 0, "mask"), []),
            (("leaf_events", 0, "op"), "aten::_scaled_dot_product_attention_math"),
            (("leaf_events", 0, "sdpa_input", 0, 0), 1), (("leaf_events", 0, "shapes", 2, 3), 32),
            (("leaf_events", 2, "flash_parent"), False), (("leaf_events", 2, "shapes", 3), [3]),
            (("operand_checks", 0, "owners"), [29, 3]), (("inverse_checks", 0, "matches", 1), False),
            (("operand_checks", 0, "matches", 0, 3), 1),
        ] + [(("operand_checks", 0, "matches", 1, j), False) for j in range(4)]:
            with self.subTest(path=path):
                row = _fixture(True)
                item = row
                for key in path[:-1]:
                    item = item[key]
                item[path[-1]] = wrong
                with self.assertRaises(ValueError):
                    proof.verify_tick(row, 0, self.geometry)

    def test_reject_forged_coverage_cost_scale_and_gqa(self):
        for key, invalid in dict(indices=[1, 0], owner_ids=[3, 3], owners=[3, 3], phase="prefill",
                                 groups=1, mask_kind="none", scale=float("nan"), backend="cpu",
                                 positions=[15, 15], q_lengths=[1, 2], kv_lengths=[16, 16],
                                 is_causal=True, verified=1, dropout_p=0.1, enable_gqa=True, fallback=True,
                                 mask_shape=None, mask_bytes=68, q_padding_tokens=False, kv_padding_tokens=0,
                                 output_shape=[1, 4, 1, 16], q_shape=[2, 4, 1, 8], k_shape=[2, 2, 17, 16],
                                 v_shape=[2, 4, 1, 16], qkv=[], batch_size=1, workspace_bytes=1,
                                 gqa_expansion_bytes=0, kv_gather_bytes=0, physical_score_elements=0,
                                 logical_score_elements=0, extra_score_elements=0, valid_score_elements=0).items():
            with self.subTest(key=key):
                row = _fixture(True)
                row["operands"][0][key] = invalid
                with self.assertRaises(ValueError):
                    proof.verify_tick(row, 0, self.geometry)
        duplicate = [_fixture(), _fixture(True), _fixture(True)]
        duplicate[-1]["tick"] = 2
        with self.assertRaisesRegex(ValueError, "gap or overlap"):
            proof.verify_steps(duplicate, 2, self.geometry)
        for geometry in ((4, 3, 16), (4, True, 16), (4, 2, 32), (8, 4, 16)):
            with self.assertRaises(ValueError):
                proof.verify_tick(_fixture(), 0, geometry)


@dataclass(frozen=True)
class Example:
    owner: int
    q: object
    k: object
    v: object


def _examples(sizes, queries, geometry, dtype, seed):
    import torch
    h, kv, d = geometry
    gen = torch.Generator(device="cpu").manual_seed(seed)

    def samples(count, heads, bias=0.0):
        values = torch.randn(count, heads, d, dtype=torch.float64, generator=gen)
        return (0.65*values + bias).to(dtype)

    return [Example(113 + 23*i, samples(n, h), samples(s, kv), samples(s, kv, 0.1*i))
            for i, (s, n) in enumerate(zip(sizes, queries, strict=True))]


def _oracle(example, scale):
    """FP64 stable causal softmax from *logical* inputs, without page or SDPA helpers."""
    import torch
    query, key, value = (t.double() for t in (example.q, example.k, example.v))
    n, h, _ = query.shape
    end, kv, _ = key.shape
    head_map = [head*kv//h for head in range(h)]
    keys = key[:, head_map].permute(1, 2, 0)
    values = value[:, head_map].transpose(0, 1)
    columns = torch.arange(end)
    blocks = []
    for first in range(0, n, 32):
        part = query[first:first+32]
        positions = end - n + first + torch.arange(len(part))
        scores = torch.bmm(part.transpose(0, 1), keys) * scale
        scores.masked_fill_(columns[None, :] > positions[:, None], -math.inf)
        weights = torch.exp(scores - scores.amax(dim=-1, keepdim=True))
        weights /= weights.sum(dim=-1, keepdim=True)
        blocks.append(torch.bmm(weights, values).transpose(0, 1))
    return torch.cat(blocks)


def _scatter(examples, *, fill=math.nan, seed=9019):
    """Start with logical per-owner KV, then scatter across unrelated odd-numbered pages."""
    import torch
    from layer_streaming.attention.paged.abi import PagedAttentionInput
    from layer_streaming.kv.batch_state import PagedBatchView
    from layer_streaming.kv.page_view import SelectedPageView
    from layer_streaming.kv.slot_mapping import SlotMapping

    page = 16
    lengths = tuple(len(e.k) for e in examples)
    qs = tuple(len(e.q) for e in examples)
    counts = [(n+page-1)//page for n in lengths]
    n_pages = sum(counts)
    ids = list(range(1, 2*n_pages+1, 2))
    random.Random(seed).shuffle(ids)
    h = examples[0].q.shape[1]
    kv, d = examples[0].k.shape[1:]
    key, value = (examples[0].k.new_full((2*n_pages+1, kv, page, d), fill) for _ in range(2))
    logical, valid, rows, slots, offsets, positions = [], [], [], [], [], []
    for example, s, n, blocks in zip(examples, lengths, qs, counts):
        pages = []
        for block in range(blocks):
            physical, start = ids[len(logical)], block*page
            size = min(page, s-start)
            logical.append(block)
            valid.append(size)
            pages.append((physical, block, size))
            for pool, dense in ((key, example.k), (value, example.v)):
                pool[physical, :, :size].copy_(dense[start:start+size].transpose(0, 1))
        for pos in range(s-n, s):
            slots.append(pages[pos//page][0])
            offsets.append(pos % page)
            positions.append(pos)
        rows.append(SimpleNamespace(pages=tuple(pages), visible_length=s, query_length=n))

    def ints(numbers):
        return torch.tensor(list(numbers), dtype=torch.int32)

    batch = PagedBatchView(
        request_ids=tuple(e.owner for e in examples), query_indptr=ints(accumulate((0, *qs))),
        block_table_indptr=ints(accumulate((0, *counts))), flat_block_table=ints(ids),
        flat_logical_block_ids=ints(logical), flat_page_valid_tokens=ints(valid),
        sequence_lengths=ints(lengths), query_lengths=ints(qs), tail_valid_tokens=ints((s-1) % page+1 for s in lengths),
        slot_mapping=SlotMapping(ints(slots), ints(offsets)), query_positions=ints(positions),
        page_size=page, layer=0, host_query_lengths=qs, host_sequence_lengths=lengths)
    selected = SelectedPageView(batch.flat_block_table, batch.block_table_indptr, batch.flat_logical_block_ids,
                                batch.flat_page_valid_tokens, "dense", True, {})
    query = torch.cat([e.q for e in examples])
    # The upper paged ABI is BF16. Direct FP32/FP64 tests use the real gather
    # and bucketed SDPA cores without pretending these are deployable KV dtypes.
    if query.dtype == torch.bfloat16:
        request = PagedAttentionInput(query, key, value, batch, page, h, kv, d, 1/math.sqrt(d),
                                      True, "bf16", "bf16", selected)
    else:
        request = SimpleNamespace(query=query, batch_view=batch, key_pool_view=key, value_pool_view=value,
                                  num_query_heads=h, num_kv_heads=kv, page_size=page, head_dim=d)
    return request, tuple(rows)


class IndependentMath(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        previous = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, previous)
        torch.set_num_threads(1)

    def _close(self, actual, oracle):
        import torch
        # Absolute and relative tolerances include CPU BF16 output rounding.
        atol, rtol = {torch.float64: (5e-12, 5e-12), torch.float32: (8e-6, 3e-5),
                      torch.bfloat16: (0.016, 0.02)}[actual.dtype]
        self.assertTrue(torch.isfinite(actual).all().item())
        torch.testing.assert_close(actual.double(), oracle.double(), atol=atol, rtol=rtol)

    def _exercise(self, examples, phase, *, fill=math.nan, seed=9019, scale=None, perturb=False):
        import torch
        import torch.nn.functional as F
        from layer_streaming.attention.paged import bucketed_sdpa as engine
        from layer_streaming.attention.paged.bucketed_kv import prepare_gather
        from layer_streaming.attention.paged.reference import GatherSDPAPrefillBackend

        request, rows = _scatter(examples, fill=fill, seed=seed)
        lengths = tuple(len(e.k) for e in examples)
        qs = tuple(len(e.q) for e in examples)
        owners = tuple(e.owner for e in examples)
        dtype = request.query.dtype
        h, kv, d = request.num_query_heads, request.num_kv_heads, request.head_dim
        scale = 1/math.sqrt(d) if scale is None else scale
        expected = torch.cat([_oracle(e, scale) for e in examples])
        api = GatherSDPAPrefillBackend()
        batches = list(proof._buckets(qs, lengths))
        called, observed, live = [], [], {}
        sdpa = F.scaled_dot_product_attention

        def submit(q, k, v, **kw):
            self.assertEqual(len(called), len(observed))
            indices = batches[len(called)]
            tq = max(qs[i] for i in indices)
            ts = max(lengths[i] for i in indices)
            kind = proof._mask([qs[i] for i in indices], [lengths[i] for i in indices])
            self.assertEqual(q.shape, (len(indices), h, tq, d))
            self.assertEqual(k.shape, (len(indices), h, ts, d))
            self.assertEqual(v.shape, k.shape)
            self.assertEqual(kw["scale"], scale)
            self.assertIs(kw["is_causal"], kind == "causal")
            self.assertEqual(kw["dropout_p"], 0.0)
            self.assertIs(kw.get("enable_gqa", False), False)
            mask = kw["attn_mask"]
            self.assertEqual(mask is None, kind != "suffix")
            if mask is not None:
                self.assertEqual(mask.shape, (len(indices), 1, tq, ts))
                self.assertEqual((mask.dtype, mask.stride(-1), mask.stride(-2) % 8), (dtype, 1, 0))
            for lane, i in enumerate(indices):
                e = examples[i]
                n, s = qs[i], lengths[i]
                self.assertTrue(torch.equal(q[lane, :, :n], e.q.transpose(0, 1)))
                self.assertEqual(q[lane, :, n:].count_nonzero().item(), 0)
                for actual, logical in ((k, e.k), (v, e.v)):
                    wanted = logical[:, [j*kv//h for j in range(h)]].transpose(0, 1)
                    self.assertTrue(torch.equal(actual[lane, :, :s], wanted))
                    self.assertEqual(actual[lane, :, s:].count_nonzero().item(), 0)
                if mask is not None:
                    limit = (s-n + torch.arange(tq)).clamp(max=s-1)
                    allowed = torch.arange(ts)[None, :] <= limit[:, None]
                    self.assertTrue(torch.equal(mask[lane, 0] == 0, allowed))
                    self.assertTrue(torch.equal(torch.isneginf(mask[lane, 0]), ~allowed))
            out = sdpa(q, k, v, **kw)
            called.append((q, k, v, mask, out))
            return out

        def witness(record, *actual):
            self.assertEqual(len(called), len(observed)+1)
            for submitted, observed_tensor in zip(called[-1], actual, strict=True):
                self.assertIs(submitted, observed_tensor)
            indices = batches[len(observed)]
            self.assertEqual(record["indices"], tuple(indices))
            self.assertEqual(record["owner_ids"], tuple(owners[i] for i in indices))
            self.assertEqual(record["positions"], tuple(lengths[i]-qs[i] for i in indices))
            self.assertEqual(record["batch_size"], actual[0].shape[0])
            self.assertEqual((record["backend"], record["groups"], record["phase"]), ("cpu", h//kv, phase))
            self.assertEqual(record["valid_score_elements"],
                             h*sum(sum(range(lengths[i]-qs[i]+1, lengths[i]+1)) for i in indices))
            for lane, i in enumerate(indices):
                self.assertNotIn(owners[i], live)
                live[owners[i]] = actual[-1][lane, :, :qs[i]].transpose(0, 1).clone()
            observed.append(record)

        if dtype == torch.bfloat16:
            request = replace(request, softmax_scale=scale)
            # Execute the unmodified legacy path, including the original per-owner call contract.
            with patch.object(F, "scaled_dot_product_attention", wraps=sdpa) as old_op:
                old = api.prepare_budgeted_dense(request, 1 << 35, phase=phase)().output
            self.assertEqual([c.args[0].shape[0] for c in old_op.call_args_list], [1]*len(examples))
            self._close(old, expected)
            bound = proof._workspace(qs, lengths, (h, kv, d), request.page_size)
            execute = api.prepare_budgeted_dense(request, bound, phase=phase,
                                                execution=SimpleNamespace(attention_mode="bucketed_sdpa"))
        else:
            planned = engine.plan_buckets(qs, lengths, phase=phase)
            gather = prepare_gather(request, rows)

        with patch.object(F, "scaled_dot_product_attention", new=submit), engine.capture_bucketed_sdpa(witness):
            if dtype == torch.bfloat16:
                result = execute()
                actual = result.output
                metrics = result.provider_metrics
                self.assertEqual(metrics["attention_batch_sizes"], tuple(map(len, batches)))
                self.assertEqual(metrics["attention_operator_calls"], len(called))
                self.assertEqual(metrics["workspace_bytes"], bound)
                self._close(actual, old)
            else:
                actual = engine.execute_bucketed(request.query, planned, gather, owner_ids=owners, phase=phase, scale=scale)
        self.assertEqual(len(called), len(batches))
        self.assertEqual(len(observed), len(batches))
        self.assertEqual(set(live), set(owners))
        self.assertTrue(torch.equal(torch.cat([live[owner] for owner in owners]), actual))
        self._close(actual, expected)
        if perturb:
            # Replay the *actual* captured tensor layout outside the product call count.
            # A finite perturbation to every synthetic row must leave all live rows intact.
            changed_queries = changed_keys = 0
            for (query, key, value, mask, out), record in zip(called, observed, strict=True):
                q, k, v = (x.clone() for x in (query, key, value))
                for lane, i in enumerate(record["indices"]):
                    q[lane, :, qs[i]:].fill_(9)
                    k[lane, :, lengths[i]:].fill_(-11)
                    v[lane, :, lengths[i]:].fill_(57)
                    changed_queries += q.shape[2] - qs[i]
                    changed_keys += k.shape[2] - lengths[i]
                replay = sdpa(q, k, v, attn_mask=mask, is_causal=record["is_causal"], scale=scale)
                for lane, i in enumerate(record["indices"]):
                    self.assertTrue(torch.equal(replay[lane, :, :qs[i]], out[lane, :, :qs[i]]))
            self.assertGreater(min(changed_queries, changed_keys), 0)
        return dict(zip(owners, actual.split(qs), strict=True))


    def test_all_widths_equal_and_mixed_decode_and_prefill(self):
        import torch
        for width in (1, 2, 3, 4, 5, 7, 8):
            for phase in ("prefill", "decode"):
                for sizes in ([17]*width, [15, 16, 17, 31, 32, 33, 127, 129][:width]):
                    qs = sizes if phase == "prefill" else [1]*width
                    with self.subTest(width=width, phase=phase, sizes=sizes):
                        self._exercise(_examples(sizes, qs, (6, 2, 16), torch.bfloat16, 142+width), phase)

    def test_long_full_prompts_decode_outliers_and_single_token_prefill(self):
        import torch
        for sizes, qs, phase in (
            ((127, 128, 129), (127, 128, 129), "prefill"),
            ((512, 1024, 2048), (512, 1024, 2048), "prefill"),
            ((512, 1024, 2048), (9, 8, 10), "prefill"),
            ((512, 1024, 2048), (1, 1, 1), "decode"),
            ((1025, 17), (1, 1), "decode"), ((1025, 17), (1, 1), "prefill"),
            ((1025, 17), (9, 11), "prefill"), ((129, 127, 128), (1, 63, 64), "prefill"),
        ):
            for dtype in (torch.bfloat16, torch.float32, torch.float64):
                with self.subTest(sizes=sizes, qs=qs, phase=phase, dtype=dtype):
                    self._exercise(_examples(sizes, qs, (2, 1, 16), dtype, 8501), phase)

    def test_dtype_gqa_full_width_geometry_and_custom_scale(self):
        import torch
        for geometry in ((4, 4, 16), (6, 2, 16), (8, 1, 32), (32, 8, 128), (64, 8, 128)):
            for dtype in (torch.float64, torch.float32, torch.bfloat16):
                for sizes, qs, phase in [((127, 128, 129), (63, 64, 64), "prefill"),
                                         ((31, 32, 33), (1, 1, 1), "decode")]:
                    with self.subTest(geometry=geometry, phase=phase, dtype=dtype):
                        self._exercise(_examples(sizes, qs, geometry, dtype, 3571), phase)
        self._exercise(_examples((15, 17), (3, 2), (4, 2, 16), torch.float64, 729), "prefill", scale=0.147)

    def test_perturbation_permutation_and_causality(self):
        import torch
        for dtype in (torch.bfloat16, torch.float64):
            items = _examples((33, 31, 32, 17), (9, 8, 7, 3), (6, 2, 16), dtype, 41)
            baseline = self._exercise(items, "prefill", perturb=True)
            self._exercise(_examples((15, 16, 17), (15, 16, 17), (4, 2, 16), dtype, 882),
                           "prefill", perturb=True)
            # Refill the unused pages and every uncommitted tail with finite poison.
            poisoned = self._exercise(items, "prefill", fill=31337.0)
            permuted = self._exercise([items[i] for i in (2, 3, 0, 1)], "prefill", seed=707)
            for owner in baseline:
                self.assertTrue(torch.equal(poisoned[owner], baseline[owner]))
                self._close(permuted[owner], baseline[owner])
            # Changing owner 1's last value cannot affect earlier positions or any other owner.
            victim = items[1]
            values = victim.v.clone()
            values[-1] += 4
            changed = items.copy()
            changed[1] = replace(victim, v=values)
            after = self._exercise(changed, "prefill")
            for owner, original in baseline.items():
                if owner == victim.owner:
                    self.assertTrue(torch.equal(after[owner][:-1], original[:-1]))
                    self.assertFalse(torch.equal(after[owner][-1], original[-1]))
                else:
                    self.assertTrue(torch.equal(after[owner], original))

    def test_seeded_generalization_and_independent_holdout(self):
        import torch
        for split, seed in (("development", 62037), ("held_out", 8217361)):
            rng = random.Random(seed)
            for iteration in range(16):
                n = rng.randint(1, 8)
                phase = rng.choice(("prefill", "decode"))
                lengths = [rng.randint(2, 320 if split == "development" else 1839) for _ in range(n)]
                qs = [rng.randint(1, min(s, 27)) if phase == "prefill" else 1 for s in lengths]
                gqa = rng.choice(((4, 2, 8), (6, 1, 16), (3, 3, 16), (8, 2, 32)))
                dtype = (torch.bfloat16, torch.float32, torch.float64)[iteration % 3]
                with self.subTest(split=split, iteration=iteration, n=n, phase=phase):
                    examples = _examples(lengths, qs, gqa, dtype, rng.randrange(1 << 31))
                    rng.shuffle(examples)
                    self._exercise(examples, phase, seed=rng.randrange(1 << 31))

    def test_decode_join_cancel_refill_against_surviving_logical_streams(self):
        import torch
        # This models changing scheduler membership. KV lifecycle tests own actual pool recycling.
        bank = _examples((19, 38, 130, 34, 23), (19, 38, 130, 34, 23), (4, 2, 16), torch.bfloat16, 447)
        seen = set()
        for tick, active in enumerate(((0, 1, 2), (2, 0, 3), (4, 3, 2), (4, 2))):
            examples = []
            for i in active:
                end = (15, 32, 126, 17, 16)[i] + tick
                row = bank[i]
                examples.append(replace(row, q=row.q[end-1:end], k=row.k[:end], v=row.v[:end]))
            measured = self._exercise(examples, "decode", seed=331+tick)
            self.assertEqual(set(measured), {bank[i].owner for i in active})
            if tick:
                for stale in seen-set(active):
                    self.assertNotIn(bank[stale].owner, measured)
            seen.update(active)

    def test_reject_before_sdpa_and_abort_failed_bucket_without_fallback(self):
        import torch
        import torch.nn.functional as F
        from layer_streaming.attention.paged.reference import GatherSDPAPrefillBackend
        from layer_streaming.kv.errors import KVUnsupportedError

        examples = _examples((1025, 17), (1, 1), (4, 2, 16), torch.bfloat16, 187)
        req, _ = _scatter(examples)
        backend = GatherSDPAPrefillBackend()
        good = SimpleNamespace(attention_mode="bucketed_sdpa")
        bound = proof._workspace((1, 1), (1025, 17), (4, 2, 16), 16)
        batch = req.batch_view
        bad = replace(req, batch_view=replace(batch, query_positions=batch.query_positions-1))
        with patch.object(F, "scaled_dot_product_attention", side_effect=AssertionError("unexpected SDPA")) as op:
            for request, budget, execution in [(req, bound-1, good), (bad, bound, good),
                    (req, bound, SimpleNamespace(attention_mode="bucketed_sdpaa"))]:
                with self.assertRaises(KVUnsupportedError):
                    backend.prepare_budgeted_dense(request, budget, phase="decode", execution=execution)()
            op.assert_not_called()
        execute = backend.prepare_budgeted_dense(req, bound, phase="decode", execution=good)
        with patch.object(F, "scaled_dot_product_attention", side_effect=RuntimeError("synthetic failure")) as op:
            with self.assertRaisesRegex(RuntimeError, "synthetic failure"):
                execute()
            self.assertEqual(op.call_count, 1)
        self._exercise(examples, "decode")

    def test_old_and_new_receipts_are_not_interchangeable(self):
        from tools.d3_operand_proof import verify_tick as original
        from tools.release_d2_routes import SDPA_OP
        row = _fixture()
        geometry = (4, 2, 16)
        with self.assertRaises(ValueError):
            original(row, 0, geometry, SDPA_OP)
        row["operands"], row["leaf_events"] = [], []
        for rid, n in zip(row["owners"], row["input_lengths"]):
            qkv = [[1, 4, n, 16] for _ in range(3)]
            row["operands"].append(dict(layer=0, owners=[rid], leaf="gather", qkv=qkv))
            row["leaf_events"].append(dict(layer=0, op="aten::_scaled_dot_product_flash_attention",
                                           shapes=qkv, sdpa_input=qkv))
        self.assertEqual(original(row, 0, geometry, SDPA_OP), [1, 1, 1])
        with self.assertRaises(ValueError):
            proof.verify_tick(row, 0, geometry)


def _trace_fixture(bucketed, decode):
    """Synthetic two-layer Chrome events. These records never came from a CUDA device."""
    from tools import practical_kineto as kineto

    step = _fixture(decode)
    mode = "bucketed_sdpa" if bucketed else "requestwise"
    pid, tid, start = 7123, 7813, 1000 + 600*step["tick"]
    step.update(thread=tid, attention_mode=mode, peak_allocated=400, peak_reserved=800)
    card = {"sm": "sm89", "device_name": "SYNTHETIC CPU FIXTURE"}
    events = []

    def host(category, name, time, duration, args=None):
        events.append(dict(ph="X", cat=category, name=name, pid=pid, tid=tid, ts=time, dur=duration,
                           args={} if args is None else args))

    def tensor_op(name, time, duration, shapes):
        host("cpu_op", name, time, duration, {"Input Dims": deepcopy(shapes)})

    def launch(correlation, time, copy=False):
        host("cuda_runtime", "cudaMemcpyAsync" if copy else "cudaLaunchKernel", time, 1,
             dict(correlation=correlation))
        events.append(dict(ph="X", pid=0, tid=3, ts=time+3, dur=4, cat="gpu_memcpy" if copy else "kernel",
                           name="Memcpy HtoD" if copy else "synthetic_attention_kernel",
                           args=dict(correlation=correlation, stream=3, device=0, bytes=256)))

    host("user_annotation", kineto.STEP+str(step["tick"]), start, 480)
    launch(10, start+1, copy=True)
    if not bucketed:
        for key in ("operand_checks", "inverse_checks"):
            del step[key]
        step.update(operands=[], leaf_events=[], sdpa_events=[])
    # Build durations and shapes from a fixed schedule, independently of the actual replay code.
    layouts = ([([0, 1], 1, 17, True), ([2], 1, 33, False)] if decode else
               [([1, 2], 16, 16, False), ([0], 32, 32, False)])
    if not bucketed:
        layouts = [([i], count, end, False) for i, (count, end) in
                   enumerate(zip(step["q_lengths"], step["sequence_lengths"]))]
    for layer in range(2):
        base = start+15+210*layer
        host("user_annotation", kineto.LAYER+str(layer), base, 190)
        tensor_op("aten::linear", base+1, 3, [[1, sum(step["q_lengths"]), 64], [64, 64], []])
        for ordinal, (indices, count, end, suffix) in enumerate(layouts):
            t = base+20+45*ordinal
            width = len(indices)
            shapes = [[width, 4, n, 16] for n in (count, end, end)]
            mask = [width, 1, count, end] if suffix else []
            leaf = "aten::_scaled_dot_product_efficient_attention" if suffix else kineto.FLASH
            tensor_op(kineto.SDPA, t, 28, shapes+[mask, [], [], [], []])
            tensor_op(leaf, t+2, 22, shapes)
            if not suffix:
                transposed = [[width, n, 4, 16] for n in (count, end, end)] + [[], []]
                tensor_op(kineto.INNER, t+3, 18, transposed)
            launch(100 + 10*layer + ordinal, t+6)
            if not bucketed:
                rid = step["owners"][indices[0]]
                step["operands"].append(dict(layer=layer, owners=[rid], leaf="gather", qkv=shapes))
                step["leaf_events"].extend([
                    dict(layer=layer, op=leaf, shapes=deepcopy(shapes), sdpa_input=deepcopy(shapes)),
                    dict(layer=layer, op=kineto.INNER, shapes=transposed, sdpa_input=deepcopy(shapes), flash_parent=True)])
    raw = dict(deviceProperties=[dict(id=0, name=card["device_name"], computeMajor=8, computeMinor=9)],
               traceEvents=events)
    trace = dict(segment=kineto.select_segment(raw), linear=[e for e in events if e["name"] == "aten::linear"])
    doc = dict(layers=2, geometry=[4, 2, 16], binding=dict(pid=pid), attention_mode=mode)
    return doc, step, trace, card


class SyntheticKineto(unittest.TestCase):
    @staticmethod
    def _read(doc, step, trace, card):
        from tools.t05_capture import read_step
        return read_step(trace, step, layers=doc["layers"], pid=doc["binding"]["pid"],
                         card=card, geometry=doc["geometry"], mode=doc["attention_mode"])

    def test_legacy_and_bucketed_parent_chain_and_owner_assignment(self):
        from tools.release_d2_routes import validate_comparison
        from tools.t05_factorial import review_step

        for bucketed in (False, True):
            steps = []
            for decode in (False, True):
                doc, step, trace, card = _trace_fixture(bucketed, decode)
                shapes, leaves, parents, row = self._read(doc, step, trace, card)
                self.assertEqual(leaves, step["leaf_events"])
                self.assertEqual(parents, step["sdpa_events"])
                self.assertEqual([entry["nbytes"] for entry in row["h2d"]], [256])
                self.assertEqual(len(row["operations"]), 4 if bucketed else 6)
                self.assertTrue(all(len(op["kernels"]) == 1 for op in row["operations"]))
                self.assertEqual(len(shapes), 2)
                step.update(device_activity=row, aten_linear_shapes=[[list(a), list(b)] for a, b in shapes])
                review_step(doc, step, trace, card)
                steps.append(step)
            doc["steps"] = steps
            widths = [2, 1] if bucketed else [1, 1, 1]
            self.assertEqual(validate_comparison(doc), [[widths, widths], [widths, widths]])
            for field, value in (("owner", [29, 3] if bucketed else 29), ("physical_width", 8), ("kernels", [])):
                broken = deepcopy(doc)
                broken["steps"][1]["device_activity"]["operations"][0][field] = value
                with self.subTest(bucketed=bucketed, field=field), self.assertRaises(ValueError):
                    validate_comparison(broken)

    def test_reject_dropped_kernels_wrong_parent_shape_mask_or_correlations(self):
        from tools import practical_kineto as kineto

        for bucketed in (False, True):
            doc, step, original, card = _trace_fixture(bucketed, True)
            self._read(doc, step, original, card)
            changes = [
                (kineto.SDPA, ("args", "Input Dims", 0, 0), 8),
                (kineto.SDPA, ("args", "Input Dims", 2, 1), 2),
                (kineto.SDPA, ("tid",), 5),
                (kineto.FLASH, ("args", "Input Dims", 1, 2), 1),
                (kineto.FLASH, ("ts",), 1599),
                (kineto.INNER, ("args", "Input Dims", 3), [4]),
                ("cudaLaunchKernel", ("args", "correlation"), 40002),
                ("cudaLaunchKernel", ("ts",), 1601),
                ("synthetic_attention_kernel", ("args", "device"), 1),
                ("synthetic_attention_kernel", ("name",), "unknown"),
                ("synthetic_attention_kernel", ("dur",), 999),
                ("Memcpy HtoD", ("args", "bytes"), 0),
                (kineto.LAYER+"0", ("name",), kineto.LAYER+"5"),
            ]
            if bucketed:
                changes += [(kineto.SDPA, ("args", "Input Dims", 3), []),
                            ("aten::_scaled_dot_product_efficient_attention", ("name",), kineto.FLASH)]
            for name, path, replacement in changes:
                trace = deepcopy(original)
                value = next(e for e in trace["segment"]["traceEvents"] if e["name"] == name)
                for key in path[:-1]:
                    value = value[key]
                value[path[-1]] = replacement
                with self.subTest(bucketed=bucketed, event=name, path=path), self.assertRaises(ValueError):
                    self._read(doc, step, trace, card)
            for name in ("synthetic_attention_kernel", "cudaLaunchKernel", kineto.SDPA, kineto.FLASH):
                for duplicate in (False, True):
                    trace = deepcopy(original)
                    events = trace["segment"]["traceEvents"]
                    target = next(e for e in events if e["name"] == name)
                    if duplicate:
                        events.append(deepcopy(target))
                    else:
                        events.remove(target)
                    with self.subTest(bucketed=bucketed, event=name, duplicate=duplicate), self.assertRaises(ValueError):
                        self._read(doc, step, trace, card)


if __name__ == "__main__":
    unittest.main()
