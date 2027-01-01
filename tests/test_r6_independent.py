"""Independent R6 rejection tests and CPU mathematics.

The small CUDA-shaped fixtures below are synthetic. They prove properties of
the verifier only. The numerical tests exercise the CPU implementations and
inspect actual ATen matrix multiplications. No driver is queried or emulated.
"""

import ast
from copy import deepcopy
from functools import lru_cache
from hashlib import sha256
from itertools import combinations
import json
import math
from pathlib import Path
import random
import struct
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools.r6_proof import verify_step


ALL = ("qkv", "gate_up", "residual_rms", "silu_mul", "rope_kv", "final_head")
EPS = 1e-5
OPTIONS = dict(layers=2, geometry=(4, 2, 8), hidden=32, intermediate=48, vocab=19, storage="streamed")


@lru_cache(maxsize=2)
def _translation_unit(filename, symbol):
    source = Path(__file__).resolve().parents[1] / "layer_streaming" / filename
    for expr in ast.parse(source.read_text(encoding="utf-8")).body:
        if isinstance(expr, ast.Assign) and getattr(expr.targets[0], "id", None) == symbol:
            return sha256(ast.literal_eval(expr.value).encode()).hexdigest()
    raise AssertionError(symbol)


def _synthetic(names=ALL, *, resident=False, selected=True):
    # Hand-authored two-owner prompt. Only the first owner's prompt ends.
    step = dict(owners=[17, 5], request_ids=[17, 5], q_lengths=[3, 2], input_lengths=[3, 2],
                sequence_lengths=[17, 2], positions=[[14, 15, 16], [0, 1]], phase="prefill",
                attention_mode="bucketed_sdpa", mode="packed_live_rows", page_size=16,
                selected_rows=[[17, 0]] if selected else [], rms_norm_eps=EPS, fusions=[],
                vocab_chunk_rows=4, vocab_slot_bytes=576, vocab_chunk_mib=4)

    def t(*dims, stride=None, dtype="torch.bfloat16"):
        strides, running = [], 1
        for n in reversed(dims):
            strides.insert(0, running)
            running *= n
        return dict(shape=list(dims), stride=stride or strides, dtype=dtype, device="cuda:0")

    def event(name, op, layer, inputs, outputs, **detail):
        if name in names:
            precision = "bf16" if op in ("linear", "rope_kv_bf16_sm89") else "fp32_bf16_round"
            step["fusions"].append(dict(name=name, operation=op, layer=layer, inputs=inputs,
                                        outputs=outputs, detail=detail, precision=precision))

    def rms(layer, site):
        event("residual_rms", "residual_rms", layer, [t(1, 5, 32), t(1, 5, 32), t(32)],
              [t(1, 5, 32), t(1, 5, 32)], site=site, epsilon=EPS, shared_bytes=1024,
              workspace_bytes=640, kernel="cascade_residual_rms_bf16")

    for layer in (0, 1):
        event("qkv", "linear", layer, [t(1, 5, 32), t(64, 32)], [t(1, 5, 64)],
              operations=["q_proj", "k_proj", "v_proj"], split_sizes=[32, 16, 16],
              storage_offsets=[96, 1120, 1632], weight_copy_bytes=0)
        pitch = 64 if "qkv" in names else 16
        event("rope_kv", "rope_kv_bf16_sm89", layer,
              [t(5, 4, 8), t(5, 2, 8), t(5, 2, 8, stride=[pitch, 8, 1]),
               t(1, 5, 8), t(1, 5, 8), t(1, 5, dtype="torch.int64"),
               t(5, dtype="torch.int32"), t(5, dtype="torch.int32")],
              [t(5, 4, 8), t(7, 2, 16, 8), t(7, 2, 16, 8), t(5, 2, 8)],
              stream=334, mirror=True,
              identity=dict(name="rope_kv_bf16_sm89", architecture="sm89",
                            abi="rope_kv:bf16-rne:split-half:thd-strided:hnd:i32:v1",
                            source_sha256=_translation_unit("kv/rope_kv_source.py", "ROPE_KV_SOURCE"),
                            options_sha256="db9159ebdf3cafee7a74b61061f25a32f542d6d0e662f7dd2697117354ff4d4a"),
              workspace=dict(qkv_bytes=640, rotary_bytes=160, positions_bytes=40, slots_bytes=40,
                             query_output_bytes=320, key_mirror_bytes=160, total_bytes=1360))
        rms(layer, "post_attention")
        event("gate_up", "linear", layer, [t(1, 5, 32), t(96, 32)], [t(1, 5, 96)],
              operations=["gate_proj", "up_proj"], split_sizes=[48, 48],
              storage_offsets=[0, 1536], weight_copy_bytes=0)
        gate = [480, 96, 1] if "gate_up" in names else [240, 48, 1]
        event("silu_mul", "silu_mul", layer,
              [t(1, 5, 48, stride=gate), t(1, 5, 48, stride=gate.copy())], [t(1, 5, 48)],
              kernel="cascade_silu_mul_bf16", workspace_bytes=480, shared_bytes=0)
        if layer == 0:
            rms(layer, "next_input")
    if selected:
        n = 19 if resident else 8
        event("final_head", "norm_projection", None,
              [t(1, 5, 32), t(32), t(1, dtype="torch.int64"), t(n, 32)],
              [t(1, 1, 32), t(1, n)], epsilon=EPS, workspace_bytes=64,
              storage="resident" if resident else "streamed", vocab_start=0, vocab_end=n,
              identity=dict(architecture="sm89", symbols=["cascade_cooperative_rms_head_bf16"],
                            source_sha256=_translation_unit("fused_head_kernel.py", "HEAD_SOURCE"),
                            options_sha256="ae83099b439d59e1d5639805ffa3701405051c980446b500d0bda763ced18247",
                            launch="cuLaunchCooperativeKernel", threads=256))
        if not resident:
            for start, end in ((8, 16), (16, 19)):
                event("final_head", "linear", None, [t(1, 32), t(end-start, 32)], [t(1, end-start)],
                      storage="streamed", vocab_start=start, vocab_end=end)
    return step


class RecordVerification(unittest.TestCase):
    """All 64 selections, including the unmodified control, plus corrupted evidence."""

    def test_subsets_partial_empty_and_streamed_tail(self):
        for count in range(len(ALL)+1):
            for names in combinations(ALL, count):
                for resident, selected in ((False, True), (True, True), (False, False)):
                    case = _synthetic(names, resident=resident, selected=selected)
                    want = dict(qkv=2, gate_up=2, residual_rms=3, silu_mul=2, rope_kv=2,
                                final_head=(1 if resident else 3) if selected else 0)
                    cfg = dict(OPTIONS, storage="resident" if resident else "streamed")
                    self.assertEqual(verify_step(case, names, **cfg), {k: want[k] for k in names})

    def test_every_missing_duplicate_wrong_or_disabled_call(self):
        base = _synthetic()
        for i, rec in enumerate(base["fusions"]):
            for action in ("omit", "duplicate", "precision", "layer", "name", "storage", "pitch", "dtype"):
                case = deepcopy(base)
                events = case["fusions"]
                if action == "omit":
                    events.pop(i)
                elif action == "duplicate":
                    events.insert(i, rec)
                elif action == "storage":
                    events[i]["outputs"][0]["device"] = "cpu"
                elif action == "pitch":
                    events[i]["inputs"][0]["stride"][-1] = 0
                elif action == "dtype":
                    events[i]["outputs"][0]["dtype"] = "torch.float16"
                else:
                    events[i][action] = False if action == "layer" else "unsupported"
                with self.subTest(index=i, action=action), self.assertRaises(ValueError):
                    verify_step(case, ALL, **OPTIONS)
        for names in ((), ("qkv", "qkv"), ("unknown",), *combinations(ALL, 5)):
            with self.assertRaises(ValueError):
                verify_step(base, names, **OPTIONS)

    def test_math_layout_budget_and_kernel_tampering(self):
        # Offsets are elements, not bytes. The second RMS site belongs to
        # the preceding layer. A CPU head or a BLAS first tile is not CUDA R6.
        corrupt = [
            ((0, "detail", "storage_offsets", 1), 1121),
            ((0, "detail", "operations", 2), "k_proj"),
            ((0, "detail", "weight_copy_bytes"), False),
            ((1, "detail", "identity", "architecture"), "sm86"),
            ((1, "detail", "identity", "source_sha256"), "0"*64),
            ((1, "detail", "identity", "options_sha256"), "0"*64),
            ((1, "detail", "stream"), 335),
            ((1, "detail", "mirror"), False),
            ((1, "inputs", 2, "stride", 0), 16),
            ((1, "inputs", 5, "dtype"), "torch.int32"),
            ((1, "outputs", 1, "shape", 2), 32),
            ((2, "detail", "epsilon"), EPS*10),
            ((2, "detail", "kernel"), "cpu_reference"),
            ((3, "detail", "split_sizes", 1), 49),
            ((4, "detail", "workspace_bytes"), 960),
            ((4, "inputs", 0, "stride", 1), 48),
            ((5, "detail", "site"), "post_attention"),
            ((5, "detail", "shared_bytes"), 0),
            ((11, "operation"), "gather_rms"),
            ((11, "detail", "identity", "launch"), "cuLaunchKernel"),
            ((11, "detail", "identity", "threads"), 128),
            ((11, "detail", "workspace_bytes"), 320),
            ((11, "outputs", 0, "shape", 1), 5),
            ((12, "detail", "vocab_start"), 7),
            ((13, "detail", "vocab_end"), 18),
            ((13, "detail", "storage"), "resident"),
        ]
        base = _synthetic()
        for key in base["fusions"][1]["detail"]["workspace"]:
            corrupt.append(((1, "detail", "workspace", key), 0))
        for path, value in corrupt:
            case = deepcopy(base)
            target = case["fusions"]
            for k in path[:-1]:
                target = target[k]
            target[path[-1]] = value
            with self.subTest(path=path), self.assertRaises(ValueError):
                verify_step(case, ALL, **OPTIONS)

    def test_storage_offsets_bound_to_actual_grouped_weight_slot(self):
        names = ("qkv", "gate_up")
        step = _synthetic(names)
        entries = []
        for i in (0, 1):
            for name, group, layout in (
                    ("qkv", "self_attn", [("q", 2048, 192), ("k", 1024, 2240), ("v", 1024, 3264)]),
                    ("gate_up", "mlp", [("gate", 3072, 0), ("up", 3072, 3072)])):
                shards = [[f"model.layers.{i}.{group}.{op}_proj.weight", "bf16", offset, nbytes, offset]
                          for op, nbytes, offset in layout]
                entries.append(dict(unit=f"layer_{i:04d}.{name}", shards=shards))
        step["transfers"] = dict(entries=entries)
        self.assertEqual(verify_step(step, names, **OPTIONS), dict(qkv=2, gate_up=2))
        for i in range(4):
            case = deepcopy(step)
            detail = case["fusions"][i]["detail"]
            # All three matrices are still adjacent, but in a different interval.
            detail["storage_offsets"] = [n+1 for n in detail["storage_offsets"]]
            with self.assertRaises(ValueError):
                verify_step(case, names, **OPTIONS)
            case = deepcopy(step)
            case["transfers"]["entries"][i]["shards"][0][3] //= 2
            with self.assertRaises(ValueError):
                verify_step(case, names, **OPTIONS)

    def test_schedule_and_telemetry_disagreement(self):
        for key, value in (("selected_rows", []), ("selected_rows", [[5, 0], [17, 0]]),
                           ("selected_rows", [[17, 0], [17, 0]]), ("selected_rows", [[17, 1]]),
                           ("selected_rows", [[19, 0]]), ("sequence_lengths", [16, 2]),
                           ("attention_mode", "requestwise"), ("mode", "requestwise"),
                           ("vocab_chunk_rows", 3), ("vocab_slot_bytes", 256),
                           ("page_size", 8), ("rms_norm_eps", math.nan)):
            case = _synthetic()
            case[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                verify_step(case, ALL, **OPTIONS)
        case = _synthetic()
        case["fusions"][11]["inputs"].pop(2)
        with self.assertRaises(ValueError):
            verify_step(case, ALL, **OPTIONS)
        case = _synthetic()
        case["fusions"][0], case["fusions"][1] = case["fusions"][1], case["fusions"][0]
        with self.assertRaises(ValueError):
            verify_step(case, ALL, **OPTIONS)


def _bf(x):
    """Independent RNE for finite FP32 values used by these scalar oracles."""
    bits, = struct.unpack("!I", struct.pack("!f", x))
    bits = (bits + 32767 + ((bits >> 16) & 1)) & 0xffff0000
    return struct.unpack("!f", struct.pack("!I", bits))[0]


def _norm(xs, w):
    inv = 1/math.sqrt(math.fsum(x*x for x in xs)/len(xs) + EPS)
    return [_bf(_bf(x*inv)*z) for x, z in zip(xs, w)]


def _scores(xs, weight):
    return [[_bf(math.fsum(a*b for a, b in zip(x, w))) for w in weight] for x in xs]


class ProductCPU(unittest.TestCase):
    """Use exact dyadic BF16 inputs for short dot products and rounded scalar oracles."""

    @classmethod
    def setUpClass(cls):
        import torch
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        cls.t = torch

    def setUp(self):
        self.gen = self.t.Generator(device="cpu").manual_seed(905143)

    def data(self, *shape):
        return self.t.randint(-15, 16, shape, generator=self.gen).bfloat16()/16

    def assertBF(self, tensor, values):
        self.assertEqual(tensor.dtype, self.t.bfloat16)
        self.assertEqual(tensor.tolist(), values)

    def test_real_grouped_aten_selected_norm_and_vocabulary_replay(self):
        from torch.utils._python_dispatch import TorchDispatchMode
        from layer_streaming.dense_compute import capture_gemm_shapes
        from layer_streaming.dense_fusion import fusion_scope
        from layer_streaming.final_fusion import project_head, selected_input
        from layer_streaming.fusion_math import residual_rms, silu_mul
        from layer_streaming.projection_fusion import project_group

        t = self.t
        calls, receipts, consumers = [], [], []
        names = tuple(n for n in ALL if n != "rope_kv")
        step = _synthetic(())
        meta = SimpleNamespace(width=2, phase="prefill", request_ids=(17, 5), query_lengths=(3, 2))
        ex = SimpleNamespace(config=SimpleNamespace(num_attention_heads=4, num_key_value_heads=2,
                                                   hidden_size=32, intermediate_size=48),
                             _packed_compute=lambda: True, head_dim=8, _request_chunks=lambda x: None,
                             _matrix_key=lambda layer, name: (layer, name), dense_compute_mode="packed_live_rows",
                             kv_cache=SimpleNamespace(work_item_meta=meta), linear_trace_callback=None,
                             linear_profile_callback=None,
                             _weight_consumer_observer=lambda *args: consumers.append(args))

        class Trace(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                answer = func(*args, **(kwargs or {}))
                if func in (t.ops.aten.mm.default, t.ops.aten.bmm.default, t.ops.aten.addmm.default):
                    calls.append((func, *args, answer))
                return answer

        def check_gemm(x, matrix, result):
            func, a, b, out = calls[-1]
            self.assertIs(func, t.ops.aten.mm.default)
            self.assertEqual((a.data_ptr(), b.data_ptr()), (x.data_ptr(), matrix.data_ptr()))
            self.assertEqual((a.shape, b.shape, b.stride()), (x.view(-1, 32).shape, matrix.T.shape, (1, 32)))
            self.assertEqual(out.data_ptr(), result.data_ptr())
            self.assertBF(out, _scores(a.tolist(), matrix.tolist()))

        def group(layer, name, ops, sizes, x):
            # Nonzero storage offset and sentinel gaps *outside* the joined interval.
            full = self.data(sum(sizes)+5, 32)
            matrix = full[2:-3]
            weights = {(layer, op): part for op, part in zip(ops, matrix.split(sizes))}
            before = len(calls)
            outputs = project_group(ex, layer, name, weights, x)
            self.assertEqual(len(calls), before+1)
            check_gemm(x, matrix, outputs[0])
            for i, output in enumerate(outputs):
                self.assertEqual(output.data_ptr(), outputs[0].data_ptr()+2*sum(sizes[:i]))
                self.assertEqual(output.shape, (1, 5, sizes[i]))
            rec = receipts[-1]
            self.assertEqual((rec["operation"], rec["layer"], rec["owner_ids"], rec["rows_per_owner"],
                              rec["m"], rec["n"], rec["k"]), (name, layer, (17, 5), (3, 2), 5, sum(sizes), 32))
            return outputs

        x, weight = self.data(1, 5, 32), self.data(32)
        with fusion_scope(names, step["fusions"].append), capture_gemm_shapes(receipts.append), Trace():
            for layer in (0, 1):
                group(layer, "qkv", ("q_proj", "k_proj", "v_proj"), (32, 16, 16), x)
                delta = self.data(1, 5, 32)
                hidden, norm = residual_rms(x, delta, weight, EPS, layer=layer, site="post_attention")
                expected = [[_bf(a+b) for a, b in zip(y, z)] for y, z in zip(x[0].tolist(), delta[0].tolist())]
                self.assertBF(hidden[0], expected)
                self.assertBF(norm[0], [_norm(y, weight.tolist()) for y in expected])
                gate, up = group(layer, "gate_up", ("gate_proj", "up_proj"), (48, 48), norm)
                got = silu_mul(gate, up, layer=layer)
                values = [_bf(_bf(g/(1+math.exp(-g)))*v) for g, v in
                          zip(gate.flatten().tolist(), up.flatten().tolist())]
                self.assertBF(got.flatten(), values)
                if layer == 0:
                    _, x = residual_rms(hidden, delta, weight, EPS, layer=layer, site="next_input")
            rows, counts, work = selected_input(hidden, t.tensor([2]), weight, EPS, (3, 2), (2,), 19)
            self.assertEqual((counts, work), ((1,), None))
            self.assertBF(rows[0], [_norm(hidden[0, 2].tolist(), weight.tolist())])
            head = self.data(19, 32)
            for start, end in ((0, 8), (8, 16), (16, 19)):
                tile = head[start:end]
                result = project_head(rows[0], tile, storage="streamed", start=start)
                check_gemm(rows[0], tile, result)
        self.assertEqual((len(calls), len(receipts), len(consumers)), (7, 4, 10))
        self.assertEqual(len(set(consumers)), 10)
        self.assertEqual(verify_step(json.loads(json.dumps(step)), names, device="cpu", **OPTIONS),
                         dict(qkv=2, gate_up=2, silu_mul=2, residual_rms=3, final_head=4))
        with self.assertRaises(ValueError):
            verify_step(step, names, **OPTIONS)

    def test_rounding_boundaries_and_zero_rows(self):
        from layer_streaming.dense_fusion import fusion_scope
        from layer_streaming.final_fusion import selected_input
        from layer_streaming.fusion_math import residual_rms, silu_mul

        t = self.t
        rng = random.Random(904691)
        def sample():
            return t.tensor([[rng.uniform(-3, 3) for _ in range(256)]], dtype=t.bfloat16).unsqueeze(0)
        x, dx, w = sample(), sample(), sample().flatten()
        seen = []
        with fusion_scope(("residual_rms", "silu_mul", "final_head"), seen.append):
            z, y = residual_rms(x, dx, w, EPS, layer=2, site="next_input")
            a, b = x.flatten().tolist(), dx.flatten().tolist()
            sums = [_bf(g+v) for g, v in zip(a, b)]
            self.assertBF(z.flatten(), sums)
            self.assertBF(y.flatten(), _norm(sums, w.tolist()))
            direct = [_bf(g/(1+math.exp(-g))*v) for g, v in zip(a, b)]
            rounded = [_bf(_bf(g/(1+math.exp(-g)))*v) for g, v in zip(a, b)]
            self.assertNotEqual(direct, rounded)
            self.assertBF(silu_mul(x, dx, layer=2).flatten(), rounded)
            args = (x, t.empty(0, dtype=t.long), w, EPS, (1,), (), 19)
            self.assertEqual(selected_input(*args), (None, (), None))
            self.assertEqual(len(seen), 2)
            with self.assertRaises(ValueError):
                selected_input(x, t.tensor([0]), w, EPS, (1,), (1,), 19)
            with self.assertRaises(ValueError):
                residual_rms(x, dx, w, math.nan, layer=0, site="next_input")
            self.assertEqual(len(seen), 2)

    def test_real_split_rope_scatter_and_guard_rows(self):
        from layer_streaming.dense_fusion import fusion_scope
        from layer_streaming.kv.rope_kv import cpu_reference
        from layer_streaming.projection_fusion import fused_projection

        t = self.t
        for n, h, kv, d in ((1, 4, 2, 8), (17, 4, 1, 16), (33, 4, 4, 8)):
            with self.subTest(rows=n, heads=h, kv=kv):
                sizes = (h*d, kv*d, kv*d)
                x, weights = self.data(1, n, 32), self.data(sum(sizes), 32)
                with fusion_scope(("qkv",)):
                    parts = fused_projection("qkv", x, weights.split(sizes), layer=0)
                q, k, v = [a.view(1, n, heads, d).squeeze(0) for a, heads in zip(parts, (h, kv, kv))]
                self.assertIn(v.stride(0), (kv*d, sum(sizes)) if n == 1 else (sum(sizes),))
                table = t.arange(n*d, dtype=t.float32).reshape(1, n, d)/17
                cos, sin = table.cos().bfloat16(), table.sin().bfloat16()
                pages = t.tensor([[4, 0, 2][i//16] for i in range(n)], dtype=t.int32)
                offsets = t.arange(n, dtype=t.int32) % 16
                keys = t.full((5, kv, 16, d), 111, dtype=t.bfloat16)
                vals = t.full_like(keys, -117)
                rk, rv = keys.clone(), vals.clone()

                def rotate(a):
                    out = []
                    for i, heads in enumerate(a.tolist()):
                        c, s = cos[0, i].tolist(), sin[0, i].tolist()
                        def pair(row, j):
                            other = row[(j+d//2) % d] * (-1 if j < d//2 else 1)
                            return _bf(_bf(row[j]*c[j])+_bf(other*s[j]))
                        out.append([[pair(row, j) for j in range(d)] for row in heads])
                    return out

                qr, kr = rotate(q), rotate(k)
                for i, (page, offset) in enumerate(zip(pages.tolist(), offsets.tolist())):
                    rk[page, :, offset] = t.tensor(kr[i], dtype=t.bfloat16)
                    rv[page, :, offset] = v[i]
                actual_q, actual_k = cpu_reference(q, k, v, cos, sin, pages, offsets, keys, vals)
                self.assertBF(actual_q, qr)
                self.assertBF(actual_k, kr)
                self.assertTrue(t.equal(keys, rk) and t.equal(vals, rv))
                pages[-1] = keys.size(0)
                with self.assertRaises(ValueError):
                    cpu_reference(q, k, v, cos, sin, pages, offsets, keys, vals)
                self.assertTrue(t.equal(keys, rk) and t.equal(vals, rv))

    def test_no_replay_cpu_substitution_or_hidden_copy(self):
        from layer_streaming.dense_fusion import fusion_scope, selected
        from layer_streaming.final_fusion import FirstTile, project_head
        from layer_streaming.fused_head_kernel import identity, launch
        from layer_streaming.kv.rope_kv_source import rope_kv_identity
        from layer_streaming.projection_fusion import fused_projection

        t = self.t
        fixture = _synthetic()["fusions"]
        self.assertEqual(fixture[1]["detail"]["identity"], rope_kv_identity())
        self.assertEqual(fixture[11]["detail"]["identity"], identity())
        x, w, out = self.data(1, 5, 32), self.data(20, 32), self.data(1, 1, 32)
        norm_weight, seen = self.data(32), []
        with fusion_scope(("gate_up", "final_head"), seen.append) as scope:
            for wrong in ((w[:8], w[9:17]), (w[:8], w[7:15]), (w[:8], w[8:16].clone())):
                with self.assertRaises(ValueError):
                    fused_projection("gate_up", x, wrong, layer=0)
            with patch.object(t.nn.functional, "linear", side_effect=RuntimeError("stopped")) as call:
                with self.assertRaisesRegex(RuntimeError, "stopped"):
                    fused_projection("gate_up", x, w.split(10), layer=0)
                self.assertEqual(call.call_count, 1)
                with self.assertRaisesRegex(RuntimeError, "stopped"):
                    project_head(x[0], w, storage="resident", start=0)
                self.assertEqual(call.call_count, 2)
            with self.assertRaises(ValueError):
                launch(x, t.tensor([1]), norm_weight, EPS, out, w)
            self.assertFalse(seen)
            work = FirstTile(x, t.tensor([1]), norm_weight, EPS, out, len(w), scope)
            with self.assertRaises(ValueError):
                work.claim(out[0].clone(), w, "resident", 0)
            work.claim(out[0], w, "resident", 0)
            with self.assertRaises(ValueError):
                work.claim(out[0], w, "resident", 0)
            with self.assertRaises(RuntimeError):
                work.verify()
        self.assertEqual(selected(), ())
        with self.assertRaises(ValueError):
            fused_projection("gate_up", x, w.split(10), layer=0)


if __name__ == "__main__":
    unittest.main()
