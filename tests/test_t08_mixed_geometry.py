"""Offline checks for mixed-length evidence. No device probing or execution."""
from copy import deepcopy
from math import sqrt
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import Mock

import torch

from layer_streaming.attention.paged import bucketed_sdpa as sdpa
from layer_streaming.attention.paged.bucketed_kv import bucketed_workspace
from layer_streaming.kv.errors import KVUnsupportedError
from layer_streaming.pipeline_rank import plan_pipeline_rank
from tools.t08_client import validate as timing_validate
from tools.t08_physical import (
    _attention, _bind_input_algorithms, _fusion, _gate_tiles, _gemms, _input_offsets, _output_tiles, _projection_impl,
)
from tools.t08_plan import controls, check_policies


def _route(data):
    details = dict(residency_path="unavailable", cold_page_migration="unavailable",
                   completion_fence_id="attention", request_id="unavailable", session_id="unavailable",
                   kv_length="unavailable", token_step="unavailable", attention_call_id="unavailable",
                   host_execute_ms=0.5)
    return dict(layer_global=5, route_id=1, route={**details, **data})


class MixedEvidence(TestCase):
    def test_fused_operands_and_implementation_match_packed_layout(self):
        from layer_streaming.dense_fusion import fusion_scope
        from layer_streaming.dense_weight_layout import PROJECTIONS, canonical
        from layer_streaming.projection_fusion import fused_projection

        g = NS(hidden_size=16, intermediate_size=24, num_attention_heads=4, num_key_value_heads=2, head_dim=4)
        stage = NS(device=torch.device("cpu"), plan=NS(geometry=g), gate_row_tiles=False,
                   decode_output_bmm=False, decode_input_bmm=False)
        for name, sizes in (("qkv", (16, 8, 8)), ("gate_up", (24, 24))):
            site = dict(rank=0, layer=0, name=name, site=name, planned=1, applicable=1, exclusion=None)
            stage.fusion_sites = Mock(return_value=[site])
            weights = torch.ones((1+sum(sizes), g.hidden_size), dtype=torch.bfloat16)[1:].split(sizes)
            targets = [key for key, _, kind in PROJECTIONS if kind in (
                ("q_proj", "k_proj", "v_proj") if name == "qkv" else ("gate_proj", "up_proj"))]
            offsets = {canonical(0, key): w.storage_offset()*w.element_size()
                       for key, w in zip(targets, weights, strict=True)}
            for m in (1, 3):
                job = dict(phase="decode", lengths=[1]*m, head_rows=list(range(m)))
                x = torch.ones((1,m,g.hidden_size), dtype=torch.bfloat16)
                events = []
                with fusion_scope([name], events.append):
                    fused_projection(name, x.as_strided(x.shape, (0, 0 if m == 1 else g.hidden_size, 1)),
                                     weights, layer=0)
                record, = events

                def check(row):
                    _fusion(stage, job, [row], (), {}, {}, weight_offsets=offsets)

                check(record)
                with self.assertRaisesRegex(ValueError, "fusion fields"):
                    check(dict(record,prior_policy="another"))
                moved = deepcopy(record)
                moved["detail"]["storage_offsets"] = [v+1 for v in record["detail"]["storage_offsets"]]
                with self.assertRaisesRegex(ValueError, "weight placement"):
                    check(moved)
                for updates in (dict(implementation="unexpected"), dict(output_bmm={}), dict(row_bmm={})):
                    with self.assertRaises(ValueError):
                        check(dict(record, detail=dict(record["detail"], **updates)))
                for key in ("inputs", "outputs"):
                    for operands in (record[key][:-1], record[key] + record[key][:1]):
                        with self.assertRaises(ValueError):
                            check(dict(record, **{key: operands}))
                    for i in range(len(record[key])):
                        for field in ("shape", "stride"):
                            bad = deepcopy(record)
                            bad[key][i][field][-1] += 1
                            with self.assertRaises(ValueError):
                                check(bad)

    def test_policy_receipts_do_not_infer_new_fields(self):
        old = dict(nested_decode=False, gate_row_tiles=False)
        new = dict(old, decode_output_bmm=False, lower_right_prefill=False)
        current = dict(new, decode_input_bmm=False)
        for arm in "ABCD":
            self.assertEqual({k: controls(arm, [], 0, 0, 512)[k] for k in current}, current)
        check_policies({}, {}, legacy=True)
        check_policies(old, old, legacy=True)
        check_policies(new, old, legacy=False)
        check_policies(current, new, legacy=False)
        for receipt, options in (({}, old), ({}, new), (old, new), (new, current), (old, current)):
            with self.assertRaises(ValueError):
                check_policies(receipt, options, legacy=True)
        with self.assertRaises(ValueError):
            check_policies({}, {}, legacy=False)
        for flags in (old, new, current):
            for key in flags:
                enabled = dict(flags, **{key: True})
                check_policies(enabled, enabled, legacy=False)
                for bad in (flags, {k: v for k, v in flags.items() if k != key}, dict(flags, **{key: 1})):
                    with self.assertRaises(ValueError):
                        check_policies(bad, enabled, legacy=True)
                with self.assertRaises(ValueError):
                    check_policies(enabled, flags, legacy=False)

    def test_decode_input_policy_fails_before_timing_io(self):
        for flag in (True, None, 1, 0, "false"):
            with self.assertRaisesRegex(ValueError, "diagnostic only"):
                timing_validate(None, dict(timing=True, options=dict(decode_input_bmm=flag)))

    def test_input_selection_is_local_to_one_rank(self):
        choices = {}
        a = dict(member_widths=[32,16,16], algorithm_id=1, custom_option=2, alignment_bytes=[2]*4)
        _bind_input_algorithms(choices, {(0, "qkv"): a})
        _bind_input_algorithms(choices, {(1, "qkv"): a})
        for update in (dict(algorithm_id=3), dict(custom_option=7), dict(alignment_bytes=[2,4,2,2])):
            b = dict(a, **update)
            _bind_input_algorithms({}, {(0, "qkv"): b})
            _bind_input_algorithms({}, {(0, "qkv"): a, (0, "gate_up"): dict(b, member_widths=[64,64])})
            with self.assertRaisesRegex(ValueError, "rank-local"):
                _bind_input_algorithms(choices, {(2, "qkv"): b})

    def test_decode_head_bmm_tiles_and_separate_algorithm_lifetime(self):
        from layer_streaming.input_bmm import CAPABILITY, LIBRARY_VERSION

        g = NS(num_attention_heads=6, num_key_value_heads=2, head_dim=8, intermediate_size=96, hidden_size=64)
        plan = NS(geometry=g, vocab=NS(stream_lm_head=True, lm_head_name="lm_head.weight"))
        stage = NS(device=torch.device("cuda:0"), plan=plan, fusions=(), rank=NS(kv_layer_ids=()),
                   options=dict(dense_compute_mode="packed_live_rows"), gate_row_tiles=False,
                   decode_head_bmm=True, decode_input_bmm=True, decode_output_bmm=False, decode_o_lt=False)
        owners, k = [7,3,8], g.hidden_size
        job = dict(phase="decode", ids=owners)
        tiles = [(0,16), (16,16), (32,1)]

        def record(start, n):
            m = len(owners)
            desc = dict(input_shape=[n,m,k], weight_shape=[n,k,1], output_shape=[n,m,1],
                        input_stride=[0,k,1], weight_stride=[k,1,1], output_stride=[1,n,1],
                        member_widths=[n], status=0, state=0, workspace_bytes=0, weight_offset=0,
                        capability=CAPABILITY, library_version=LIBRARY_VERSION, algorithm_id=n, custom_option=0,
                        member_algorithms=[[n,0]], alignment_bytes=[16,8,2,2], address_modulo=[0]*4,
                        batch_stride_bytes=[0,2*k,2,2])
            return dict(phase="decode", layer=None, operation="lm_head", mode="packed_live_rows",
                        logical_width=m, owner_ids=owners, rows_per_owner=[1]*m, b=None, t=None,
                        m=m, n=n, k=k, input_shape=[m,k], weight_shape=[n,k], output_shape=[m,n],
                        dtype="torch.bfloat16", device="cuda:0", storage="streamed", vocab_start=start,
                        implementation="head_bmm", head_bmm=desc)

        def check(rows):
            args = (stage, job, rows, (), [[(rid,1) for rid in owners]], tiles)
            source, heads = _gemms(*args)
            self.assertEqual(source, {})
            self.assertEqual(list(heads), [s for s,n in tiles])
            _bind_input_algorithms({}, heads)

        rows = [record(*t) for t in tiles]
        check(rows)
        full = dict(event="gemm",session="local",rank=0,pid=1,thread=3,time_ns=31,microbatch=1)
        check([dict(r,**full) for r in rows])
        for i, change in (
            (0, lambda r:r.update(prior_policy="torch.linear")),
            (0, lambda r:r.update(session="local")),
            (1, lambda r:r.update(**full,math_policy=None)),
            (2, lambda r:r.update(fallback_reason=False)),
            (0, lambda r:r.update(input_bmm={})),
            (0, lambda r:r["head_bmm"].update(input_bmm={})),
            (1, lambda r:r["head_bmm"].update(extra_operand=True)),
            (2, lambda r:r["head_bmm"].update(library_version="unknown")),
            (1, lambda r:r["head_bmm"].update(weight_offset=16*k)),
            (0, lambda r:r["head_bmm"].update(algorithm_id=7, member_algorithms=[[7,0]])),
            (2, lambda r:r["head_bmm"].update(output_stride=[1,16,1])),
            (2, lambda r:r["head_bmm"].update(workspace_bytes=False)),
            (1, lambda r:r["head_bmm"].update(member_widths=[8,8])),
            (1, lambda r:r.update(vocab_start=0)),
            (0, lambda r:r.update(implementation="linear")),
        ):
            copy = deepcopy(rows)
            change(copy[i])
            with self.assertRaises(ValueError):
                check(copy)
        for op, phase, m in (("lm_head","prefill",3), ("lm_head","decode",1), ("o_proj","decode",3)):
            with self.assertRaises(ValueError):
                _projection_impl(stage, phase, op, m, 16, k, rows[0])
            self.assertIsNone(_projection_impl(stage, phase, op, m, 16, k, {}))
        stage.decode_head_bmm = False
        with self.assertRaises(ValueError):
            check(rows)
        stage.decode_head_bmm = True
        tiles = [(0,33)]
        rows = [record(*tiles[0])]
        rows[0].update(storage="resident")
        plan.vocab.stream_lm_head = False
        plan.aliases = {"lm_head.weight":"embedding"}
        plan.resident = [NS(weight_name="embedding", device_offset=64)]
        with self.assertRaisesRegex(ValueError, "Head BMM weight placement"):
            check(rows)
        rows[0]["head_bmm"]["weight_offset"] = 32
        check(rows)

    def test_decode_o_projection_domain_and_algorithm_lifetime(self):
        from layer_streaming.input_bmm import CAPABILITY, LIBRARY_VERSION

        g = NS(num_attention_heads=6, head_dim=8, hidden_size=64)
        stage = NS(device=torch.device("cuda:0"), plan=NS(geometry=g), gate_row_tiles=False,
                   options=dict(dense_compute_mode="packed_live_rows"), decode_input_bmm=False,
                   decode_output_bmm=True, decode_o_lt=True, decode_down_warp=False)
        m, n, k = 3, g.hidden_size, g.num_attention_heads*g.head_dim
        views = dict(input_shape=[n,m,k], weight_shape=[n,k,1], output_shape=[n,m,1],
                     input_stride=[0,k,1], weight_stride=[k,1,1], output_stride=[1,n,1])
        desc = dict(views, member_widths=[n], member_algorithms=[[5,2]], algorithm_id=5, custom_option=2,
                    status=0, state=0, workspace_bytes=0, weight_offset=0,
                    capability=CAPABILITY, library_version=LIBRARY_VERSION, alignment_bytes=[16,8,2,2],
                    address_modulo=[0]*4, batch_stride_bytes=[0,2*k,2,2])
        row = dict(implementation="output_lt", output_lt=desc)
        old = dict(implementation="output_bmm", output_bmm=views)
        args = (stage,"decode","o_proj",m,n,k)
        self.assertEqual(_projection_impl(*args,row), desc)
        for bad in (old, {}, dict(row, output_bmm={}), dict(row, input_bmm={}), dict(row, head_bmm={})):
            with self.assertRaises(ValueError):
                _projection_impl(*args,bad)
        for update in (dict(extra_operand=True), dict(status=False), dict(capability=[8,8]),
                       dict(member_widths=[n//2]*2), dict(library_version="unknown"), dict(output_stride=[1,1,1])):
            with self.assertRaises(ValueError):
                _projection_impl(*args,dict(row, output_lt=dict(desc,**update)))
        for op, phase, size in (("o_proj","prefill",m), ("o_proj","decode",1), ("down_proj","decode",m)):
            with self.assertRaises(ValueError):
                _projection_impl(stage,phase,op,size,n,k,row)
            _projection_impl(stage,phase,op,size,n,k,old if op == "down_proj" else {})
        with self.assertRaisesRegex(ValueError, "geometry"):
            _projection_impl(stage,"decode","o_proj",m,n,n,row)
        stage.decode_o_lt = False
        _projection_impl(*args,old)
        with self.assertRaises(ValueError):
            _projection_impl(*args,row)
        stage.decode_o_lt, stage.decode_output_bmm = True, False
        with self.assertRaises(ValueError):
            _projection_impl(*args,row)

        # Separate planners can use different algorithms for equal N.
        inputs, output = {}, {}
        another = dict(desc, algorithm_id=7, member_algorithms=[[7,2]])
        _bind_input_algorithms(inputs, {(0,"o_proj"):desc, (0,"q_proj"):another}, output_by_width=output)
        self.assertNotEqual(inputs[n], output[n])
        with self.assertRaisesRegex(ValueError, "rank-local"):
            _bind_input_algorithms(inputs, {(1,"o_proj"):another}, output_by_width=output)
        key = "model.layers.2.self_attn.o_proj.weight"
        units = [NS(tensors=[NS(weight_name=key, device_offset=0)])]
        _input_offsets(units, {}, {(2,"o_proj"):desc})
        with self.assertRaisesRegex(ValueError, "weight placement"):
            _input_offsets(units, {key:128}, {(2,"o_proj"):desc})
        _input_offsets(units, {key:128}, {(2,"o_proj"):dict(desc, weight_offset=64)})

    def test_down_warp_scope_grid_and_placement(self):
        from layer_streaming.down_warp import SOURCE_SHA256

        g = NS(hidden_size=65, intermediate_size=193)
        stage = NS(device=torch.device("cuda:0"), plan=NS(geometry=g), gate_row_tiles=False,
                   options=dict(dense_compute_mode="packed_live_rows"), decode_input_bmm=False,
                   decode_output_bmm=True, decode_o_lt=False, decode_down_warp=True)
        n, k = g.hidden_size, g.intermediate_size
        def record(m):
            return dict(implementation="down_warp", down_warp=dict(
                input_shape=[1,m,k], input_stride=[m*k,k,1], weight_shape=[n,k], weight_stride=[k,1],
                output_shape=[1,m,n], output_stride=[m*n,n,1], weight_offset=0,
                grid=[9,(m+3)//4,1], block=[256,1,1], workspace_bytes=0, lanes=32, group_width=7,
                rows_per_warp=4, source_sha256=SOURCE_SHA256, kernel="decode_down_warp",
                accumulator="fp32", rounding="rn_bf16"))

        def down(m, row):
            return _projection_impl(stage,"decode","down_proj",m,n,k,row)

        for count in (2,4,5,4*65535):
            self.assertEqual(down(count,record(count)), record(count)["down_warp"])
        for count in (1,4*65535+1):
            with self.assertRaises(ValueError):
                down(count,record(count))
        row = record(5)
        desc = row["down_warp"]
        for field in desc:
            bad = deepcopy(row)
            bad["down_warp"].pop(field)
            with self.assertRaises(ValueError):
                down(5,bad)
        for change in (dict(weight_offset=False),dict(grid=[9,1,1]),dict(input_stride=[0,k,1]),
                       dict(block=[256,1,True]),dict(lanes=32.0),dict(workspace_bytes=False),
                       dict(extra=True),dict(source_sha256="other"),dict(accumulator="bf16")):
            with self.assertRaises(ValueError):
                down(5,dict(row, down_warp=dict(desc,**change)))
        for name in ("head_bmm","input_bmm","output_bmm","output_lt","row_bmm","column_bmm"):
            with self.assertRaises(ValueError):
                down(5,dict(row,**{name:{}}))
        for op,phase in (("down_proj","prefill"),("o_proj","decode"),("gate_proj","decode")):
            with self.assertRaises(ValueError):
                _projection_impl(stage,phase,op,5,n,k,row)
        key = "model.layers.1.mlp.down_proj.weight"
        units = [NS(tensors=[NS(weight_name=key, device_offset=0)])]
        _input_offsets(units, {}, {(1,"down_proj"):desc})
        with self.assertRaisesRegex(ValueError, "weight placement"):
            _input_offsets(units, {key:128}, {(1,"down_proj"):desc})
        _input_offsets(units, {key:128}, {(1,"down_proj"):dict(desc, weight_offset=64)})
        stage.decode_output_bmm = False
        with self.assertRaises(ValueError):
            down(5,row)
        stage.decode_down_warp, stage.decode_output_bmm = False, True
        with self.assertRaises(ValueError):
            down(5,row)

    def test_decode_input_bmm_geometry_and_placement(self):
        from layer_streaming.input_bmm import CAPABILITY, LIBRARY_VERSION

        g = NS(num_attention_heads=6, num_key_value_heads=2, head_dim=8, intermediate_size=96)
        stage = NS(device=torch.device("cuda:0"), plan=NS(geometry=g), decode_input_bmm=True,
                   options=dict(dense_compute_mode="packed_live_rows"), gate_row_tiles=True,
                   decode_output_bmm=True)
        widths = {"q_proj": [48], "k_proj": [16], "v_proj": [16], "qkv": [48,16,16],
                  "gate_proj": [96], "up_proj": [96], "gate_up": [96,96]}
        for op, parts in widths.items():
            m, n, k = 5, sum(parts), 64
            desc = dict(input_shape=[n,m,k], weight_shape=[n,k,1], output_shape=[n,m,1],
                        input_stride=[0,k,1], weight_stride=[k,1,1], output_stride=[1,n,1],
                        member_widths=parts, status=0, state=0, workspace_bytes=0, weight_offset=64,
                        capability=CAPABILITY, library_version=LIBRARY_VERSION, algorithm_id=1, custom_option=2,
                        member_algorithms=[[1,2] for _ in parts],
                        alignment_bytes=[16,8,2,2], address_modulo=[0]*4, batch_stride_bytes=[0,2*k,2,2])
            row = dict(implementation="input_bmm", input_bmm=desc)
            args = (stage, "decode", op, m, n, k)
            self.assertEqual(_projection_impl(*args, row), desc)
            if op == "gate_proj":
                # Metadata only. Vary one descriptor dimension, never allocate a matrix.
                for axis in range(3):
                    for bound in ((1 << 31) - 1, 1 << 31):
                        dims = [m,n,k]
                        dims[axis] = bound
                        rows, cols, depth = dims
                        entry = dict(desc, member_widths=[cols], alignment_bytes=[2]*4,
                                     input_shape=[cols,rows,depth], weight_shape=[cols,depth,1],
                                     output_shape=[cols,rows,1], input_stride=[0,depth,1],
                                     weight_stride=[depth,1,1], output_stride=[1,cols,1],
                                     batch_stride_bytes=[0,2*depth,2,2])
                        probe = (stage, "decode", op, *dims, dict(row, input_bmm=entry))
                        if bound < 1 << 31:
                            self.assertEqual(_projection_impl(*probe), entry)
                        else:
                            with self.assertRaisesRegex(ValueError, "dimensions"):
                                _projection_impl(*probe)
            # Even synchronized copies must be representable by the runtime ABI.
            for field in ("algorithm_id", "custom_option", "alignment_bytes"):
                max_value = (1 << 30) if field == "alignment_bytes" else (1 << 31) - 1
                for value in (max_value, 1 << 31):
                    altered = deepcopy(row)
                    entry = altered["input_bmm"]
                    if field == "alignment_bytes":
                        entry[field][0] = value
                    else:
                        entry[field] = value
                        for member in entry["member_algorithms"]:
                            member[int(field == "custom_option")] = value
                    if value < 1 << 31:
                        self.assertEqual(_projection_impl(*args, altered), entry)
                    else:
                        with self.assertRaises(ValueError):
                            _projection_impl(*args, altered)
            for field in desc:
                bad = dict(desc, **{field: None})
                with self.subTest(op=op, field=field), self.assertRaises(ValueError):
                    _projection_impl(*args, dict(row, input_bmm=bad))
            for bad in ({}, dict(row, output_bmm={}), dict(row, column_bmm={}),
                        dict(row, input_bmm=dict(desc, output_bmm={})),
                        dict(row, input_bmm=dict(desc, extra_operand=True)),
                        dict(row, input_bmm=dict(desc, library_version="unknown")),
                        dict(row, input_bmm=dict(desc, alignment_bytes=[16,8,4,4])),
                        dict(row, input_bmm=dict(desc, alignment_bytes=[3,2,2,2])),
                        dict(row, input_bmm=dict(desc, workspace_bytes=1)),
                        dict(row, input_bmm=dict(desc, algorithm_id=3)),
                        dict(row, input_bmm=dict(desc, custom_option=True))):
                with self.assertRaises(ValueError):
                    _projection_impl(*args, bad)
            for phase, size in (("prefill", m), ("decode", 1)):
                with self.assertRaises(ValueError):
                    _projection_impl(stage, phase, op, size, n, k, row)
                self.assertIsNone(_projection_impl(stage, phase, op, size, n, k, {}))
        gate, up = ("model.layers.2.mlp." + op + "_proj.weight" for op in ("gate", "up"))
        size = 2*g.intermediate_size*k
        units = [NS(tensors=[NS(weight_name=gate, device_offset=0), NS(weight_name=up, device_offset=size)])]
        for offsets, expected in (({}, 0), ({gate: 256, up: size+256}, 128)):
            record = dict(weight_offset=expected, input_shape=[2*g.intermediate_size,m,k],
                          member_widths=[g.intermediate_size]*2)
            _input_offsets(units, offsets, {(2,"gate_up"): record})
            with self.assertRaises(ValueError):
                _input_offsets(units, offsets, {(2,"gate_up"): dict(record, weight_offset=expected+1)})
            with self.assertRaises(ValueError):
                _input_offsets(units, {**offsets, up: size+2}, {(2,"gate_up"): record})

    def test_physical_decode_output_columns(self):
        stage = NS(device=torch.device("cuda:0"), decode_output_bmm=True)
        row = dict(implementation="output_bmm", output_bmm=dict(
            input_shape=[112,5,48], weight_shape=[112,48,1], output_shape=[112,5,1],
            input_stride=[0,48,1], weight_stride=[48,1,1], output_stride=[1,112,1]))
        for op in ("o_proj", "down_proj"):
            args = (stage, "decode", op, 5, 112, 48)
            self.assertTrue(_output_tiles(*args, row))
            for field in row["output_bmm"]:
                bad = deepcopy(row)
                bad["output_bmm"][field][0] += 1
                with self.assertRaises(ValueError):
                    _output_tiles(*args, bad)
            for bad in ({}, dict(row, row_bmm={}), dict(row, implementation="column_bmm"),
                        dict(row, output_bmm=dict(row["output_bmm"], head_bmm={})),
                        dict(row, output_bmm=dict(row["output_bmm"], output_stride=[1,112,True]))):
                with self.assertRaises(ValueError):
                    _output_tiles(*args, bad)
        for phase, op, m in (("prefill", "o_proj", 5), ("decode", "gate_proj", 5), ("decode", "o_proj", 1)):
            args = (stage, phase, op, m, 112, 48)
            self.assertFalse(_output_tiles(*args, {}))
            with self.assertRaises(ValueError):
                _output_tiles(*args, row)

    def test_aligned_and_misaligned_suffix_receipts(self):
        geom = NS(num_attention_heads=6, num_key_value_heads=2, head_dim=32)
        execution = NS(nested_decode=False, lower_right_prefill=True)
        stage = NS(plan=NS(geometry=geom), attention_mode="bucketed_sdpa", device=torch.device("cuda:0"),
                   rank=NS(kv_layer_ids=[5], layer_start=5), phase_workspace_bounds=(1 << 20, 1 << 20),
                   capability=NS(page_size=16, phase_routes=(("prefill", "p"), ("decode", "d")),
                                 execution=execution))
        ids = [14, 8]
        job = dict(phase="prefill", ids=ids, lengths=[9, 7], starts=[8, 8])
        data = dict(layer=0, request_ids=ids, engine_invoked=True, configured_provider="d",
                    dispatcher_selected="p", dispatcher_backend="p", engine="p", fallback=False, fallback_reason="unavailable",
                    unresolved_error=False, route_result="engine_returned", status="submitted",
                    workload="chunked_prefill", error="unavailable", execution_path="paged_dispatcher",
                    fence_pending=True)
        row = dict(layer=5, phase="prefill", owner_ids=ids, positions=[8, 8], indices=[0, 1],
                   q_lengths=[9, 7], kv_lengths=[17, 15], batch_size=2, groups=3,
                   q_shape=[2,6,9,32], k_shape=[2,6,17,32], v_shape=[2,6,17,32], output_shape=[2,6,9,32],
                   backend="flash", mask_kind="lower_right", is_causal=False, mask_shape=None, scale=1/sqrt(32),
                   mask_bytes=0, kv_alignment_columns=0, kv_padding_tokens=2, q_padding_tokens=2,
                   logical_score_elements=1548, physical_score_elements=1836, valid_score_elements=1206,
                   extra_score_elements=288, kv_gather_bytes=8704, gqa_expansion_bytes=26112,
                   workspace_bytes=bucketed_workspace(2, 17, 9, 16, 6, 2, 32, 2, 16))

        def verify(**kw):
            trace = dict(attention_route=[_route(data)], attention_group=[dict(row, **kw)])
            return _attention(stage, job, trace, dict(rank_sdpa=[]), [17, 15])

        self.assertEqual(verify(), [ids])
        for key, bad in dict(request_id=ids[0], kv_length=17, token_step=1, session_id="pp",
                             attention_call_id=1, residency_path="local", cold_page_migration=False,
                             completion_fence_id="unavailable", host_execute_ms=False).items():
            data[key] = bad
            with self.subTest(field=key), self.assertRaises(ValueError):
                verify()
            del data[key]
        for reason in (None, "unsupported backend", False, ""):
            with self.subTest(reason=reason), self.assertRaises(ValueError):
                data["fallback_reason"] = reason
                verify()
        del data["fallback_reason"]
        with self.assertRaises(ValueError):
            verify()
        data["fallback_reason"] = "unavailable"
        for field, value in dict(q_padding_tokens=0, backend="efficient", mask_kind="suffix", is_causal=True,
                                  requested="auto", masked=False, softmax_scale=1/sqrt(32),
                                  fallback=False, fallback_reason=None, error="failed", unresolved_error=True,
                                  mask_bytes=1, workspace_bytes=row["workspace_bytes"]-1).items():
            with self.subTest(field=field), self.assertRaises(ValueError):
                verify(**{field: value})
        job["starts"][1] = 9
        row.update(positions=[8, 9], kv_lengths=[17, 16], kv_padding_tokens=1,
                   logical_score_elements=1590, valid_score_elements=1248, extra_score_elements=246)
        with self.assertRaises(ValueError):
            verify()
        self.assertEqual(verify(mask_kind="suffix", backend="efficient", mask_shape=[2,1,9,17],
                                mask_bytes=2*9*24*2), [ids])

        from tools.t08_controls import MATH_POLICY, PARTIAL_INPUT_POLICY
        from layer_streaming.attention.paged.native_varlen_abi import VARLEN_OP
        legacy = dict(mask_kind="suffix",backend="efficient",mask_shape=[2,1,9,17],mask_bytes=2*9*24*2)
        packed = dict(mask_kind="varlen_lower_right", operator=VARLEN_OP, is_causal=True,
                      q_shape=[16,6,32], k_shape=[33,6,32], v_shape=[33,6,32], output_shape=[16,6,32],
                      cu_q=[0,9,16], cu_k=[0,17,33], max_q=9, max_k=17,
                      kv_padding_tokens=0, q_padding_tokens=0, physical_score_elements=1590,
                      extra_score_elements=0, gqa_expansion_bytes=25344, packed_kv_bytes=25344)
        stage.math_policy = PARTIAL_INPUT_POLICY
        self.assertEqual(verify(**legacy), [ids])
        with self.assertRaises(ValueError):
            verify(**packed)
        stage.math_policy = MATH_POLICY
        with self.assertRaises(ValueError):
            verify(**legacy)
        self.assertEqual(verify(**packed), [ids])
        for f, value in dict(cu_q=[0,7,16],cu_k=[0,16,33],max_q=True,max_k=16,kv_padding_tokens=1,
                             backend="efficient",operator="aten::scaled_dot_product_attention",scale=.1,
                             positions=[9,8], k_shape=[33,2,32], is_causal=False,mask_shape=[2,1,9,17],
                             packed_kv_bytes=True,physical_score_elements=1836).items():
            with self.subTest(field=f), self.assertRaises(ValueError):
                verify(**dict(packed,**{f:value}))
        execution.lower_right_prefill = False
        with self.assertRaises(ValueError):
            verify(**packed)
        self.assertEqual(verify(**legacy), [ids])

    def test_cuda_options_fail_before_cpu_gather_or_checkpoint_access(self):
        b = sdpa.plan_buckets([1, 1], [31, 32], phase="decode")
        q = torch.ones(2, 4, 64, dtype=torch.bfloat16)
        gather = Mock()
        for bad in (True, 1, 0, None, "false"):
            with self.assertRaises(ValueError):
                sdpa.execute_bucketed(q, b, gather, owner_ids=(8, 4), phase="decode", nested_decode=bad)
            with self.assertRaises(KVUnsupportedError):
                sdpa.prepare_bucketed(NS(query=q), (), 1, "prefill", "cpu", nested_decode=bad)
            for device in ("cpu", "cuda:0"):
                with self.assertRaisesRegex(ValueError, "diagnostic policy"):
                    plan_pipeline_rank(None, ((device, 1),), 0, device=device, gate_row_tiles=bad,
                        page_size=16, page_count=4, max_active=2, max_batch_size=2,
                        max_work_item_tokens=4, prefill_chunk_tokens=2, max_context_tokens=32, top_k=1)
        gather.assert_not_called()

    def test_requestwise_suffix_receipts_follow_each_owner(self):
        ids = [7, 2, 4]
        policy = NS(requestwise_suffix_flash=True)
        stage = NS(attention_mode="requestwise", device=torch.device("cuda:0"),
                   options=dict(dense_compute_mode="packed_live_rows", requestwise_linear=False),
                   plan=NS(geometry=NS(num_attention_heads=6, num_key_value_heads=2, head_dim=32)),
                   rank=NS(kv_layer_ids=[5], layer_start=5),
                   capability=NS(phase_routes=(("prefill", "p"), ("decode", "d")), execution=policy))
        data = dict(layer=0, request_ids=ids, engine_invoked=True, configured_provider="d",
                    dispatcher_selected="p", dispatcher_backend="p", engine="p", fallback=False, fallback_reason="unavailable",
                    unresolved_error=False, route_result="engine_returned", status="submitted",
                    workload="chunked_prefill", error="unavailable", execution_path="paged_dispatcher",
                    fence_pending=True)
        job = dict(phase="prefill", ids=ids, lengths=[5, 3, 1], starts=[0, 13, 8])
        observed = dict(mask_kind="lower_right", backend="flash", mask_bytes=0)

        def tap(j, **extra):
            start, q = job["starts"][j], job["lengths"][j]
            query, key = [1,6,q,32], [1,6,start+q,32]
            return dict(point="rank_sdpa", layer=5, phase=job["phase"], owner_id=ids[j], start=start, length=q,
                        visible=start+q, masked=False, is_causal=start==0 and q>1,
                        padding=[0,0,0], shape=query, q_shape=query, k_shape=key, v_shape=key,
                        dtype="torch.bfloat16", provider="p", **extra)

        def check(*rows):
            trace = dict(attention_route=[_route(data)], attention_group=[])
            self.assertEqual(_attention(stage, job, trace, dict(rank_sdpa=rows), [5,16,9]),
                             [[i] for i in ids])

        row = tap(1, **observed)
        check(tap(0), row, tap(2))
        for k, v in dict(requested="auto", scale=.22, softmax_scale=0.0, mask_shape=None,
                         fallback=True, fallback_reason="unavailable", error="failed",
                         unresolved_error=True, foreign_field=None).items():
            for i in range(3):
                changed = [tap(0), row.copy(), tap(2)]
                changed[i][k] = v
                with self.subTest(field=k, owner=i), self.assertRaises(ValueError):
                    check(*changed)
        for k, v in dict(backend="efficient", mask_kind="suffix", mask_bytes=False, masked=True,
                         owner_id=7, padding=[0,0,1], visible=17, is_causal=True).items():
            with self.subTest(field=k), self.assertRaises(ValueError):
                check(tap(0), dict(row, **{k:v}), tap(2))
        for k in observed:
            with self.assertRaises(ValueError):
                check(tap(0), {f:v for f,v in row.items() if f != k}, tap(2))
            with self.assertRaises(ValueError):
                check(tap(0, **{k:observed[k]}), row, tap(2))
            with self.assertRaises(ValueError):
                check(tap(0), row, tap(2, **{k:observed[k]}))
        policy.requestwise_suffix_flash = False
        check(tap(0), dict(tap(1), masked=True), tap(2))
        with self.assertRaises(ValueError):
            check(tap(0), row, tap(2))
        policy.requestwise_suffix_flash = True
        job.update(phase="decode", lengths=[1]*3, starts=[5,16,9])
        data.update(workload="decode", dispatcher_selected="d", dispatcher_backend="d", engine="d")
        check(tap(0), tap(1), tap(2))
        with self.assertRaises(ValueError):
            check(tap(0), tap(1, **observed), tap(2))

    def test_unpadded_shapes_preserve_owner_identity(self):
        geom = NS(num_attention_heads=4, num_key_value_heads=2, head_dim=64)
        stage = NS(plan=NS(geometry=geom), attention_mode="bucketed_sdpa", device=torch.device("cuda:0"),
                   rank=NS(kv_layer_ids=[5], layer_start=5), phase_workspace_bounds=(1000, 1 << 20),
                   capability=NS(page_size=16, phase_routes=(("prefill", "p"), ("decode", "d")),
                                 execution=NS(nested_decode=True)))
        ids = [8, 4]
        job = dict(phase="decode", ids=ids, lengths=[1, 1], starts=[31, 30])
        data = dict(layer=0, request_ids=ids, engine_invoked=True, configured_provider="d",
                    dispatcher_selected="d", dispatcher_backend="d", engine="d", fallback=False, fallback_reason="unavailable",
                    unresolved_error=False, route_result="engine_returned", status="submitted",
                    workload="decode", error="unavailable", execution_path="paged_dispatcher",
                    fence_pending=True)
        shape = [(4, 32, 64), (4, 31, 64)]
        row = dict(layer=5, phase="decode", owner_ids=ids, positions=[31, 30], indices=[0, 1],
                   q_lengths=[1, 1], kv_lengths=[32, 31], batch_size=2, groups=2,
                   q_shape=[(4, 1, 64)]*2, k_shape=shape, v_shape=shape, output_shape=[(4, 1, 64)]*2,
                   backend="flash", mask_kind="nested", is_causal=False, mask_shape=None, scale=0.125,
                   mask_bytes=0, kv_alignment_columns=0, kv_padding_tokens=0, q_padding_tokens=0,
                   logical_score_elements=252, physical_score_elements=252, valid_score_elements=252,
                   extra_score_elements=0, kv_gather_bytes=32768, gqa_expansion_bytes=64512,
                   workspace_bytes=452560)

        def verify(**kwargs):
            trace = dict(attention_route=[_route(data)],
                         attention_group=[dict(row, **kwargs)])
            return _attention(stage, job, trace, dict(rank_sdpa=[]), [31, 30])

        self.assertEqual(verify(), [ids])
        for field, value in dict(k_shape=shape[::-1], v_shape=[shape[0]]*2, owner_ids=ids[::-1],
                                 requested="auto", masked=True, softmax_scale=.125, fallback=True, foreign_field=1,
                                 scale=0.25, is_causal=0, backend="efficient", mask_kind="suffix",
                                 physical_score_elements=256, kv_padding_tokens=1, workspace_bytes=452561,
                                 mask_shape=[2, 1, 1, 32], gqa_expansion_bytes=0).items():
            with self.subTest(field=field), self.assertRaises(ValueError):
                verify(**{field: value})
        stage.capability.execution.nested_decode = False
        with self.assertRaises(ValueError):
            verify()

    def test_row_bmm_geometry_and_broadcast(self):
        stage = NS(gate_row_tiles=True, device=torch.device("cuda:0"))
        row = dict(implementation="row_bmm", row_bmm=dict(
            input_shape=[2, 120, 256], weight_shape=[2, 256, 512], output_shape=[2, 120, 512],
            input_stride=[30720, 256, 1], weight_stride=[0, 1, 256], output_stride=[61440, 512, 1]))
        for name in ("gate_proj", "up_proj", "gate_up"):
            args = (stage, "prefill", name, 240, 512, 256)
            self.assertTrue(_gate_tiles(*args, row))
            for field in row["row_bmm"]:
                bad = deepcopy(row)
                bad["row_bmm"][field][0] += 1
                with self.assertRaises(ValueError):
                    _gate_tiles(*args, bad)
            with self.assertRaises(ValueError):
                _gate_tiles(*args, {})
        for phase, name, m in (("decode", "gate_up", 240), ("prefill", "gate_up", 193),
                               ("prefill", "qkv", 240), ("prefill", "gate_proj", 128)):
            self.assertFalse(_gate_tiles(stage, phase, name, m, 512, 256, {}))
            with self.assertRaises(ValueError):
                _gate_tiles(stage, phase, name, m, 512, 256, row)

    def test_column_bmm_layout_does_not_overwrite_other_tiles(self):
        stage = NS(gate_row_tiles=True, device=torch.device("cuda:0"))
        args = (stage, "prefill", "gate_up", 193, 480, 256)
        row = dict(implementation="column_bmm", column_bmm=dict(
            input_shape=[3,193,256], weight_shape=[3,256,160], output_shape=[3,193,160],
            input_stride=[0,256,1], weight_stride=[40960,1,256], output_stride=[160,480,1]))
        self.assertTrue(_gate_tiles(*args, row))
        for field in row["column_bmm"]:
            bad = deepcopy(row)
            bad["column_bmm"][field][0] += 1
            with self.assertRaises(ValueError):
                _gate_tiles(*args, bad)
        for bad in ({}, dict(row, row_bmm={}), dict(row, implementation="row_bmm")):
            with self.assertRaises(ValueError):
                _gate_tiles(*args, bad)
