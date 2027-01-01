"""70B CPU-only metadata, ledger, page and trajectory checks. Never open a device."""
from copy import deepcopy
from importlib.util import find_spec
import json
import math
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tools import l40s_large as g3
from tools import practical_oversize_hf as hf
from tools import t06_large as cli
from tools import t06_large_plan as plan
from tools import t06_large_verify as verify


CONFIG = dict(plan.MODEL,torch_dtype="bfloat16",rope_scaling=plan.ROPE)
REQUEST = dict(request_id=1,prompt_tokens=list(range(128)),eos_token_ids=[],seed=0,
               sampling=dict(max_new_tokens=3,temperature=0,top_k=1))


class Metadata(unittest.TestCase):
    def test_only_identifier_changes(self):
        original = deepcopy(REQUEST)
        converted = plan.convert(original,CONFIG)
        self.assertEqual(original,REQUEST)
        self.assertEqual(dict(converted[0],request_id=1),original)
        self.assertEqual(hf.fixed_request(converted,CONFIG,131),(list(range(128)),3))
        for invalid in (original,[original]):
            with self.assertRaises(ValueError):
                hf.fixed_request(invalid,CONFIG,131)
        for delta in (dict(seed=1),dict(seed=False),dict(request_id=True),dict(request_id=2),
                      dict(sampling=dict(original["sampling"],temperature=0.1)),dict(eos_token_ids=[1]),
                      dict(prompt_tokens=[0]*127),dict(prompt_tokens=[True]*128),dict(extra="ignored")):
            with self.subTest(fields=list(delta)),self.assertRaises(ValueError):
                plan.convert(dict(original,**delta),CONFIG)

    def test_all_live_verbs_require_binding_first(self):
        with patch.dict(os.environ,{},clear=True):
            for action in ("prepare",*plan.ACTORS,"grade"):
                with self.subTest(action=action),self.assertRaisesRegex(ValueError,"missing device authorization"):
                    cli.main([action,"--models","missing","--pins","missing","--out","missing/large-plus"])

    def test_frozen_70b_rope_geometry(self):
        plan.check_config(CONFIG)
        for change in (dict(num_attention_heads=32),dict(num_key_value_heads=64),dict(head_dim=64),
                       dict(rope_scaling=None),dict(rope_scaling=dict(plan.ROPE,factor=4.0)),
                       dict(rope_theta=10000),dict(num_hidden_layers=79),dict(hidden_size=4096),
                       dict(mlp_bias=True),dict(tie_word_embeddings=True),dict(torch_dtype="float16")):
            with self.assertRaises(ValueError):
                plan.check_config(dict(CONFIG,**change))
        with self.assertRaises(ValueError):
            plan.layer_shapes(80)
        self.assertEqual(len(plan.shapes()),723)
        self.assertEqual(plan.layer_shapes(79)["model.layers.79.mlp.down_proj.weight"],[8192,28672])
        self.assertEqual(plan.layer_shapes(79)["model.layers.79.self_attn.v_proj.weight"],[1024,8192])

    def test_transpose_alias_gap_and_last_layer_fail(self):
        dims = plan.layer_shapes(79)
        header = {}
        offset = 0
        for name,shape in dims.items():
            end = offset+2*math.prod(shape)
            header[name] = dict(shape=shape,dtype="BF16",data_offsets=[offset,end])
            offset = end
        def verify_header(h):
            return plan.inspect_shard(h,dims,dict.fromkeys(dims,"shard"),"shard")
        self.assertEqual(verify_header(header),(9,1711308800))
        for idx in (1,2,4,5,6):
            bad = deepcopy(header)
            bad[list(bad)[idx]]["shape"].reverse()
            with self.assertRaises(ValueError):
                verify_header(bad)
        for key in ("gap","alias","missing","dtype"):
            bad = deepcopy(header)
            if key=="gap":
                bad[list(bad)[1]]["data_offsets"][0] += 1
            elif key=="alias":
                bad["__metadata__"] = {list(bad)[0]:list(bad)[1]}
            elif key=="missing":
                bad.popitem()
            else:
                bad[list(bad)[0]]["dtype"]="F16"
            with self.assertRaises(ValueError):
                verify_header(bad)

    def test_host_and_slot_layout_above_uint32(self):
        layout = plan.byte_layout()
        self.assertEqual(layout["host"]["model.layers.0.self_attn.q_proj.weight"],4202692608)
        self.assertEqual(layout["host"]["model.norm.weight"],141107412992-16384)
        self.assertEqual(layout["host"]["model.layers.79.self_attn.q_proj.weight"],4202692608+79*1711308800)
        self.assertEqual([s[-1] for s in layout["shards"]["layer_0079.qkv"]],[0,134217728,150994944])
        self.assertEqual(len(layout["base"]),162)

    def test_hf_strict_200_gib_host_floor_only_for_this_contract(self):
        manifest = dict(limits=g3.LIMITS)
        headers = dict(bytes=141107412992,files=[dict(payload_bytes=5*g3.GIB)])
        grant = dict(authorization=dict(host_memory_mib=192*1024),limits=dict(min_free_mib=4096))
        state = dict(rss=g3.GIB,available=201*g3.GIB,cgroup_free=192*g3.GIB,
                     free_cuda=43*g3.GIB,total_cuda=44*g3.GIB)
        def evaluate(**kw):
            return hf.budget(manifest,CONFIG,REQUEST["prompt_tokens"],3,headers,grant,dict(state,**kw))
        self.assertEqual(evaluate()["host"],160*g3.GIB)
        for delta in (dict(available=168*g3.GIB),dict(available=200*g3.GIB),
                      dict(cgroup_free=130*g3.GIB),dict(free_cuda=12*g3.GIB)):
            with self.assertRaises(ValueError):
                evaluate(**delta)
        grant["authorization"]["host_memory_mib"]=160*1024-1
        with self.assertRaises(ValueError):
            evaluate()

    def test_four_arms_retain_two_slots_and_complete_workspaces(self):
        for arm,(prefix,depth) in plan.ARMS.items():
            e = plan.expected(arm)
            extra = prefix*1711276032
            self.assertEqual(e["saved_h2d_per_step_bytes"],extra)
            self.assertEqual(e["request_h2d_bytes"],410708377600-3*extra)
            self.assertEqual(e["request_h2d_bytes"],e["prefill_h2d_bytes"]+2*e["decode_h2d_bytes"])
            self.assertEqual(e["prefetch_depth"],depth)
            self.assertEqual(e["resident_commands"],162+7*prefix)
            b = dict(host_pageable_bytes=141107412992,host_pinned_bytes=1794*g3.MIB,
                     host_load_temp_bytes=2101346304,gpu_resident_bytes=2103984128+extra,
                     gpu_transfer_slots_bytes=1792*g3.MIB,gpu_workspace_bytes=0,
                     gpu_weight_bytes=3983032320+extra,gpu_kv_bytes=45*g3.MIB,
                     gpu_activation_bytes=466681856,gpu_total_bytes=8903998748+extra)
            b["host_total_bytes"]=b["host_pageable_bytes"]+b["host_pinned_bytes"]+b["host_load_temp_bytes"]
            plan.check_budget(b,arm,112131356)
            for key in b:
                with self.subTest(arm=arm,key=key),self.assertRaises(ValueError):
                    plan.check_budget(dict(b,**{key:b[key]-1}),arm,112131356)
            with self.assertRaises(ValueError):
                plan.check_budget(dict(b,gpu_activation_bytes=1,gpu_total_bytes=b["gpu_total_bytes"]-466681855),
                                  arm,112131356)


class Ledger(unittest.TestCase):
    def test_isolated_launch_authority_order_log_and_process_binding(self):
        with tempfile.TemporaryDirectory() as folder:
            parent = Path(folder)
            root,model,pins = parent/"large-plus",parent/g3.MODEL,parent/"pins.json"
            grant = dict(issued_at=5,session_id="test",authorization=dict(expires_at=20))
            g3._save(parent/"binding.json",grant)
            label="large-plus-prepare"
            log = parent/(label+".log")
            log.write_text("CPU envelope",encoding="utf8")
            record = dict(label=label,session_id="test",completed=True,exit_code=0,pid=30,start=8,end=15,
                          log_sha256=g3._digest(log),argv=["python","-B","-m","tools.t06_large","prepare",
                          "--models",str(parent),"--pins",str(pins),"--out",str(root),"--g3",str(parent/"large")])
            g3._save(parent/(label+"-launch.json"),record)
            item = dict(pid=30,started_ns=9*10**9,ended_ns=14*10**9)
            def check(receipt,prior=7):
                return verify.window(root,grant,"prepare",receipt,model,pins,prior=prior)
            self.assertEqual(check(item),15)
            for change in (dict(pid=29),dict(started_ns=0),dict(ended_ns=16*10**9)):
                with self.assertRaises(ValueError):
                    check(dict(item,**change))
            with self.assertRaises(ValueError):
                check(item,prior=11)
            log.write_text("modified",encoding="utf8")
            with self.assertRaises(ValueError):
                check(item)

    def test_ordinary_cumulative_proof_cannot_hide_failure_or_cancellation(self):
        e = plan.expected("resident0")
        tokens = [1,8,17]
        steps = []
        for i in range(3):
            count = i+4
            phase = "decode" if i else "prefill"
            counters = dict(scope="streamed_transformer_units_only",physical_pcie_bytes=None,
                       cumulative_completed_copy_payload_bytes=count*109521666048,
                       cumulative_completed_copy_commands=count*256,completed_work_items=count,capture_errors=0,
                       failed_or_quarantined=False,owned_transfer_slots_live=0,unproved_transfer_slots=0)
            steps.append(dict(step=i,token=tokens[i],thread=22,phase=phase,copy_phase=phase,capture=False,
                       owners=[2],starts=[[0],[128],[129]][i],lengths=[1 if i else 128],fusions=[],
                       precision_count=count,elapsed_s=i+1,embedding=16384 if i else 2097152,
                       copy_payload=109521666048,copy_commands=256,counters=counters))
        sample = dict(request=dict(REQUEST,request_id=2),steps=steps,elapsed_s=4,
                   done=dict(status="finished",finish_reason="length",output_tokens=3),
                   attention=dict(total_calls=480,configured_prefill_calls=160,failed_calls=0,pending_calls=0,
                                  unresolved_error_calls=0,fallback_calls=0),
                   cleanup=dict(active_requests=0,kv_pool_allocated_pages=0,total_pin_count=0,
                                pending_append_fences=0,pending_attention_fences=0,provider_fallback_count=0))
        def check(row):
            return verify.check_request(row,2,"resident0",REQUEST,tokens)
        self.assertEqual(check(sample),e["request_h2d_bytes"])
        for path,value in ((("done","status"),"cancelled"),(("request","seed"),1),
                           (("attention","fallback_calls"),1),(("cleanup","pending_attention_fences"),1),
                           (("steps",1,"thread"),23),(("steps",1,"starts"),[127]),
                           (("steps",2,"owners"),[1]),(("steps",0,"capture"),True),
                           (("steps",1,"fusions"),["qkv"]),(("steps",2,"token"),18),
                           (("steps",2,"counters","failed_or_quarantined"),True),
                           (("steps",2,"counters","unproved_transfer_slots"),1)):
            failed = target = deepcopy(sample)
            for k in path[:-1]:
                target = target[k]
            target[path[-1]] = value
            with self.subTest(path=path),self.assertRaises(ValueError):
                check(failed)

    @staticmethod
    def row(arm):
        offset = 2103984128
        layout = plan.byte_layout()
        prefix,depth = plan.ARMS[arm]
        moved,resident = [],[]
        for i,(unit,shards) in enumerate(layout["shards"].items()):
            items = deepcopy(shards)
            if i<prefix*4:
                for piece in items:
                    piece[-1] = offset
                    offset += piece[3]
                resident.append(dict(unit=unit,shards=items,consumers={s[0]:[[[1],1]] for s in items}))
            else:
                moved.append(dict(unit=unit,shards=items,slot=i%2 if depth else 0,commands=1,
                                  payload_bytes=sum(x[3] for x in items)))
        out = dict(resident_units=[x["unit"] for x in resident],entries=moved,commands=len(moved),
                   payload_bytes=sum(x["payload_bytes"] for x in moved))
        if prefix:
            out.update(resident_entries=resident,resident_completion=dict(
                event_complete=True,device="cuda:0",ordered_by="last_streamed_event"))
        return out,layout

    def test_depth_partition_drain_and_position(self):
        for arm in plan.ARMS:
            row,layout = self.row(arm)
            verify.check_transfers(row,layout,arm,1)
            with self.assertRaises(ValueError):
                verify.check_transfers(row,layout,arm[:-1]+("0" if arm.endswith("2") else "2"),1)
            row["entries"][-1]["shards"][0][2] -= 256
            with self.assertRaises(ValueError):
                verify.check_transfers(row,layout,arm,1)
        for key in ("order","completion","offset","owner","duplicate"):
            row,layout = self.row("resident2")
            e = row["resident_entries"][-1]
            if key=="order":
                row["entries"].reverse()
            elif key=="completion":
                row["resident_completion"]["event_complete"] = False
            elif key=="offset":
                e["shards"][0][-1] -= 256
            elif key=="owner":
                e["consumers"][e["shards"][0][0]] = [[[2],1]]
            else:
                row["resident_entries"].append(e)
            with self.assertRaises(ValueError):
                verify.check_transfers(row,layout,"resident2",1)


@unittest.skipUnless(find_spec("torch"),"requires CPU torch")
class TensorChecks(unittest.TestCase):
    def test_timing_excludes_warmup_and_rejects_changed_rate_or_policy(self):
        from layer_streaming.timing import GenerationTiming
        cfg = dict(model_type="llama",device="cuda:0",checkpoint="test",gpu_weight_budget_bytes=36*g3.GIB,
                   pinned_budget_bytes=4*g3.GIB,kv_page_size=16,kv_page_count=9,resident_prefix_layers=16,
                   policy=dict(prefetch_depth=0,slot_count=2,embedding_mode="streamed",lm_head_mode="resident"))
        times = iter((1,2,9,10,12,13,16,17,18,19,22,23,24,25))
        timer = GenerationTiming(cfg,clock=times.__next__)
        rows = [dict(event="service_startup",rank=0,device="cuda",c6_initialization=timer.ready())]
        samples = []
        for rid,start in enumerate((3,15,21),1):
            request = timer.request(start_at=start,scope="in_process_to_service_queue")
            for _ in range(3):
                request.next_token()
            rec = request.end(3)
            rows.append(dict(event="request_timing",request_id=rid,timing=rec))
            samples.append(dict(elapsed_s=rec["generation_seconds"],
                                steps=[dict(elapsed_s=rec["request_ttft_seconds"]),dict(elapsed_s=rec["generation_seconds"])]))
        rows.append(dict(event="service_shutdown",rank=0,kv_allocated_pages=0))
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            def check(events):
                (folder/"service.jsonl").write_text("\n".join(map(json.dumps,events)),encoding="utf8")
                return verify.service_times(folder,dict(elapsed_s=26),"resident0","test",samples)
            result = check(rows)
            self.assertEqual(result["mean_ttft_s"],1)
            self.assertEqual(result["decode_tokens_s"],1)
            for key in ("request_ttft_seconds","decode_tokens_per_second","actual_new_tokens"):
                bad = deepcopy(rows)
                bad[2]["timing"][key] += 1
                with self.assertRaises(ValueError):
                    check(bad)
            rows[0]["c6_initialization"]["resource_config"]["policy"]["prefetch_depth"]=2
            with self.assertRaises(ValueError):
                check(rows)

    def test_cpu_rank_plan_matches_independent_offsets_reject_joint_forgery(self):
        from layer_streaming.adapter import ExecutionPolicy, LlamaModelAdapter, PlacementMode
        from layer_streaming.placement import build_rank_transformer_placement
        adapter = LlamaModelAdapter()
        policy = ExecutionPolicy.from_config(CONFIG,lm_head_mode=PlacementMode.RESIDENT,vocab_chunk_bytes=4*g3.MIB)
        model = adapter.build_execution_plan(CONFIG,policy)
        raw = model.as_dict()
        verify.check_layout(raw)
        self.assertEqual(list(plan.shapes()),[w.name for w in adapter.enumerate_weights(CONFIG,policy=policy)])
        for arm,(prefix,_) in plan.ARMS.items():
            self.assertEqual(plan.placement(arm),build_rank_transformer_placement(model,prefix).as_dict())
        for kind in ("host","device","resident"):
            bad = deepcopy(raw)
            t = bad["units"][-4]["tensors"][1]
            if kind=="host":
                bad["host_offsets"][t["weight_name"]] += 256
                t["host_offset"] += 256
            elif kind=="device":
                t["device_offset"] += 256
            else:
                bad["resident"][-1]["device_offset"] -= 256
            with self.assertRaises(ValueError):
                verify.check_layout(bad)

    def test_physical_64_8_gather_128_to_129_ignores_poison(self):
        import torch
        from layer_streaming.attention.paged.reference import GatherSDPAPrefillBackend
        from layer_streaming.kv.errors import KVUnsupportedError
        from tests.test_native_varlen_research import request
        from tests.test_native_ragged_prefill_scope import oracle
        for visible in (128,129,130):
            req = request((visible,),(64,8,128),16)
            backend = GatherSDPAPrefillBackend()
            result = backend.prepare_budgeted_dense(req,64*g3.MIB,phase="decode")().output
            self.assertEqual(tuple(result.shape),(1,64,128))
            self.assertEqual(req.batch_view.flat_block_table.numel(),8 if visible==128 else 9)
            torch.testing.assert_close(result.double(),oracle(req),atol=.009,rtol=.02)
            with self.assertRaises(KVUnsupportedError):
                backend.prepare_budgeted_dense(req,1,phase="decode")
            if visible==129:
                req.batch_view.flat_page_valid_tokens[-1] += 1
                with self.assertRaises(KVUnsupportedError):
                    backend.prepare_budgeted_dense(req,64*g3.MIB,phase="decode")

    def test_70b_rope_halves_and_page_crossing(self):
        import torch
        from layer_streaming.kv.rope_kv import cpu_reference
        from tests.test_r6_rope_kv import operands, oracle
        q,k,v,c,s,p,o,kp,vp = operands(64,8,128)
        actual_q,actual_k = cpu_reference(q,k,v,c,s,p,o,kp,vp)
        self.assertTrue(torch.equal(actual_q,oracle(q,c,s)))
        self.assertTrue(torch.equal(actual_k,oracle(k,c,s)))
        for i,(block,slot) in enumerate(zip(p.tolist(),o.tolist(),strict=True)):
            self.assertTrue(torch.equal(kp[block,:,slot],actual_k[i]))
            self.assertTrue(torch.equal(vp[block,:,slot],v[i]))

    def test_chunk_copy_detects_sign_bit_tail_and_transpose(self):
        import torch
        from tools.t06_large_run import compare_bytes
        x = torch.zeros(3,7,dtype=torch.bfloat16)
        y = x.clone()
        scratch = torch.empty(11,dtype=torch.uint8)
        self.assertEqual(compare_bytes(x,y,scratch),42)
        y[-1,-1]=-0.
        self.assertTrue(torch.equal(x,y))
        for other in (y,x.T,x.float()):
            with self.assertRaises(ValueError):
                compare_bytes(x,other,scratch)

    def test_common_prefix_stops_at_first_mismatch_and_rejects_nan(self):
        import torch
        y = torch.zeros(3,g3.VOCAB,dtype=torch.bfloat16)
        y[:,0:11] = torch.arange(11,0,-1).bfloat16()
        self.assertTrue(verify.numerical(y.float(),y)["passed"])
        for i in range(3):
            x = y.float()
            x[i,8] = 12
            metrics = verify.numerical(x,y)
            self.assertFalse(metrics["passed"])
            self.assertEqual(metrics["first_divergence"],127+i)
            self.assertEqual(metrics["excluded_positions"],list(range(128+i,130)))
            self.assertEqual(len(metrics["common_prefix_rows"]),i+1)
        x[-1,-1] = float("nan")
        for bad in (x,x[:,:-1],y):
            with self.assertRaises(ValueError):
                verify.numerical(bad,y)
