import math
import sys
import threading
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest import mock

import torch

from layer_streaming.attention.paged.abi import PagedAttentionInput
from layer_streaming.attention.paged.dispatcher import PagedAttentionDispatcher, default_paged_registry
from layer_streaming.attention.paged.native_flash_sdpa import (
    NATIVE_FLASH_SDPA_DECODE, OP_NAME, WORKSPACE_BYTES, NativeFlashSDPADecodeBackend,
    native_flash_op, validate_native_flash_profile,
)
from layer_streaming.kv.batch_state import PagedBatchView
from layer_streaming.kv.errors import KVUnsupportedError
from layer_streaming.kv.execution import KVExecutionCoordinator
from layer_streaming.kv.page_view import SelectedPageView
from layer_streaming.kv.runtime import PagedKVRuntime
from layer_streaming.kv.slot_mapping import SlotMapping
from layer_streaming.kv_policy import KVPolicy
from tools.run_llama31 import parse_args

def fixture(n=17, q=1):
    valid = [min(16, n - pos) for pos in range(0, n, 16)]
    ids = [3, 1, 0, 2][:len(valid)]
    def ivec(x):
        return torch.tensor(x, dtype=torch.int32)
    batch = PagedBatchView(
        (1,), ivec([0,q]), ivec([0,len(valid)]), ivec(ids), ivec(range(len(valid))),
        ivec(valid), ivec([n]), ivec([q]), ivec([valid[-1]]), SlotMapping(ivec([]), ivec([])),
        ivec(range(n-q,n)), 16, 0, host_query_lengths=(q,), host_sequence_lengths=(n,),
    )
    selected = SelectedPageView(
        batch.flat_block_table, batch.block_table_indptr, batch.flat_logical_block_ids,
        batch.flat_page_valid_tokens, "dense", True, {},
    )
    k = torch.full((4,8,16,128), -900, dtype=torch.bfloat16)
    v = k.clone()
    for j, (p, length) in enumerate(zip(ids, valid)):
        for t in range(length):
            for h in range(8):
                k[p,h,t] = j * 16 + t + h
                v[p,h,t] = 128 + j * 16 + t + h
    return PagedAttentionInput(
        torch.zeros((q,32,128), dtype=torch.bfloat16), k, v, batch, 16,
        32, 8, 128, 1.0 / math.sqrt(128), True, "bf16", "bf16", selected,
    )

class NativeFlashDecodeTest(unittest.TestCase):
    def setUp(self):
        self.backend = NativeFlashSDPADecodeBackend()

    def test_registry_and_cli_are_opt_in_and_keep_generic_kv(self):
        registry = default_paged_registry()
        explicit = registry.get(NATIVE_FLASH_SDPA_DECODE)
        generic = registry.get("generic_cuda")
        self.assertIs(type(explicit.kv_kernel_backend), type(generic.kv_kernel_backend))
        self.assertIsNone(getattr(generic.attention_backend, "admission", None))
        self.assertEqual(explicit.attention_backend.qualification_status, "experimental")
        self.assertFalse(explicit.attention_backend.is_reference)
        self.assertEqual(explicit.attention_backend.workload_kinds, ("decode",))
        self.assertEqual(explicit.attention_backend.estimate_workspace(fixture()).bytes, WORKSPACE_BYTES)
        for extra, name in (([], "generic_cuda"),
                            (["--kv-attention-backend", NATIVE_FLASH_SDPA_DECODE], NATIVE_FLASH_SDPA_DECODE)):
            with mock.patch.object(sys, "argv", ["run_llama31", "--checkpoint", "local", *extra]):
                self.assertEqual(parse_args().kv_attention_backend, name)

    def test_static_unsupported_cpu_before_gpu_allocation(self):
        with mock.patch("layer_streaming.kv.runtime.GPUKVStore") as allocate:
            with self.assertRaisesRegex(KVUnsupportedError, "before allocation"):
                PagedKVRuntime(layer_count=1, num_query_heads=32, num_kv_heads=8,
                               head_dim=128, page_size=16, page_count=4, device="cpu",
                               dtype=torch.bfloat16, policy=KVPolicy(attention_backend=NATIVE_FLASH_SDPA_DECODE),
                               prefill_backend="gather_sdpa_prefill")
        allocate.assert_not_called()

    def test_static_reject_reference_policy_geometry_and_simulated_other_device(self):
        p = KVPolicy(attention_backend=NATIVE_FLASH_SDPA_DECODE)
        for bad, pre, ref, geom in (
            (p,"reference_paged_exact",False,(32,8,128)),
            (p,"gather_sdpa_prefill",True,(32,8,128)),
            (replace(p,dtype="fp16"),"gather_sdpa_prefill",False,(32,8,128)),
            (replace(p,storage="gpu_cpu"),"gather_sdpa_prefill",False,(32,8,128)),
            (replace(p,accuracy="sparse",selection="rgkv"),"gather_sdpa_prefill",False,(32,8,128)),
            (p,"gather_sdpa_prefill",False,(24,8,128)),
        ):
            with self.subTest(bad=bad, pre=pre, ref=ref, geom=geom):
                with mock.patch.object(torch.cuda, "get_device_capability") as gpu:
                    with self.assertRaises(KVUnsupportedError):
                        validate_native_flash_profile(bad,pre,"cuda:0",geom,ref)
                    gpu.assert_not_called()
        with mock.patch.object(torch.cuda, "get_device_capability",return_value=(8,0)):
            with self.assertRaisesRegex(KVUnsupportedError,"SM86"):
                validate_native_flash_profile(p,"gather_sdpa_prefill","cuda:0",(32,8,128),False)

    def test_unsupported_native_build_or_abi_fails_closed(self):
        with mock.patch.object(torch, "__version__", "future-release"):
            with self.assertRaisesRegex(KVUnsupportedError,"pinned PyTorch"):
                native_flash_op.__wrapped__()
        if torch.__version__ == "2.4.1+cu121":
            with mock.patch.object(torch._C, "_dispatch_has_kernel_for_dispatch_key",return_value=False):
                with self.assertRaisesRegex(KVUnsupportedError,"missing CUDA"):
                    native_flash_op.__wrapped__()

    def test_request_cap_does_not_create_request(self):
        runtime = object.__new__(PagedKVRuntime)
        runtime._lock = threading.RLock()
        runtime._closed = False
        runtime._provider_admission = self.backend
        runtime.request_table = mock.Mock()
        runtime._active_tier_admit = mock.Mock()
        for size in (0, 65, True, 16.0):
            with self.subTest(size=size), self.assertRaisesRegex(KVUnsupportedError,"max_length"):
                runtime.create_request(size)
        runtime.request_table.create.assert_not_called()
        runtime._active_tier_admit.assert_not_called()

    def test_append_rejects_before_transaction_or_copy_and_does_not_double_count(self):
        runtime = SimpleNamespace(_provider_admission=self.backend, ownership=mock.Mock())
        e = KVExecutionCoordinator(runtime)
        state = SimpleNamespace(sequence_length=64,pending_append=None)
        for states, lengths in (((state,),(1,)), ((state,state),(1,1))):
            with self.assertRaises(KVUnsupportedError):
                e.append(states,0,None,None,lengths)
        runtime.ownership.begin_append.assert_not_called()
        pending = SimpleNamespace(sequence_length=64,
                                  pending_append=SimpleNamespace(start=63,token_count=1))
        self.backend.admit_append((pending,), (1,))
        with self.assertRaisesRegex(KVUnsupportedError,"changed within"):
            self.backend.admit_append((pending,), (2,))

    def test_prefill_uses_explicit_gather_not_decode_or_reference(self):
        d = PagedAttentionDispatcher(default_paged_registry(), NATIVE_FLASH_SDPA_DECODE,
                                     prefill_provider_name="gather_sdpa_prefill")
        for phase, n, q in (("full_prefill",1,1),("chunked_prefill",10,5)):
            with self.subTest(phase=phase), mock.patch.object(d.attention_backend,"decode") as decode:
                gather = d.registry.get("gather_sdpa_prefill").attention_backend
                with mock.patch.object(gather, "_execute", return_value="gather-result") as ref, \
                     mock.patch("layer_streaming.attention.paged.dispatcher.detected_architecture",
                                return_value="sm86"):
                    self.backend.admit_attention(fixture(n,q).batch_view,fixture(n,q).query,
                                                 torch.device("cpu"),True,False,phase,4)
                    self.assertEqual(d.execute(fixture(n,q),phase=phase),"gather-result")
                    self.assertEqual(d.last_decision["selected"],"gather_sdpa_prefill")
                    self.assertFalse(d.last_decision["is_reference"])
                    ref.assert_called_once()
                    decode.assert_not_called()

    def test_early_attention_rejects_before_selection(self):
        initial = fixture()
        for name, req, phase, cause, lse, msg in (
            ("lse",initial,"decode",True,True,"no LSE"),
            ("mask",initial,"decode",False,False,"causal query"),
            ("short_suffix",initial,"short_suffix",True,False,"short suffix"),
            ("wrong_q",fixture(17,2),"decode",True,False,"does not match"),
            ("query_fp16",replace(initial,query=initial.query.half()),"decode",True,False,"BF16"),
            ("last_position",replace(initial,batch_view=replace(
                initial.batch_view,query_positions=torch.tensor([15]))),"decode",True,False,"decode position"),
            ("bad_tail",replace(initial,batch_view=replace(
                initial.batch_view,tail_valid_tokens=torch.tensor([2]))),"decode",True,False,"page metadata"),
        ):
            with self.subTest(name=name):
                b = req.batch_view
                fake = SimpleNamespace(_provider_admission=self.backend,active_tier_enabled=False,
                                       num_query_heads=32,head_dim=128,page_count=4,
                                       prepare_batch=mock.Mock(return_value=b),device=torch.device("cpu"),
                                       selection=mock.Mock(),ownership=mock.Mock())
                with mock.patch.object(self.backend,"admit_stream"):
                    with self.assertRaisesRegex((ValueError,KVUnsupportedError),msg):
                        KVExecutionCoordinator(fake).attend(
                            (None,),0,req.query,b.host_query_lengths,phase=phase,
                            causal=cause,return_logsumexp=lse)
                self.assertEqual(fake.selection.mock_calls,[])
                self.assertEqual(fake.ownership.mock_calls,[])

    def test_grouped_operand_replay_uses_valid_slots_and_exact_native_op_contract(self):
        req = fixture()
        q,k,v = req.query.clone(),req.key_pool_view.clone(),req.value_pool_view.clone()
        def op(query,key,value,**kwargs):
            self.assertEqual(query.shape,(1,32,1,128))
            self.assertEqual(key.shape,value.shape)
            self.assertEqual(key.shape,(1,32,17,128))
            self.assertEqual(key[0,4,:,0].tolist(),list(range(1,18)))
            self.assertEqual(value[0,31,:,0].tolist(),list(range(135,152)))
            self.assertEqual(set(kwargs),{"dropout_p","is_causal","return_debug_mask","scale"})
            self.assertEqual(kwargs,dict(dropout_p=0.0,is_causal=False,return_debug_mask=False,
                                         scale=1.0/math.sqrt(128)))
            return (torch.ones_like(query),)
        with mock.patch.object(self.backend,"admit_stream"), \
             mock.patch.object(torch.cuda,"get_device_capability",return_value=(8,6)), \
             mock.patch("layer_streaming.attention.paged.native_flash_sdpa.native_flash_op",return_value=op), \
             mock.patch.object(torch.nn.functional,"scaled_dot_product_attention",
                               side_effect=AssertionError("fallback selector must not run")):
            result = self.backend.decode(req)
        self.assertEqual(result.provider_metrics["native_op"],OP_NAME)
        self.assertIsNone(result.logsumexp)
        self.assertEqual(result.output.shape, (1,32,128))
        self.assertTrue((result.output==1).all())
        for x,y in zip((q,k,v),(req.query,req.key_pool_view,req.value_pool_view)):
            self.assertTrue(torch.equal(x,y))

    def test_native_failure_propagates_without_dispatch_or_global_flag_changes(self):
        req = fixture()
        fail = RuntimeError("native launch failure")
        native = mock.Mock(side_effect=fail)
        with mock.patch.object(self.backend,"admit_stream"), \
             mock.patch.object(torch.cuda,"get_device_capability",return_value=(8,6)), \
             mock.patch("layer_streaming.attention.paged.native_flash_sdpa.native_flash_op",return_value=native), \
             mock.patch.object(torch.nn.functional,"scaled_dot_product_attention") as fallback, \
             mock.patch.object(torch.backends.cuda,"enable_math_sdp") as global_math:
            with self.assertRaises(RuntimeError) as context:
                self.backend.decode(req)
        self.assertIs(context.exception,fail)
        native.assert_called_once()
        fallback.assert_not_called()
        global_math.assert_not_called()

if __name__ == "__main__":
    unittest.main()
