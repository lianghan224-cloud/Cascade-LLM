"""Explicit paired streaming work with two sequential, unmodified Native2K attentions."""
from dataclasses import replace

import torch

from .abi import PagedAttentionInput
from . import native_flash_sdpa as b1
from .native_flash_sdpa_b2_2k import NativeFlashSDPAB2_2KDecodeBackend, _SINGLE_2K
from .native_serial_rows import prepare_serial_native_rows

NAME = "native_flash_sdpa_decode_b2_2k_serial_attention"
PAIR_TICK = "native_serial_attention_b2_2k"


class NativeFlashSDPAB2_2KSerialAttentionBackend(NativeFlashSDPAB2_2KDecodeBackend):
    name = NAME
    admission_profile = replace(
        NativeFlashSDPAB2_2KDecodeBackend.admission_profile,
        decode_provider=NAME, operand_layout="repeat_kv_hnd_serial_two_rows",
    )

    def validate_profile(self, policy, prefill, device, geometry, allow_reference=False):
        self._check(policy.attention_backend==self.name,"wrong opt-in provider")
        self._bound_target()
        return self.singleton.validate_profile(
            replace(policy,attention_backend=self.singleton.name),prefill,device,geometry,allow_reference)

    def decode_route(self, request):
        return (("planned_native_singleton" if request.batch_view.batch_size==1 else PAIR_TICK),
                b1.OP_NAME)

    def prepare_decode(self, request):
        if type(request) is PagedAttentionInput and request.batch_view.batch_size==1:
            return super().prepare_decode(request)
        self.validate_profile_request(request)
        self.admit_stream(request.query.device)
        self._check_execution_device(request.query.device)
        self.admit_attention(request.batch_view,request.query,request.query.device,
                             request.causal,request.return_logsumexp,"decode",request.key_pool_view.shape[0])
        return prepare_serial_native_rows(request, singleton=self.singleton, provider=self, tick=PAIR_TICK)
