"""Pinned ATen CUDA varlen ABI, independent of scheduling recipes."""
from functools import lru_cache
import torch
from ...kv.errors import KVUnsupportedError

VARLEN_OP = "aten::_flash_attention_forward"
VARLEN_SCHEMA = (
    VARLEN_OP + "(Tensor query, Tensor key, Tensor value, Tensor? cum_seq_q, "
    "Tensor? cum_seq_k, SymInt max_q, SymInt max_k, float dropout_p, "
    "bool is_causal, bool return_debug_mask, *, float? scale=None, "
    "SymInt? window_size_left=None, SymInt? window_size_right=None, "
    "Tensor? seqused_k=None, Tensor? alibi_slopes=None) -> "
    "(Tensor output, Tensor softmax_logsumexp, Tensor philox_seed, "
    "Tensor philox_offset, Tensor debug_attn_mask)"
)
def _check(ok, reason):
    if not ok:
        raise KVUnsupportedError("Native Flash varlen: " + reason)


@lru_cache(maxsize=1)
def native_varlen_flash_op():
    _check(torch.__version__ == "2.4.1+cu121" and torch.version.cuda == "12.1",
                   "requires pinned PyTorch 2.4.1+cu121 native Flash varlen ABI")
    try:
        op = torch.ops.aten._flash_attention_forward.default
        available = torch._C._dispatch_has_kernel_for_dispatch_key(VARLEN_OP, "CUDA")
        schema = str(op._schema)
    except (AttributeError, RuntimeError) as error:
        raise RuntimeError("pinned Native Flash varlen CUDA operator is unavailable") from error
    _check(available and schema == VARLEN_SCHEMA, "missing CUDA varlen op/schema")
    return op
