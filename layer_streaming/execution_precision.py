"""Numerical contract for the pinned Dense BF16 execution stack.

No driver probing. Observe inside the thread running an authorized forward.
Framework flags are permissions. They cannot prove a cuBLAS reduction tree.
"""
from contextlib import contextmanager
import os
import threading

_ENV = ("CUBLAS_WORKSPACE_CONFIG","CUDA_MODULE_LOADING","NVIDIA_TF32_OVERRIDE",
        "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE","TORCH_CUDNN_SDPA_ENABLED","CUDA_LAUNCH_BLOCKING",
        "PYTORCH_CUDA_ALLOC_CONF","OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS")
_FIXED = dict(schema="cascade.dense.precision.v1", operands="torch.bfloat16",
              matmul="highest",tf32_matmul=False,tf32_cudnn=True,bf16_reduced=True,
              flash_sdp=True,math_sdp=True,efficient_sdp=True,deterministic=False,
              deterministic_warn_only=False,cudnn_deterministic=False,cudnn_benchmark=False,
              autocast_cuda=False,autocast_cpu=False,default_dtype="torch.float32")


def contract():
    return dict(required=dict(_FIXED), env=list(_ENV), observed_only=["cudnn_sdp","cuda_autocast_dtype"],
                kv="bf16",linear="bf16_output_k_reduction_library_policy",
                rms="fp32_variance_round_bf16_before_weight",residual="bf16",
                rope="fp32_freq_bf16_trig_and_rotated_values",head="bf16_scores_then_fp32",
                internal_cublas_reduction="not_observable",specialized_kernel_fast_math=False,
                sdpa_dropout=0.0,thresholds=dict(top1=.99,top5=.98,mean_kl=.001,min_cosine=.995))


def validate_policy(row, card=None):
    if type(row) is not dict or set(row)!=set(_FIXED)|{"thread","pid","env","cudnn_sdp","cuda_autocast_dtype"}:
        raise ValueError("incomplete precision observation")
    if any(type(row[k]) is not type(v) or row[k]!=v for k,v in _FIXED.items()):
        raise ValueError("unexpected Dense precision, SDPA, determinism or autocast policy")
    env=row["env"]
    if (type(env) is not dict or set(env)!=set(_ENV)
            or any(v is not None and type(v) is not str for v in env.values())
            or env["NVIDIA_TF32_OVERRIDE"] not in (None,"0")
            or env["TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"] not in (None,"0")
            or env["TORCH_CUDNN_SDPA_ENABLED"] not in (None,"0")
            or env["CUDA_LAUNCH_BLOCKING"] not in (None,"0")
            or env["CUBLAS_WORKSPACE_CONFIG"] not in (None,":16:8",":4096:8")
            or not all(type(row[k]) is int and row[k]>0 for k in ("thread","pid"))
            or row["cuda_autocast_dtype"] not in ("torch.float16","torch.bfloat16")
            or row["cudnn_sdp"] is not None and type(row["cudnn_sdp"]) is not bool):
        raise ValueError("unbound precision environment or worker")
    if card is not None and any(type(card.get(k)) is not bool or card[k]!=row[k] for k in
            ("tf32_matmul","tf32_cudnn","bf16_reduced","flash_sdp","math_sdp","efficient_sdp")):
        raise ValueError("worker differs from bound execution policy")
    return {k:v for k,v in row.items() if k not in ("thread","pid")}


def observe():
    import torch
    c=torch.backends.cuda
    row=dict(schema=_FIXED["schema"], operands="torch.bfloat16",pid=os.getpid(),thread=threading.get_native_id(),
        matmul=torch.get_float32_matmul_precision(), tf32_matmul=c.matmul.allow_tf32,
        tf32_cudnn=torch.backends.cudnn.allow_tf32,bf16_reduced=c.matmul.allow_bf16_reduced_precision_reduction,
        flash_sdp=c.flash_sdp_enabled(),math_sdp=c.math_sdp_enabled(),efficient_sdp=c.mem_efficient_sdp_enabled(),
        cudnn_sdp=c.cudnn_sdp_enabled() if hasattr(c,"cudnn_sdp_enabled") else None,
        deterministic=torch.are_deterministic_algorithms_enabled(),
        deterministic_warn_only=torch.is_deterministic_algorithms_warn_only_enabled(),
        cudnn_deterministic=torch.backends.cudnn.deterministic,cudnn_benchmark=torch.backends.cudnn.benchmark,
        autocast_cuda=torch.is_autocast_enabled("cuda"),autocast_cpu=torch.is_autocast_enabled("cpu"),
        cuda_autocast_dtype=str(torch.get_autocast_dtype("cuda")),default_dtype=str(torch.get_default_dtype()),
        env={k:os.environ.get(k) for k in _ENV})
    validate_policy(row)
    return row


def verify_observations(steps,card,*,pid=None):
    if not steps:
        raise ValueError("no actual execution policy")
    first=steps[0]["precision"]
    for step in steps:
        obs=step["precision"]
        validate_policy(obs,card)
        if (obs["thread"]!=step["thread"] or type(step["thread"]) is not int or
                obs["pid"]!=(pid if pid is not None else first["pid"]) or
                validate_policy(obs)!=validate_policy(first)):
            raise ValueError("precision drift or wrong execution worker")
    return validate_policy(first)


class WorkerPolicy:
    """Bounded service observation, including the ordinary unprofiled path."""
    def __init__(self):
        self.reference=validate_policy(observe())
        self.last=None
        self.count=0
        self._window=None

    def __call__(self,meta):
        row=observe()
        if validate_policy(row)!=self.reference:
            raise ValueError("service thread changed precision policy")
        self.last=row
        self.count+=1
        if self._window is not None:
            from .dense_fusion import selected
            self._window.append(dict(thread=row["thread"], precision=row, fusions=list(selected()),
                                     owners=list(meta.request_ids), starts=list(meta.starts),
                                     lengths=list(meta.query_lengths), phase=meta.phase))

    @contextmanager
    def window(self):
        """Only mounted between idle boundaries of one bounded measurement."""
        if self._window is not None:
            raise RuntimeError("overlapping worker measurements")
        rows=self._window=[]
        try:
            yield rows
        finally:
            self._window=None
