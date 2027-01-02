"""Private, bounded CPU reference for checking BF16 attention rounding.

Not registered globally. It consumes the same validated paged inputs as the
existing gather backend. Only one request is gathered at a time; it intentionally
materializes BF16 scores/probabilities to reproduce HF eager math, not for serving.
"""
from dataclasses import replace

import torch
from ..attention.paged.abi import PagedAttentionOutput
from ..attention.paged.dispatcher import PagedAttentionRegistry
from ..attention.paged.reference import LegacyGatherSDPAReferenceBackend, _gather_sdpa_rows
from ..kv.kernel_backend import TorchPagedKVKernelBackend
from ..providers.base import PagedProviderBundle


class TinyCPUEagerReference(LegacyGatherSDPAReferenceBackend):
    name = "tiny_cpu_eager_bf16_reference"

    def capability(self):
        return replace(super().capability(), architectures=("cpu",), dtypes=("bf16",),
                       requires_full_score_matrix=True)

    def _estimate(self, base, heads, n, q):
        # BF16 scores/scaled/probabilities + FP32 softmax temp + mask.
        return replace(base, bytes=base.bytes+int(heads)*int(n)*int(q)*12,
                       policy="tiny_cpu_eager_full_scores", contains_full_scores=True)

    def estimate_workspace_shape(self, shape):
        return self._estimate(super().estimate_workspace_shape(shape), shape.num_query_heads,
                              shape.max_sequence_length, shape.max_sequence_length)

    def estimate_workspace(self, request):
        rows = _gather_sdpa_rows(request, exact_dense=True)
        return self._estimate(super().estimate_workspace(request), request.num_query_heads,
                              max(r.visible_length for r in rows), max(r.query_length for r in rows))

    def _execute(self, request, phase, *, checked_rows=None):
        if request.query.device.type != "cpu" or request.query.dtype != torch.bfloat16 or request.return_logsumexp:
            raise ValueError("tiny eager is CPU BF16 only with no logsumexp")
        rows = _gather_sdpa_rows(request, exact_dense=True)
        reserve = self.estimate_workspace(request)
        if len(rows)>4 or max(r.visible_length for r in rows)>256 or reserve.bytes>128*(1<<20):
            raise ValueError("tiny eager reference workspace limit exceeded")
        groups = request.num_query_heads // request.num_kv_heads
        results = []
        for row in rows:
            # exact_dense proves consecutive, zero-based logical full coverage;
            # physical IDs may be discontiguous. Never include invalid tail slots.
            def gather(pool):
                return torch.cat([pool[page, :, :valid] for page, _,valid in row.pages],
                                 dim=1).unsqueeze(0).repeat_interleave(groups, dim=1)
            q = request.query[row.query_start:row.query_end].transpose(0,1).unsqueeze(0)
            k, v = gather(request.key_pool_view), gather(request.value_pool_view)
            scores = torch.matmul(q,k.transpose(-2,-1)) * float(request.softmax_scale)
            if request.causal:
                positions = torch.tensor(row.positions, device=q.device)
                mask = torch.arange(k.shape[-2], device=q.device)[None,:] > positions[:,None]
                scores.masked_fill_(mask, torch.finfo(scores.dtype).min)
            prob = torch.softmax(scores, -1, dtype=torch.float32).to(q.dtype)
            results.append(torch.matmul(prob, v).squeeze(0).transpose(0,1))
        return PagedAttentionOutput(output=torch.cat(results,0), logsumexp=None,
                                    provider_metrics={"provider":self.name,"phase":phase,
                                        "workspace_bytes":reserve.bytes, "full_kv_workspace":True,
                                        "full_score_matrix":True})


def registry():
    provider = TinyCPUEagerReference()
    result = PagedAttentionRegistry()
    result.register(PagedProviderBundle(name=provider.name, attention_backend=provider,
                                        kv_kernel_backend=TorchPagedKVKernelBackend()))
    return result
