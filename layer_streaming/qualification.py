"""Exact, fail-closed release admission for NEW hybrid executors only.

No production profiles or fact probes are shipped for hybrid execution yet.
Production probes must bind the actual loader/frontend/runtime and supply a
recheck closure; callers cannot pass their own identity, status or evidence.
"""
from dataclasses import dataclass
import re

from .qualification_status import QualificationStatus

_HASH = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True)
class ExecutionIdentity:
    checkpoint: str
    config: str
    tokenizer: str
    chat_template: str
    source: str
    software: str
    device: str
    layer_geometry: str
    state_layout: str
    prefill_route: str
    decode_route: str
    placement: str
    dtype: str
    task: str
    page_size: int
    max_context: int
    max_prefill: int
    widths: tuple
    workspace_bytes: int

    def __post_init__(self):
        digests = (self.checkpoint, self.config, self.tokenizer, self.chat_template,
                   self.source, self.software, self.device, self.layer_geometry,
                   self.state_layout, self.prefill_route, self.decode_route, self.placement)
        if any(type(v) is not str or not _HASH.fullmatch(v) for v in digests):
            raise ValueError("missing immutable fingerprint in execution identity")
        if type(self.dtype) is not str or type(self.task) is not str or not self.dtype or not self.task:
            raise ValueError("missing execution dtype or task")
        if any(type(v) is not int or v < 1 for v in
               (self.page_size, self.max_context, self.max_prefill, self.workspace_bytes)):
            raise ValueError("invalid execution limits")
        if self.max_prefill > self.max_context or type(self.widths) is not tuple or not self.widths or (
            any(type(v) is not int or v < 1 for v in self.widths)
            or self.widths != tuple(sorted(set(self.widths))) or self.widths[0] != 1
        ):
            raise ValueError("invalid execution shape")


@dataclass(frozen=True)
class ProductionEvidence:
    identity: ExecutionIdentity
    # Immutable evidence artifact hashes. These are reviewed at release time, not
    # inferred from the presence of a local benchmark result or an HF status label.
    numerical: str
    lifecycle: str
    stress: str
    performance: str
    oversized: str
    rollback: str
    status: QualificationStatus = QualificationStatus.PRODUCTION

    def __post_init__(self):
        if type(self.identity) is not ExecutionIdentity or self.status is not QualificationStatus.PRODUCTION:
            raise ValueError("not production evidence")
        if any(type(v) is not str or not _HASH.fullmatch(v) for v in
               (self.numerical, self.lifecycle, self.stress, self.performance,
                self.oversized, self.rollback)):
            raise ValueError("missing required production evidence")


# Both are release-owned tuples, not populated from runtime/CLI/checkpoint data.
# A probe is a project-reviewed function of actual instantiated objects. It must
# use verified weights + tokenizer content (not directory names), identity-check
# the registered provider objects and recheck pinned files, device and placement.
_TRUSTED_PROBES = ()
_APPROVED_PROFILES = ()


@dataclass(frozen=True)
class BoundProfile:
    evidence: ProductionEvidence
    recheck: object

    def check(self, *, context, prefill, widths):
        if (type(context) is not int or context < 1 or type(prefill) is not int
                or prefill < 1 or prefill > context or type(widths) is not tuple or not widths
                or any(type(w) is not int or w < 1 for w in widths)):
            raise ValueError("invalid hybrid profile limits")
        live = self.recheck()
        ident = self.evidence.identity
        if type(live) is not ExecutionIdentity or live != ident:
            raise ValueError("bound hybrid execution identity changed")
        if (context > ident.max_context or prefill > ident.max_prefill
                or any(w not in ident.widths for w in widths)):
            raise ValueError("request exceeds qualified hybrid profile")


def require_hybrid_service(binding, executor, runtime, *, mode):
    if mode == "research":
        from .qwen4_state_adapter import Qwen4ResearchCPU
        from .qwen4_streaming_binding import Qwen4ResearchCUDA, Qwen4ResearchSim
        from .qwen4_group_binding import Qwen4GroupResearchCUDA, Qwen4GroupResearchSim
        streaming=(Qwen4ResearchCUDA,Qwen4ResearchSim,Qwen4GroupResearchSim,Qwen4GroupResearchCUDA)
        if (type(binding) not in (Qwen4ResearchCPU,*streaming)
                or executor is not binding or runtime is not binding):
            raise ValueError("research path has no registered bound executor")
        if type(binding) in streaming:
            binding.check_contract()
        return None
    if mode != "production":
        raise ValueError("unknown hybrid service mode")
    for binding_type, probe in _TRUSTED_PROBES:
        if type(binding) is not binding_type:
            continue
        identity, recheck = probe(binding, executor, runtime)
        if type(identity) is not ExecutionIdentity or not callable(recheck):
            raise ValueError("invalid hybrid runtime attestation")
        matches = [record for record in _APPROVED_PROFILES
                   if type(record) is ProductionEvidence and record.identity == identity]
        if len(matches) != 1:
            break
        permit = BoundProfile(matches[0], recheck)
        permit.check(context=1, prefill=1, widths=(1,))
        return permit
    raise ValueError("no exact production qualification for this hybrid execution profile")



@dataclass(frozen=True)
class VerifiedCheckpointFrontend:
    """Enrollment helper for a real, bound fast-tokenizer + immutable checkpoint.

    Intentionally not called by plan-only or each request. A content receipt is
    NOT production qualification, and cannot be passed to the scheduler as one.
    """
    checkpoint: object
    tokenizer_sha256: str
    template_sha256: str
    _root: object
    _frontend: object
    _token_files: tuple

    @staticmethod
    def _tokenizer_facts(frontend):
        from .benchmarking import comparison_fingerprint
        backend = frontend.backend_tokenizer.to_str()
        if not backend:
            raise ValueError("tokenizer backend unavailable")
        # Template and tokenizer identity are independent dimensions.
        return comparison_fingerprint({
            "implementation": (type(frontend).__module__, type(frontend).__qualname__),
            "serialized": backend, "tokens": frontend.special_tokens_map,
            "padding": frontend.padding_side, "truncation": frontend.truncation_side,
            "limit": frontend.model_max_length, "special_ids": tuple(frontend.all_special_ids),
        }), comparison_fingerprint(frontend.chat_template)

    @staticmethod
    def _token_paths(root):
        names = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
                 "added_tokens.json", "vocab.json", "merges.txt", "tokenizer.model",
                 "chat_template.jinja", "chat_template.json")
        return tuple(root / n for n in names) + tuple(sorted((root / "chat_templates").glob("*.jinja")))

    @classmethod
    def capture(cls, root, frontend):
        from pathlib import Path
        from transformers import PreTrainedTokenizerFast
        from .benchmarking import BenchmarkCheckpointIdentity, comparison_fingerprint, _file_stamp, _stream_sha256
        root = Path(root).resolve(strict=True)
        if not isinstance(frontend, PreTrainedTokenizerFast) or Path(frontend.name_or_path).resolve() != root:
            raise ValueError("expected the actual fast tokenizer loaded from this checkpoint")
        declared = cls._token_paths(root)
        if not any(p.is_file() for p in declared):
            raise ValueError("no tokenizer artifacts in checkpoint")
        stamps, hashes = [], {}
        for p in declared:
            if p.resolve().parent not in (root, root / "chat_templates"):
                raise ValueError("tokenizer artifact outside checkpoint")
            stamp = _file_stamp(p) if p.exists() else None
            stamps.append((p,stamp))
            if stamp is not None:
                with p.open("rb") as f:
                    hashes[str(p.relative_to(root))] = _stream_sha256(f)
        bound, template = cls._tokenizer_facts(frontend)
        result = cls(BenchmarkCheckpointIdentity.capture(root),
                     comparison_fingerprint((hashes,bound)), template,
                     root, frontend, (tuple(stamps),bound))
        result.verify_metadata()
        return result

    def verify_metadata(self):
        """Cheap drift alarm only: coarse timestamps cannot prove identical content."""
        from .benchmarking import _file_stamp
        self.checkpoint.verify_unchanged()
        stamps, bound = self._token_files
        if self._token_paths(self._root) != tuple(p for p,_ in stamps) or any(
            (_file_stamp(p) if p.exists() else None) != stamp for p, stamp in stamps
        ):
            raise ValueError("tokenizer artifacts changed since enrollment")
        if self._tokenizer_facts(self._frontend) != (bound,self.template_sha256):
            raise ValueError("live tokenizer or template changed since enrollment")


    def verify(self):
        """Explicit content revalidation for enrollment/maintenance, never a per-token hook.

        A production loader still needs immutable backing or an equivalent trust
        guarantee through its lifetime. Metadata-only checks are not that guarantee.
        """
        self.verify_metadata()
        fresh = type(self).capture(self._root, self._frontend)
        if ((fresh.checkpoint.weights_sha256, fresh.checkpoint.model_config_sha256)
                != (self.checkpoint.weights_sha256, self.checkpoint.model_config_sha256)):
            raise ValueError("checkpoint changed since content enrollment")
        if (fresh.tokenizer_sha256, fresh.template_sha256) != (self.tokenizer_sha256, self.template_sha256):
            raise ValueError("frontend content changed since enrollment")
