"""Orthogonal KV-cache policy and capability contracts.

The policy deliberately separates accuracy, storage, dtype, selection, and
reuse.  Presets are only a user-interface convenience and always expand to a
fully explicit :class:`KVPolicy`.
"""

from dataclasses import dataclass, replace
from enum import Enum

from .kv.types import host_index


class KVAccuracy(str, Enum):
    EXACT = "exact"
    QUANTIZED = "quantized"
    SPARSE = "sparse"


class KVStoragePolicy(str, Enum):
    GPU = "gpu"
    GPU_CPU = "gpu_cpu"
    GPU_CPU_NVME = "gpu_cpu_nvme"


class KVDataType(str, Enum):
    BF16 = "bf16"
    FP16 = "fp16"
    INT8 = "int8"
    FP8 = "fp8"
    INT4 = "int4"


class KVSelectionPolicy(str, Enum):
    # The CLI spelling is ``none`` because no pages are omitted.  ``dense`` is
    # accepted by ``normalize_selection`` as a configuration alias.
    DENSE = "none"
    RGKV = "rgkv"
    # Deprecated source-compatibility alias. New reports serialize ``rgkv``.
    QUEST_FLAT = "rgkv"
    QUEST_HEADMEAN_RESEARCH = "quest_headmean_research"
    HIERARCHICAL_QUEST = "hierarchical_quest"
    CENTROID_ONLY = "centroid_only"


class KVReusePolicy(str, Enum):
    REQUEST_ONLY = "request_only"
    # Compatibility alias for the D0/D1 spelling. New reports serialize the
    # canonical `request_only` value.
    NONE = "request_only"
    SESSION = "session"
    PREFIX_MEMORY = "prefix_memory"
    PREFIX_PERSISTENT = "prefix_persistent"


class KVLayout(str, Enum):
    HND = "hnd"


def _normalize(value):
    return str(value).strip().lower().replace("-", "_")


def normalize_selection(value):
    if isinstance(value, KVSelectionPolicy):
        return value
    value = _normalize(value)
    if value in {"none", "dense"}:
        return KVSelectionPolicy.DENSE
    if value in {"rgkv", "quest", "quest_flat"}:
        return KVSelectionPolicy.RGKV
    return KVSelectionPolicy(value)


def normalize_reuse(value):
    if isinstance(value, KVReusePolicy):
        return value
    value = _normalize(value)
    if value in {"none", "off", "request", "request_only"}:
        return KVReusePolicy.REQUEST_ONLY
    if value in {"memory", "prefix_memory"}:
        return KVReusePolicy.PREFIX_MEMORY
    if value in {"persistent", "prefix_persistent"}:
        return KVReusePolicy.PREFIX_PERSISTENT
    return KVReusePolicy(value)


@dataclass(frozen=True)
class KVPolicy:
    schema_version = 1
    provider_abi = 1
    qualification_status = "declared"
    accuracy: KVAccuracy = KVAccuracy.EXACT
    storage: KVStoragePolicy = KVStoragePolicy.GPU
    dtype: KVDataType = KVDataType.BF16
    selection: KVSelectionPolicy = KVSelectionPolicy.DENSE
    reuse: KVReusePolicy = KVReusePolicy.REQUEST_ONLY
    # Experimental R6.8 caller-stream path has no complete hardware qualification.
    # Page selection alone never opts a caller into the device fast path.
    experimental_dense_decode: bool = False
    attention_backend: str = "generic_cuda"
    page_size: int = 16
    # Zero keeps the historical behavior: the GPU pool covers the complete
    # admitted context.  Tiered policies may set an explicit bounded hot
    # cache; the MemoryPlanner validates the combined GPU/CPU byte capacity.
    gpu_hot_budget_bytes: int = 0
    cpu_budget_bytes: int = 0
    nvme_budget_bytes: int = 0
    gpu_migration_slots_bytes: int = 0
    cpu_migration_slots_bytes: int = 0
    gpu_high_watermark_bytes: int = 0
    gpu_low_watermark_bytes: int = 0
    cpu_high_watermark_bytes: int = 0
    cpu_low_watermark_bytes: int = 0
    page_budget: int = 0
    recent_window: int = 0
    # CPU remains the explicit correctness oracle.  The tensorized scorer is
    # opt-in until real-model quality and end-to-end performance are gated.
    rgkv_scorer: str = "cpu_reference"
    rgkv_tiered_decode: bool = False
    # Deprecated constructor compatibility.  New callers and reports use
    # ``rgkv_scorer``; this field is normalized into it and then cleared.
    quest_scorer: str = None

    def __post_init__(self):
        if type(self.experimental_dense_decode) is not bool:
            raise ValueError("experimental_dense_decode must be a bool")
        object.__setattr__(self, "accuracy", KVAccuracy(self.accuracy))
        object.__setattr__(self, "storage", KVStoragePolicy(self.storage))
        object.__setattr__(self, "dtype", KVDataType(self.dtype))
        object.__setattr__(
            self, "selection", normalize_selection(self.selection)
        )
        object.__setattr__(self, "reuse", normalize_reuse(self.reuse))
        object.__setattr__(
            self,
            "attention_backend",
            _normalize(self.attention_backend),
        )
        rgkv_scorer = _normalize(self.rgkv_scorer)
        if self.quest_scorer is not None:
            legacy = _normalize(self.quest_scorer)
            if rgkv_scorer != "cpu_reference" and rgkv_scorer != legacy:
                raise ValueError("conflicting RGKV scorer spellings")
            rgkv_scorer = legacy
            object.__setattr__(self, "quest_scorer", legacy)
        object.__setattr__(self, "rgkv_scorer", rgkv_scorer)
        for name in (
            "page_size",
            "gpu_hot_budget_bytes",
            "cpu_budget_bytes",
            "nvme_budget_bytes",
            "gpu_migration_slots_bytes",
            "cpu_migration_slots_bytes",
            "gpu_high_watermark_bytes",
            "gpu_low_watermark_bytes",
            "cpu_high_watermark_bytes",
            "cpu_low_watermark_bytes",
            "page_budget",
            "recent_window",
        ):
            object.__setattr__(self, name, host_index(getattr(self, name), name))
        if self.page_size <= 0:
            raise ValueError("KV page_size must be positive")
        if not self.attention_backend:
            raise ValueError("attention_backend must be explicit")
        if self.rgkv_scorer not in {"cpu_reference", "torch_tensorized"}:
            raise ValueError(
                "unknown RGKV scorer {!r}".format(self.rgkv_scorer)
            )
        if not isinstance(self.rgkv_tiered_decode, bool):
            raise TypeError("rgkv_tiered_decode must be bool")
        if self.rgkv_tiered_decode and (
            self.storage != KVStoragePolicy.GPU_CPU
            or self.selection != KVSelectionPolicy.RGKV
            or self.rgkv_scorer != "torch_tensorized"
        ):
            raise ValueError(
                "rgkv_tiered_decode requires gpu_cpu, rgkv and torch_tensorized"
            )
        for name in (
            "gpu_hot_budget_bytes",
            "cpu_budget_bytes",
            "nvme_budget_bytes",
            "gpu_migration_slots_bytes",
            "cpu_migration_slots_bytes",
            "gpu_high_watermark_bytes",
            "gpu_low_watermark_bytes",
            "cpu_high_watermark_bytes",
            "cpu_low_watermark_bytes",
            "page_budget",
            "recent_window",
        ):
            if getattr(self, name) < 0:
                raise ValueError("{} must not be negative".format(name))
        self._validate_accuracy_contract()

    def _validate_accuracy_contract(self):
        if self.accuracy == KVAccuracy.EXACT:
            if self.dtype not in {KVDataType.BF16, KVDataType.FP16}:
                raise ValueError(
                    "exact KV requires bf16 or fp16, got {}".format(
                        self.dtype.value
                    )
                )
            if self.selection != KVSelectionPolicy.DENSE:
                raise ValueError("exact KV cannot discard pages")
        elif self.accuracy == KVAccuracy.QUANTIZED:
            if self.dtype not in {
                KVDataType.INT8,
                KVDataType.FP8,
                KVDataType.INT4,
            }:
                raise ValueError("quantized KV requires a low-precision dtype")
            if self.selection != KVSelectionPolicy.DENSE:
                raise ValueError(
                    "quantized accuracy does not include sparse selection"
                )
        elif self.selection == KVSelectionPolicy.DENSE:
            raise ValueError("sparse KV requires an explicit sparse index")

        if self.selection == KVSelectionPolicy.QUEST_HEADMEAN_RESEARCH:
            if (self.storage != KVStoragePolicy.GPU_CPU or self.reuse != KVReusePolicy.REQUEST_ONLY
                    or self.page_budget < 1 or self.recent_window < 1 or self.experimental_dense_decode):
                raise ValueError("Quest research needs gpu_cpu, request_only, positive page and recent "
                                 "budgets, and no dense fast path")
        if (
            self.selection != KVSelectionPolicy.RGKV
            and self.rgkv_scorer != "cpu_reference"
        ):
            raise ValueError(
                "a non-default RGKV scorer requires rgkv selection"
            )

        if (
            self.storage == KVStoragePolicy.GPU
            and (
                self.gpu_hot_budget_bytes
                or self.cpu_budget_bytes
                or self.nvme_budget_bytes
                or self.gpu_migration_slots_bytes
                or self.cpu_migration_slots_bytes
                or self.gpu_high_watermark_bytes
                or self.gpu_low_watermark_bytes
                or self.cpu_high_watermark_bytes
                or self.cpu_low_watermark_bytes
            )
        ):
            raise ValueError(
                "GPU-only KV cannot configure tier budgets, migration slots, "
                "or watermarks"
            )
        if (
            self.storage == KVStoragePolicy.GPU_CPU
            and self.nvme_budget_bytes
        ):
            raise ValueError("gpu_cpu KV cannot reserve an NVMe budget")
        if (
            self.reuse == KVReusePolicy.PREFIX_PERSISTENT
            and self.storage != KVStoragePolicy.GPU_CPU_NVME
        ):
            raise ValueError(
                "persistent prefix reuse requires gpu_cpu_nvme storage"
            )

    def d1_support_errors(self):
        """Return why this policy cannot run on the current D1 backend."""

        errors = []
        if self.accuracy != KVAccuracy.EXACT:
            errors.append("D1 implements exact KV only")
        if self.storage != KVStoragePolicy.GPU:
            errors.append("D1 implements GPU-resident KV only")
        if self.dtype not in {KVDataType.BF16, KVDataType.FP16}:
            errors.append("D1 implements BF16/FP16 KV only")
        if self.selection != KVSelectionPolicy.DENSE:
            errors.append("D1 implements dense page selection only")
        if self.reuse not in {
            KVReusePolicy.REQUEST_ONLY,
            KVReusePolicy.SESSION,
            KVReusePolicy.PREFIX_MEMORY,
        }:
            errors.append("V1 does not implement persistent prefix reuse")
        return tuple(errors)

    def require_d1_supported(self):
        errors = self.d1_support_errors()
        if errors:
            raise NotImplementedError("; ".join(errors))
        return self

    def executable_support_errors(self):
        """Return why the public paged-runtime configuration cannot execute this policy."""

        errors = []
        if self.accuracy not in {KVAccuracy.EXACT, KVAccuracy.SPARSE}:
            errors.append("active paged KV implements exact or sparse accuracy")
        if self.storage not in {
            KVStoragePolicy.GPU,
            KVStoragePolicy.GPU_CPU,
        }:
            errors.append("active NVMe KV stores are not implemented")
        if self.dtype not in {KVDataType.BF16, KVDataType.FP16}:
            errors.append("active paged KV implements BF16/FP16 storage")
        if self.selection == KVSelectionPolicy.QUEST_HEADMEAN_RESEARCH:
            errors.append("Quest needs a private bound sparse research scope; it is not a public execution policy")
        elif self.selection not in {KVSelectionPolicy.DENSE, KVSelectionPolicy.RGKV}:
            errors.append("public execution implements dense and RGKV selection only")
        if self.reuse == KVReusePolicy.PREFIX_PERSISTENT:
            errors.append("persistent prefix reuse is not implemented")
        if self.storage == KVStoragePolicy.GPU_CPU:
            if self.accuracy not in {KVAccuracy.EXACT, KVAccuracy.SPARSE}:
                errors.append("active gpu_cpu KV requires exact or sparse accuracy")
            if self.selection not in {
                KVSelectionPolicy.DENSE,
                KVSelectionPolicy.RGKV,
                KVSelectionPolicy.QUEST_HEADMEAN_RESEARCH,
            }:
                errors.append("public gpu_cpu KV requires dense or RGKV selection")
            if self.reuse != KVReusePolicy.REQUEST_ONLY:
                errors.append("active gpu_cpu KV requires request_only reuse")
            if self.gpu_hot_budget_bytes <= 0:
                errors.append("active gpu_cpu KV requires a GPU hot budget")
            if self.cpu_budget_bytes <= 0:
                errors.append("active gpu_cpu KV requires a pinned CPU budget")
        return tuple(errors)

    def require_executable_supported(self):
        errors = self.executable_support_errors()
        if errors:
            raise NotImplementedError("; ".join(errors))
        return self

    def as_dict(self):
        return {
            "accuracy": self.accuracy.value,
            "storage": self.storage.value,
            "dtype": self.dtype.value,
            "selection": self.selection.value,
            "reuse": self.reuse.value,
            "attention_backend": self.attention_backend,
            "experimental_dense_decode": self.experimental_dense_decode,
            "page_size": self.page_size,
            "gpu_hot_budget_bytes": self.gpu_hot_budget_bytes,
            "cpu_budget_bytes": self.cpu_budget_bytes,
            "nvme_budget_bytes": self.nvme_budget_bytes,
            "gpu_migration_slots_bytes": self.gpu_migration_slots_bytes,
            "cpu_migration_slots_bytes": self.cpu_migration_slots_bytes,
            "gpu_high_watermark_bytes": self.gpu_high_watermark_bytes,
            "gpu_low_watermark_bytes": self.gpu_low_watermark_bytes,
            "cpu_high_watermark_bytes": self.cpu_high_watermark_bytes,
            "cpu_low_watermark_bytes": self.cpu_low_watermark_bytes,
            "page_budget": self.page_budget,
            "recent_window": self.recent_window,
            "rgkv_scorer": self.rgkv_scorer,
            "rgkv_tiered_decode": self.rgkv_tiered_decode,
        }

    def as_rgkv_dict(self):
        return self.as_dict()

    def capability(self):
        """Describe policy schema support without claiming kernel support."""

        result = {
            "schema_version": self.schema_version,
            "provider_abi": self.provider_abi,
            "qualification_status": self.qualification_status,
            "accuracy": tuple(item.value for item in KVAccuracy),
            "storage": tuple(item.value for item in KVStoragePolicy),
            "dtype": tuple(item.value for item in KVDataType),
            "selection": tuple(item.value for item in KVSelectionPolicy),
            "reuse": tuple(item.value for item in KVReusePolicy),
            "rgkv_scorer": ("cpu_reference", "torch_tensorized"),
        }
        if self.selection == KVSelectionPolicy.QUEST_HEADMEAN_RESEARCH:
            result["private_research_scope_required"] = True
            result["public_execution_qualified"] = False
        return result

    @property
    def storage_policy(self):
        return self.storage

    @property
    def format_policy(self):
        return self.dtype

    @property
    def selection_policy(self):
        return self.selection

    @property
    def reuse_policy(self):
        return self.reuse


_PRESETS = {
    "performance": KVPolicy(),
    "balanced": KVPolicy(),
    "reuse": KVPolicy(reuse=KVReusePolicy.PREFIX_MEMORY),
    "long_context": KVPolicy(
        accuracy=KVAccuracy.SPARSE,
        selection=KVSelectionPolicy.RGKV,
        page_budget=256,
        recent_window=2048,
    ),
}


def expand_kv_preset(name, overrides=None):
    key = _normalize(name)
    if key not in _PRESETS:
        raise ValueError("unknown KV preset {!r}".format(name))
    policy = _PRESETS[key]
    values = dict(overrides or {})
    if "selection" in values:
        values["selection"] = normalize_selection(values["selection"])
    return replace(policy, **values)


def kv_page_pool_bytes(
    *,
    layer_count,
    page_count,
    num_key_value_heads,
    page_size,
    head_dim,
    batch_size=1,
    dtype=KVDataType.BF16,
):
    dtype = KVDataType(dtype)
    bits = {
        KVDataType.BF16: 16,
        KVDataType.FP16: 16,
        KVDataType.INT8: 8,
        KVDataType.FP8: 8,
        KVDataType.INT4: 4,
    }[dtype]
    elements = 2  # K and V
    for name, value in (("layer_count", layer_count), ("page_count", page_count),
                        ("batch_size", batch_size), ("num_key_value_heads", num_key_value_heads),
                        ("page_size", page_size), ("head_dim", head_dim)):
        extent = host_index(value, name)
        if extent < 0:
            raise ValueError(name + " must be non-negative")
        elements *= extent
    return (elements * bits + 7) // 8


@dataclass(frozen=True)
class KVCapability:
    attention_type: str
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    supports_mha: bool
    supports_gqa: bool
    supports_mla: bool = False
    supports_mamba_state: bool = False

    @classmethod
    def from_geometry(cls, geometry):
        attention_heads = int(geometry.num_attention_heads)
        kv_heads = int(geometry.num_key_value_heads)
        if attention_heads <= 0 or kv_heads <= 0:
            raise ValueError("attention head counts must be positive")
        if attention_heads % kv_heads:
            raise ValueError("attention heads must be divisible by KV heads")
        return cls(
            attention_type="mha" if attention_heads == kv_heads else "gqa",
            num_attention_heads=attention_heads,
            num_key_value_heads=kv_heads,
            head_dim=int(geometry.head_dim),
            supports_mha=attention_heads == kv_heads,
            supports_gqa=attention_heads != kv_heads,
        )

    def as_dict(self):
        return {
            name: getattr(self, name) for name in self.__dataclass_fields__
        }
