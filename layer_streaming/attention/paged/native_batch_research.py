"""Explicit, non-production Native batch targets. No new kernels or scheduler."""
from dataclasses import dataclass, replace
from ...attention_target import AttentionTarget
from ...kv.errors import KVUnsupportedError


def _classes():
    from .native_flash_sdpa_b2 import NativeFlashSDPAB2DecodeBackend, NativeFlashSDPAMHASerialRowsBackend
    from .native_flash_sdpa_b4_short import NativeFlashSDPAB4ShortBackend
    from .native_flash_sdpa_b2_2k_serial import NativeFlashSDPAB2_2KSerialAttentionBackend
    return (NativeFlashSDPAB2DecodeBackend, NativeFlashSDPAB4ShortBackend,
            NativeFlashSDPAB2_2KSerialAttentionBackend, NativeFlashSDPAMHASerialRowsBackend)


@dataclass(frozen=True)
class NativeBatchResearchPlan:
    """Target hypothesis, not a model/numerical qualification or CLI permission."""
    provider: str
    target: AttentionTarget
    device_index: int = 0

    def __post_init__(self):
        if (type(self) is not NativeBatchResearchPlan or type(self.target) is not AttentionTarget
                or type(self.provider) is not str or self.provider not in {c.name for c in _classes()}
                or type(self.device_index) is not int or self.device_index < 0):
            raise ValueError("unsupported explicit Native batch research scope")

    def check_ordinal(self, device):
        import torch
        device = torch.device(device)
        if device.type != "cuda" or device.index != self.device_index:
            raise KVUnsupportedError("research requires concrete cuda:{}".format(self.device_index))
        return device

    def check_device(self, device):
        import torch
        device = self.check_ordinal(device)
        if not self.target.matches(torch.cuda.get_device_capability(device)):
            raise KVUnsupportedError("research requires CUDA:{} {}".format(self.device_index, self.target.sm))

    def registry(self):
        from .dispatcher import PagedAttentionRegistry
        from .reference import GatherSDPAPrefillBackend
        from ...kv.kernel_backend import TorchPagedKVKernelBackend
        from ...providers.base import PagedProviderBundle
        from ...providers.generic_cuda.paged_attention import GenericCUDAPagedKVKernelBackend
        top = next(c for c in _classes() if c.name == self.provider)
        reg = PagedAttentionRegistry()
        pre = GatherSDPAPrefillBackend()
        reg.register(PagedProviderBundle(pre.name, pre, TorchPagedKVKernelBackend()))
        reg.register(PagedProviderBundle(self.provider, _compose(top, self), GenericCUDAPagedKVKernelBackend()))
        reg._native_batch_research_identity = (reg, self, reg.get(self.provider), reg.get(pre.name))
        return reg

    def verify_registry(self, registry, decode, prefill):
        stamp = getattr(registry, "_native_batch_research_identity", ())
        if (decode != self.provider or prefill != "gather_sdpa_prefill" or len(stamp) != 4
                or stamp[0] is not registry or stamp[1] is not self
                or stamp[2] is not registry.get(decode) or stamp[3] is not registry.get(prefill)
                or stamp[2].attention_backend._bound_target() is not self.target):
            raise ValueError("research registry, target or exact provider binding changed")

    def resolve_service(self, registry):
        from ...batch_service_plan import resolve_phased_batch_service
        return resolve_phased_batch_service(registry, decode=self.provider,
                                            prefill="gather_sdpa_prefill", research_plan=self)


@dataclass(frozen=True)
class _Scope:
    plan: NativeBatchResearchPlan
    owner: object
    profile: object
    original: object
    singleton: object
    lower: object

    def checked(self, owner, _visited=None):
        # A B4 graph shares its B1 object with its lower B2; visit it only once.
        visited = {} if _visited is None else _visited
        identity = id(owner)
        if identity in visited:
            if not visited[identity]:
                raise KVUnsupportedError("cyclic Native research provider graph")
            return self.plan
        visited[identity] = False
        if (owner._research_scope is not self or owner is not self.owner or owner.name != type(owner).name
                or owner._experimental_target is not None
                or owner.admission_profile is not self.profile
                or type(owner).admission_profile is not self.original
                or owner.geometry != self.profile.geometry or owner.workspace_bytes != self.profile.workspace_bytes
                or owner.max_visible_length != self.profile.max_visible_length
                or owner.max_request_length != self.profile.max_request_length
                or getattr(owner, 'singleton', None) is not self.singleton
                or getattr(owner, 'lower', None) is not self.lower):
            raise KVUnsupportedError("Native batch research provider or leaf identity changed")
        # Authenticate the complete (at most B4 -> B2 -> B1) prebuilt graph.
        # Reusing the same child object is insufficient if its scope/profile drifted.
        for child in (self.lower, self.singleton):
            if child is not None:
                leaf = child._research_scope
                if type(leaf) is not _Scope or leaf.plan is not self.plan:
                    raise KVUnsupportedError("Native research child lost its bound scope")
                if leaf.checked(child, visited) is not self.plan:
                    raise KVUnsupportedError("Native research child lost its bound scope")
        visited[identity] = True
        return self.plan


def _compose(cls, plan):
    from .native_flash_sdpa import (NativeFlashSDPADecodeBackend as Dense,
                                    NativeFlashSDPA2KDecodeBackend as Long,
                                    NativeFlashSDPAMHADecodeBackend as MHA)
    B2, B4, Serial2K, SerialMHA = _classes()
    node = cls()
    single = lower = None
    if cls in (B2, B4, Serial2K, SerialMHA):
        if cls is B4:
            lower = _compose(B2, plan)
            node.lower = lower
            single = lower.singleton
        else:
            single = _compose({B2: Dense, Serial2K: Long, SerialMHA: MHA}[cls], plan)
        node.singleton = single
        node.requires_model_schedule_binding = True
    elif cls not in (Dense, Long, MHA):
        raise ValueError("unknown Native research leaf")
    profile = replace(cls.admission_profile, architecture=plan.target.sm)
    node.admission_profile = profile
    node._research_scope = _Scope(plan, node, profile, cls.admission_profile, single, lower)
    return node
