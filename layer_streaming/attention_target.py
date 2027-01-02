"""Execution targets, never evidence of accuracy or permission to serve."""
from dataclasses import dataclass

# The same NVRTC implementation writes KV for both Native and Generic.
from .device_domains import PAGED_SMS, sm_components
LEGACY_SM = "sm86"


@dataclass(frozen=True)
class AttentionTarget:
    sm: str = LEGACY_SM

    def __post_init__(self):
        if type(self.sm) is not str or self.sm not in PAGED_SMS:
            raise ValueError("unsupported paged CUDA target: {!r}".format(self.sm))

    @property
    def capability(self):
        return sm_components(self.sm)

    def matches(self, actual):
        return (type(actual) in (tuple, list) and len(actual) == 2
                and all(type(v) is int for v in actual) and tuple(actual) == self.capability)

    def check_capture(self, meta):
        # Only older SM86 captures can lack an explicit target.
        if (not self.matches(meta.get("sm"))
                or meta.get("target_sm", LEGACY_SM) != self.sm):
            raise ValueError("capture architecture mismatch for " + self.sm)

    def check_peer(self, primary, peer):
        self.check_capture(primary)
        self.check_capture(peer)
        for key in ("numeric_env", "torch", "cuda_build", "transformers", "source", "device"):
            if primary.get(key) is None or peer.get(key) != primary[key]:
                raise ValueError("different GPU capture identity: " + key)
