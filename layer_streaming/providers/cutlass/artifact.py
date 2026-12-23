"""Inspect actual device code and bind its byte identity before opening the provider.

A sidecar or exported target label alone is not evidence of a compiled SASS image.
This is integrity/reproducibility checking of the user's own build, not signing.
"""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import re
import shutil
import subprocess

from ...hardware import ProviderBuildMetadata

TARGETS = (80, 86, 89, 90)

# Explicit compatibility default only. Never evidence of the loaded binary.
LEGACY_BUILD_SM = 86

def target_library(root, target_sm):
    if type(target_sm) is not int or target_sm not in TARGETS:
        raise ValueError("unsupported CUTLASS build target: {!r}".format(target_sm))
    return Path(root) / ("libcascade_cutlass_sm%d.so" % target_sm)

FORMATS = ("int8_symmetric_per_channel", "int8_symmetric_per_group")


def digest(stream):
    h = sha256()
    for block in iter(lambda: stream.read(1 << 20), b""):
        h.update(block)
    stream.seek(0)
    return h.hexdigest()


def sass_targets(listing):
    records = [line.strip() for line in listing.splitlines()
               if re.match(r"^\s*ELF file\s+\d+\s*:", line)]
    if not records:
        raise ValueError("no compiled CUDA ELF found")
    sms = set()
    for row in records:
        match = re.search(r"\.sm_(\d+)\.cubin\s*$", row)
        if not match or int(match.group(1)) not in TARGETS:
            raise ValueError("unrecognized compiled SASS image: " + row)
        sms.add(int(match.group(1)))
    return tuple(sorted(sms))


def inspect_sass(path, cuobjdump=None, *, pass_fds=()):
    command = str(cuobjdump or shutil.which("cuobjdump") or "")
    if not command:
        raise RuntimeError("cuobjdump is required to verify compiled SASS; set PATH")
    run = subprocess.run([command, "--list-elf", str(path)], check=True,
                         capture_output=True, text=True, pass_fds=pass_fds)
    return sass_targets(run.stdout), run.stdout


@dataclass(frozen=True)
class ArtifactReceipt:
    sha256: str
    sm: int
    abi: int
    elf_listing: str
    cudart_major: int


def runtime_abi(path, *, pass_fds=()):
    if shutil.which("readelf") is None:
        raise RuntimeError("binutils readelf is required to verify the loaded libcudart ABI")
    output = subprocess.check_output(["readelf","-d",str(path)], pass_fds=pass_fds, text=True)
    versions = re.findall(r"\(NEEDED\).*?\[libcudart\.so\.(\d+)(?:\.\d+)*\]",output)
    if len(versions) != 1:
        raise ValueError("artifact must name exactly one versioned CUDA runtime SONAME")
    return int(versions[0])


def check_runtime_abi(expected, torch_cuda):
    if not torch_cuda or int(str(torch_cuda).split(".")[0]) != expected:
        raise RuntimeError("CUTLASS libcudart SONAME does not match Torch CUDA runtime")


def verify(stream, metadata, targets, listing, cudart):
    if not isinstance(metadata, ProviderBuildMetadata):
        raise ValueError("missing CUTLASS build manifest")
    sm = targets[0] if len(targets) == 1 else None
    if (sass_targets(listing) != targets or sm not in TARGETS or metadata.status != "compiled" or
            metadata.compiled_architectures != ("sm" + str(sm),) or
            metadata.provider != "cutlass_w8a16" or metadata.abi != 2 or
            metadata.provider_version != "2" or tuple(metadata.weight_formats) != FORMATS or
            tuple(metadata.activation_dtypes) != ("bf16", "fp16")):
        raise ValueError("CUTLASS artifact architecture/ABI/format identity mismatch")
    binary_hash = digest(stream)
    if binary_hash != metadata.build_environment.get("binary_sha256"):
        raise ValueError("CUTLASS artifact SHA-256 absent or mismatched; rebuild with cutlass.build")
    return ArtifactReceipt(binary_hash, sm, 2, listing, cudart)


def open_verified(path):
    path = Path(path).resolve(strict=True)
    if not Path(str(path) + ".metadata.json").is_file():
        raise FileNotFoundError("CUTLASS build manifest missing; rebuild with cutlass.build")
    metadata = ProviderBuildMetadata.read(str(path) + ".metadata.json")
    stream = path.open("rb")
    try:
        # A live fd pins the verified inode through dlopen; do not reopen the pathname.
        fd_path = "/proc/self/fd/{}".format(stream.fileno())
        targets, listing = inspect_sass(fd_path, pass_fds=(stream.fileno(),))
        return stream, fd_path, verify(stream, metadata, targets, listing, runtime_abi(fd_path, pass_fds=(stream.fileno(),)))
    except BaseException:
        stream.close()
        raise
