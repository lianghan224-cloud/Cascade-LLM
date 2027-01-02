"""Build the standalone CUTLASS SM86 provider shared library."""

import argparse
import hashlib
import tempfile
import os
from pathlib import Path
import shutil
import subprocess
import sys

from ...hardware import ProviderBuildMetadata
from .artifact import FORMATS, TARGETS, LEGACY_BUILD_SM, target_library, inspect_sass


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def _cuda_runtime_root(explicit=None):
    if explicit:
        return Path(explicit).resolve()
    try:
        import nvidia.cuda_runtime

        return Path(nvidia.cuda_runtime.__file__).resolve().parent
    except ImportError:
        return None


def _nvcc(explicit=None):
    candidates = []
    if explicit:
        candidates.append(Path(explicit))
    cuda_home = os.environ.get("CUDA_HOME")
    if cuda_home:
        candidates.append(Path(cuda_home) / "bin" / "nvcc")
    discovered = shutil.which("nvcc")
    if discovered:
        candidates.append(Path(discovered))
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    return None


def parser():
    result = argparse.ArgumentParser()
    result.add_argument(
        "--cutlass-root",
        default=os.environ.get("CUTLASS_ROOT"),
        help="CUTLASS 3.5.1 source root (or set CUTLASS_ROOT).",
    )
    result.add_argument("--sm", choices=TARGETS, type=int, default=LEGACY_BUILD_SM)
    result.add_argument("--cuobjdump")
    result.add_argument("--nvcc")
    result.add_argument("--cuda-runtime-root")
    result.add_argument(
        "--output",
        default=None,
    )
    result.add_argument("--verbose", action="store_true")
    return result


def main():
    args = parser().parse_args()
    cutlass_root = (
        Path(args.cutlass_root).resolve() if args.cutlass_root else None
    )
    nvcc = _nvcc(args.nvcc)
    runtime_root = _cuda_runtime_root(args.cuda_runtime_root)
    errors = []
    if cutlass_root is None or not (cutlass_root / "include/cutlass").is_dir():
        errors.append(
            "CUTLASS_ROOT must point to a CUTLASS source tree (tested: v3.5.1)"
        )
    if nvcc is None:
        errors.append("nvcc was not found; pass --nvcc or set CUDA_HOME")
    if runtime_root is None or not (
        runtime_root / "include/cuda_runtime.h"
    ).is_file():
        errors.append(
            "CUDA runtime headers were not found; pass --cuda-runtime-root"
        )
    if errors:
        raise SystemExit("\n".join(errors))
    output = Path(args.output or target_library(HERE / "_build", args.sm)).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    libs = [p for d in (runtime_root / "lib", runtime_root / "lib64")
            for p in sorted(d.glob("libcudart.so*")) if p.is_file()]
    if not libs:
        raise SystemExit("no shared libcudart under selected CUDA runtime root")
    runtime_lib = libs[0]
    command = [
        str(nvcc),
        "-std=c++17",
        "-O3",
        "--use_fast_math",
        "--generate-code=arch=compute_{0},code=sm_{0}".format(args.sm),
        "-DCASCADE_CUTLASS_SM={}".format(args.sm),
        "--compiler-options=-fPIC",
        "--shared",
        "--cudart=none",
        "-I{}".format(HERE),
        "-I{}".format(cutlass_root / "include"),
        "-I{}".format(cutlass_root / "tools/util/include"),
        "-I{}".format(runtime_root / "include"),
        str(HERE / "kernels.cu"),
        str(runtime_lib),
        "-o",
        str(output),
    ]
    inspector = args.cuobjdump or nvcc.with_name("cuobjdump")
    if not Path(inspector).is_file():
        raise SystemExit("matching CUDA cuobjdump is required")
    if args.verbose:
        print(" ".join(command))
    # The loader binds the bytes before registration: stale manifest fails closed.
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / output.name
        subprocess.run(command[:-1] + [str(stage)], check=True)
        found, listing = inspect_sass(stage, inspector)
        if found != (args.sm,):
            raise SystemExit("actual SASS does not match selected target")
        def sha(file):
            return hashlib.sha256(Path(file).read_bytes()).hexdigest()
        meta_path = Path(str(stage) + ".metadata.json")
        ProviderBuildMetadata(
            provider="cutlass_w8a16", provider_version="2", abi=2,
            compiled_architectures=("sm{}".format(args.sm),),
            weight_formats=FORMATS, activation_dtypes=("bf16", "fp16"),
            build_environment={
                "cuda": subprocess.check_output([str(nvcc), "--version"], text=True).strip(),
                "compiler": str(nvcc), "cutlass": sha(cutlass_root / "include/cutlass/cutlass.h"),
                "binary_sha256": sha(stage), "source_sha256": sha(HERE / "kernels.cu"),
                "binding_sha256": sha(HERE / "binding.h"), "sass_listing": listing,
                "command": command,
            }, status="compiled",
        ).write(meta_path)
        stage.replace(output)
        meta_path.replace(Path(str(output) + ".metadata.json"))
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
