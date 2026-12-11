# Dependency lock report

The GPU runtime lock is the concrete observed Python3.10 environment under deployment/docker/requirements.lock; requirements.lock is a compatibility symlink. Torch2.4.1+cu121, Transformers4.45.2, tokenizers0.20.3, safetensors0.4.5 and all existing transitive versions are pinned. No editable Git URL or server venv path is in the lock. CPU CI intentionally uses the CPU Torch wheel plus requirements.cpu.lock and exported versions.env.

Actual pip check passes. final-lock-consistency.stdout compares every pinned installed distribution version against the lock. sys.prefix/__file__ checks bind runtime imports to the current main worktree. The project minimum Python metadata is now >=3.10 because the code uses Python3.10 annotations; Docker's Ubuntu22.04 Python3.10 series matches it. PyYAML was already installed/locked and is now declared as a testing extra; no new package was installed.

The runtime core still uses torch/transformers/safetensors/huggingface-hub/numpy/psutil/sentencepiece. Optional evaluators, slow tokenizers, build dependencies and transitive CUDA libraries are not removed merely because direct AST imports are sparse. Unused-looking compatibility/model code was retained where dynamic/plugin callers exist or provenance was uncertain.

Version pinning is not content-addressed reproducibility: no wheelhouse/hash-required lock, Docker base digest, apt snapshot or actual build was produced. Native allocator, libcuda from host, NVRTC/PTX and architecture-specific optional providers require target checks. Generic uses runtime NVRTC and does not need nvcc for its default path; no old compiled provider binaries or model weights are baked into the image.
