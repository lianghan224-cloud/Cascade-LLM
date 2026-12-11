# Deployment readiness — READY_WITH_BLOCKERS

Canonical files are under deployment/docker; root aliases point there. The unified source includes R6.8 behind a strict default-off experimental switch. Base smoke uses configs/llama8b-smoke.json and remains storage=gpu, BF16, greedy4, Generic decode with explicitly allowed reference prefill. It does not exercise or qualify R6.8 Dense.

CPU checks cover script syntax, Compose YAML/UUID structure, concrete installed dependency versions, config parser behavior, missing/nonfinite/mismatched smoke evidence, source/module paths and interfaces. Docker Engine/Compose execution, image build/save/load, GPU mapping/JIT, resource peaks and actual generation are NOT_RUN.

Transfer the verified current source snapshot, build on a Docker host with network access, export and load the resulting image, move model/data separately, configure .env with absolute directories and authorized target UUID, then run deployment/docker/deploy.sh. See deployment/docker/README.md for exact commands. No image tar is fabricated.

Model identity is the complete SHA manifest from the earlier full local payload audit, reused unchanged and rechecked by target preflight. This cleanup reran CPU header/adapter planning, not model payload inference. Full per-step logits, real Dense completed hits, Event/Guard/storage proof and cleanup cannot be inferred from a successful base smoke or text output.

The image tag/base/apt/wheel supply-chain reproducibility remains a blocker until a real build freezes artifacts. Do not deploy a source-mismatched old image. A rented server must have a supported exclusive GPU, compatible maintained host driver, sufficient host RAM/memlock and NVIDIA Container Toolkit. No system software was installed here.
