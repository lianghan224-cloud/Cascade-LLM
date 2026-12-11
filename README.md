# Cascade-LLM

Cascade-LLM is a research inference runtime with complete CPU weight arenas,
bounded GPU transfer slots, paged KV ownership and explicit provider routing.
It targets Llama-family models larger than available GPU memory. It is not
production qualified. [Current status](docs/STATUS.md) is authoritative.

## Start here

- [Architecture and module map](docs/ARCHITECTURE_FINAL.md)
- [Source merge and experimental boundaries](docs/SOURCE_MERGE_REPORT.md)
- [Actual CPU test results](docs/TEST_STATUS_REPORT.md)
- [Docker deployment](deployment/docker/README.md)
- [Cleanup and recovery](docs/PROJECT_CLEANUP_REPORT.md)

Python 3.10 is the tested baseline. The GPU dependency lock fixes Torch
2.4.1+cu121 and Transformers 4.45.2. `requirements.cpu.lock` is the intentional
CPU test variant; the GPU lock lives at `deployment/docker/requirements.lock`.

## CPU development

Use the existing environment or follow `scripts/bootstrap_server.sh`.
CPU verification is explicit, offline and denies real CUDA boundaries:

```bash
.venv/bin/python tools/run_cpu_profile.py --profile basic --output /tmp/cascade-basic-NEW
.venv/bin/python tools/run_cpu_profile.py --profile dense_fake --output /tmp/cascade-dense-NEW
```

Every output directory must be new. `dense_fake` is CPU/Fake CUDA evidence.
Profiles and exclusions are listed in `tests/cpu_profiles.json`; logs retain
actual test IDs, source paths, hashes, PIDs, exits and skips. Whole-tree discovery
is not the default verification command.

## Target GPU server

Configure host Docker/NVIDIA Container Toolkit, model/data mounts and an
authorized physical UUID. Then follow [deployment instructions](deployment/docker/README.md).
Models, datasets, caches and raw experiment reports stay outside the image.

R6.8 Dense is integrated but opt-in via `--experimental-dense-decode`; the
normal smoke leaves it off. `--kv-selection dense` means all-page selection,
not proof of a completed Dense fast-path kernel. CUDA/model/numerical and
performance qualifications remain independent.

Historical raw results were moved intact to a verified external archive;
see [archive index](docs/HISTORY_ARCHIVE_INDEX.md). Dated diagnostics are
historical evidence and not default execution recipes.

## License

No repository LICENSE has been selected by the maintainer. See
[release checklist](docs/OPEN_SOURCE_READINESS.md) and
[third-party notices](docs/THIRD_PARTY_NOTICES.md). Do not infer permission to
redistribute code or gated model weights from the deployment materials.
