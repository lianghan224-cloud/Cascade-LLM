> Publication copy: machine-specific paths are anonymized; exact original evidence remains private.

# Cascade-LLM deployment

Status: deployment materials CPU/static-checked; image NOT_BUILT. Docker was not available on the cleanup server. Target GPU/model execution is NOT_RUN.

## Build on a CPU-capable Docker host

```bash
cd /path/to/Cascade-LLM
python3 -I deployment/docker/source_integrity.py verify --root .
./deployment/docker/build.sh
./deployment/docker/export_image.sh /absolute/path/cascade-llm.tar
```

Build needs image/apt/Python package network access. The concrete wheel versions are locked, but no wheelhouse, wheel hashes, base-image digest or apt snapshot is bundled. A successful image export is required before claiming offline image portability. The lock includes CUDA12.1/Torch2.4.1+cu121/Transformers4.45.2. Python is the Ubuntu22.04 Python3.10 series, not an independently pinned distro patch release. No NVIDIA kernel driver is installed in the image.

## Transfer and configure the new host

Transfer the complete current dirty source snapshot, image.tar and its .sha256/.inspect.json, local model and datasets separately. Never transfer .git/.venv/cache/reports into the image. Preserve model LICENSE/USE_POLICY; no model redistribution permission is implied.

```bash
rsync -a --partial /path/to/source-snapshot/ USER@HOST:/srv/cascade/Cascade-LLM/
rsync -a --partial /path/to/cascade-llm.tar* USER@HOST:/srv/cascade/images/
rsync -a --partial /path/to/models/Llama-3.1-8B-Instruct/ USER@HOST:/srv/cascade/models/Llama-3.1-8B-Instruct/
rsync -a --partial /path/to/datasets/ USER@HOST:/srv/cascade/datasets/
```

The target administrator installs Docker Engine/Compose v2, an appropriate NVIDIA host driver and NVIDIA Container Toolkit. Official setup: https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html . generic supports sm80/86/89/90, not arbitrary future architectures. CUDA12.1 minimum compatibility is not a universal PTX-JIT guarantee; verify the maintained target driver.

```bash
cd /srv/cascade/Cascade-LLM
python3 -I deployment/docker/source_integrity.py verify --root .
(cd /srv/cascade/models/Llama-3.1-8B-Instruct && sha256sum -c /srv/cascade/Cascade-LLM/deployment/docker/MODEL_SHA256SUMS)
./deployment/docker/import_image.sh /srv/cascade/images/cascade-llm.tar
mkdir -p /srv/cascade/{config,results,logs,cache}
cp -n deployment/docker/.env.example .env
# Edit .env: authorized full GPU_UUID and all absolute directories, including CASCADE_SOURCE_ROOT.
./deployment/docker/deploy.sh
```

With the same configured .env and image already loaded, `docker compose up --abort-on-container-exit --exit-code-from cascade` uses root compose.yaml and runs the same one-shot smoke. `docker load -i cascade-llm.tar` alone does not configure mounts, UUID, permissions or driver runtime.

deploy.sh holds a cooperative host flock through Compose exit, selects one GPU UUID, uses logical cuda:0, and executes preflight then 4-token greedy base-model smoke. It is foreground and has no automatic retry. The lock cannot prevent other users' GPU allocation; use an exclusive rented GPU. Container preflight checks actual Driver UUID, one visible device, supported SM, allocator/capture/default stream, free VRAM/RAM/memlock, full model SHA and image source SHA. Those device checks have NOT_RUN here.

The runtime image is read-only; model/data/config are read-only mounts; results/logs/cache are writable and inference network is disabled. Outputs use a fresh results/llama8b-smoke-* directory and retain argv/PID/exits, stdout/stderr, JSON report/status and hashes. Current smoke is baseline model integration only. `--return-full-logits` computes logits but the CLI does not persist full per-step tensors; status explicitly blocks full-logit/numerical/Dense qualification. Cleanup proof is not inferred from process exit.

Normal smoke reads the single configs/llama8b-smoke.json configuration and does NOT enable --experimental-dense-decode. R6.8 opt-in remains separately GPU-qualified; C4 PARTIALLY_VERIFIED/C5 NOT_RUN, G05 pending-window and G08 retained-state limits remain. See docs/STATUS.md and REMAINING_BLOCKERS.md.

Recommended first rented host (estimate): single RTX3090 24GB or compatible sm86 card, 8+ CPU cores, 32GiB RAM with 24GiB actually available, 150GB NVMe, x86_64 Ubuntu22.04. 64GiB RAM and a 48GB GPU give more room for staged scale tests. No performance or model correctness guarantee is attached.

## Verification and recovery

The Python verifier checks both content and completeness. `SOURCE_SHA256SUMS`
owns Docker build/deployment and executable source; `TEST_SHA256SUMS` owns
`tests/`. `DOCKER_SOURCE_LAYOUT.json` binds executable bits and portable
in-tree relative symlinks. The Docker context is deny-by-default. Runtime
verifies those same inputs against a build-time stamp outside the source tree
before dispatch, including when hardware preflight is intentionally disabled.
Direct Dockerfile/Buildx builds enforce the same gate before package
installation or project import. The CUDA/model preflight is still separate:
it requires the existing GPU, model-hash, memory and allocator checks, rejects
optimized Python, and continues to use machine-wide MemAvailable, not a
replacement for checking the job's cgroup memory budget.

For a newly reviewed source candidate only, from a clean checkout intended
for distribution, deliberately regenerate using:

```bash
python3 -I deployment/docker/source_integrity.py generate --root . --replace
python3 -I deployment/docker/source_integrity.py verify --root .
```

Review scope and manifest diffs before committing. CI and Docker builds never
regenerate manifests. The stamp detects source drift within an identified
image; trust the separately verified image digest/archive rather than an
untrusted image's self-reported manifest. An optional provider-bundle build
needs its own qualified binary and is not the generic image smoke.
Do not confuse passing checksum, source CPU tests, or the CPU-only container
smoke with NVIDIA target, numerical, service or performance qualification.
Historical evidence remains outside the image; see docs/HISTORY_ARCHIVE_INDEX.md.

Root aliases remain for compatibility. compose.dev.yaml is an explicit development override, not a second default. Optional provider bundle helpers do not grant qualification to R6.8 Dense.

### Explicit checkpoint-bound preflight

The built-in one-shot smoke remains an explicit legacy recipe; only its launcher
passes `--legacy-smoke` to the hardware preflight. Its historical Llama checksum
file is not a generic model allowlist.

For supported Native research manifests, use the same execution manifest as
`cascade run`, `cascade benchmark` or `cascade serve`. Put the manifest and
request files in the read-only config mount, and the checkpoint in the model
mount. The manifest's checkpoint path must resolve inside that mount. For example
(on a later authorized GPU host, NOT_RUN here):

```bash
docker compose run --rm cascade run --execution-manifest /config/entry.json \
  --requests /config/requests.json --output /results/research.json
```

The preflight verifies that exact checkpoint identity before initializing CUDA,
requires an exact authorized GPU UUID and matching target SM, derives minimum
GPU and pinned reservations from the manifest, and leaves complete runtime
admission to the runtime itself. It does not qualify the model. Duplicate/missing
manifest arguments, incorrect digest, unsupported target or escaped model mount
are refused; no fallback to the legacy model occurs. A legacy invocation without
an explicit smoke recipe or bound manifest cannot be treated as verified.
The current image remains network-isolated; a port supplied to `serve` is a
container-local port, not an external listener.

For compatibility commands that do not consume the execution manifest (chat,
validate, quantize, qualify, and historical run/serve/benchmark), explicitly
set `CASCADE_LEGACY_PREFLIGHT_MANIFEST=/config/legacy.json` on the container.
The legacy identity envelope is **not** a release profile:

```json
{"schema":"cascade.legacy.preflight.v1","checkpoints":{"/models/your-model":"<64-hex checkpoint digest>"}}
```

Compute the digest with `python -m layer_streaming.entry_manifest digest PATH`
from the exact transferred checkpoint. Supply the corresponding explicit
`--checkpoint` (built-in quantize uses `--input`); for run/benchmark a single
config with its checkpoint field is also allowed. An ambiguous config plus
checkpoint, a mismatched set or an unsupported custom quantizer is rejected.
Hardware-only `qualify` uses an explicitly empty checkpoint map. Its receipt
never claims model validation. The legacy command and its arguments are forwarded
unchanged after preflight; the checks do not certify numerical or GPU execution.

For manifest launches preflight parses the same complete argument list as the
public command before reading model payloads or opening CUDA. The receipt
includes the command, manifest schema and container-local listen port (when
serving). The Torch runtime pin is read from the actual image lockfile.
Only explicit historical smoke enforces its fixed 8/24-GiB GPU/host floor.
An identity-only legacy envelope has `reservation_check: NOT_EVALUATED`; it
does not claim reserved capacity. Native checks only declared minima; runtime
admission and real model validation remain separate.
