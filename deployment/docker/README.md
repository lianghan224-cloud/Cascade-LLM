> Publication copy: machine-specific paths are anonymized; exact original evidence remains private.

# Cascade-LLM deployment

Status: deployment materials CPU/static-checked; image NOT_BUILT. Docker was not available on the cleanup server. Target GPU/model execution is NOT_RUN.

## Clean build and offline transfer

Use a private Linux x86_64 checkout, a local Unix Docker context and a fresh, exclusively controlled tag. Keep the output directory outside the checkout. The Dockerfile requires cached base layers and build dependencies or an independently authorized build environment with package access. This is offline image transfer. Source builds still have apt and pip steps. Docker uses Transformers 4.45.2, distinct from the T08 offline wheelhouse. No model or driver is delivered.

```bash
set -euo pipefail
export CASCADE_EXPECT_REVISION="$(git rev-parse HEAD)"
export CASCADE_IMAGE="cascade-llm:local-$CASCADE_EXPECT_REVISION"
python3 -IB deployment/docker/source_integrity.py verify --root .
./deployment/docker/build.sh
./deployment/docker/export_image.sh /absolute/new-delivery/image.tar
```

Keep the BUNDLE_RECORD outside the delivery and authenticate it independently. Transport the whole directory with image.tar, image.tar.sha256, image.tar.inspect.json, cascade_quick.py and import_image.sh. Copying just the archive prefix misses both tools. Keep each previous five-file delivery and its receipt together. A legacy three-file set lacks verified tools. Use the original approved tools with that set for rollback, or rebuild and re-export from approved clean sources. Never mix versions.

Before running either delivered tool, obtain the exact revision, image ID and three file hashes from the authenticated external record. Use trusted system tools in a private directory, never derive these expected values from the transfer itself. Any mismatch stops the operation. Run verify-only without Docker, then import on the authorized host. Reimport of the identical ID is safe. A conflicting tag is refused. Use an exclusive tag because external Docker clients do not honor the cooperative lock.

```bash
set -euo pipefail
cd /absolute/new-delivery
: "${CASCADE_EXPECT_REVISION:?}" "${CASCADE_EXPECT_SHA256:?}" "${IMPORT_SHA:?}" "${QUICK_SHA:?}"
export CASCADE_EXPECT_REVISION CASCADE_EXPECT_SHA256
printf '%s  %s\n' "$IMPORT_SHA" import_image.sh "$QUICK_SHA" cascade_quick.py \
  "$CASCADE_EXPECT_SHA256" image.tar.sha256 | sha256sum --strict -c -
bash ./import_image.sh --verify-only image.tar
bash ./import_image.sh image.tar
```

The importer validates the closed set, archive and inspect metadata, source revision and image ID. To roll back, select a previous verified ID and its matching launcher, keeping the current tag intact. A failed import can leave untagged layers. Do not prune shared caches. For the separate Compose smoke, provide the corresponding verified source checkout, model and any required datasets separately. Respect their licenses. The administrator must provision Docker Engine, Compose, host driver and NVIDIA Container Toolkit.

## Offline Quickstart

Use the verified launcher from the five-file delivery on a Linux x86_64 host with Python 3.9+ and a local Unix Docker socket. The launcher has no Python package dependencies. Set `IMAGE_ID` to the trusted full local `sha256:…` ID (or an immutable `repository@sha256:…` reference) and use the 40-hex revision from the independent receipt. Docker must support `bind-recursive=disabled`. No source checkout or host PyTorch is needed.

```bash
set -euo pipefail
: "${IMAGE_ID:?}" "${CASCADE_EXPECT_REVISION:?}"
python3 -IB ./cascade_quick.py doctor --image "$IMAGE_ID" --source-commit "$CASCADE_EXPECT_REVISION"
: "${MODEL:?set the absolute local checkpoint directory}"
python3 -IB ./cascade_quick.py plan --image "$IMAGE_ID" --source-commit "$CASCADE_EXPECT_REVISION" --model "$MODEL"
```

Doctor checks the local runtime identity without a model. Plan uses the product service planner without a CUDA probe. It checks model structure, tokenizer metadata, safetensors headers and requested memory budgets. It reports a metadata digest only. It cannot verify tensor payloads, actual available VRAM or provenance. Use a self-contained directory readable by the runtime user with no links, alternate weights or tokenizer redirects. Supply local Qwen3-8B BF16 weights with explicit disabled sliding window (`use_sliding_window=false` and `sliding_window=null`), a Qwen2 tokenizer and a canonical safetensors index for sharded weights. Keep the directory unchanged throughout execution.

Only on a separately authorized target with one idle physical RTX 3090, the NVIDIA Container Toolkit, a full GPU UUID and trusted weights, run the following short demo. Set `MODEL_SHA` from a trusted record of the included files. The aggregate is SHA256 of sorted lines `<lowercase file sha256><two spaces><basename><LF>` for the runtime checkpoint file set. Omitting the optional digest leaves provenance unverified.

```bash
: "${GPU_UUID:?}" "${MODEL_SHA:?}"
python3 -IB ./cascade_quick.py demo --image "$IMAGE_ID" --source-commit "$CASCADE_EXPECT_REVISION" \
  --model "$MODEL" --gpu "$GPU_UUID" --checkpoint-sha256 "$MODEL_SHA"
```

The launcher disables pulling and networking, mounts a single read-only model, publishes no port and uses only container loopback. The demo needs host/cgroup memory of at least max(20 GiB, planned host bytes + 1 GiB), enough locked memory and at least max(8 GiB, planned GPU bytes) available VRAM. A local advisory lock coordinates cooperating callers by UUID. An idle lock file carries no process ownership. The service uses the explicit short Native profile, verifies configured Prefill and Decode receipts, consumes a complete SSE stream and checks cleanup. This is one request. It supplies no numerical, wider-batch, service stability or performance qualification.

Doctor and plan return one JSON object. Demo emits JSON lines. Check the exit status and final QUICK_DEMO_OK before accepting a result. Logs go to stderr. Argument errors return 2, timeouts 124, runtime and identity errors are nonzero, and Docker errors retain the child status. On abnormal exit the launcher attempts removal only by its private container ID. If removal is unconfirmed, inspect the reported name and owner before manual intervention. No persistent Quickstart serve or stop is shipped. Ordinary cascade run and serve retain their product preflight. The Compose smoke below is separate. Set CASCADE_IMAGE in its .env to the verified local tag from the receipt before use.

## Existing Llama Compose smoke

```bash
cd /srv/cascade/Cascade-LLM
python3 -I deployment/docker/source_integrity.py verify --root .
(cd /srv/cascade/models/Llama-3.1-8B-Instruct && sha256sum -c /srv/cascade/Cascade-LLM/deployment/docker/MODEL_SHA256SUMS)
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
