> Publication copy: machine-specific paths are anonymized; exact original evidence remains private.

# Cascade-LLM deployment

Status: deployment materials CPU/static-checked; image NOT_BUILT. Docker was not available on the cleanup server. Target GPU/model execution is NOT_RUN.

## Build on a CPU-capable Docker host

```bash
cd /path/to/Cascade-LLM
sha256sum -c SOURCE_SHA256SUMS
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
sha256sum -c SOURCE_SHA256SUMS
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

`SOURCE_SHA256SUMS` binds executable production/deployment source; `TEST_SHA256SUMS` binds tests. Regenerate identity manifests deliberately after source changes before building. A mismatched manifest blocks deployment. Historical evidence/backup remains outside the image; see docs/HISTORY_ARCHIVE_INDEX.md.

Root aliases remain for compatibility. compose.dev.yaml is an explicit development override, not a second default. Optional provider bundle helpers do not grant qualification to R6.8 Dense.
