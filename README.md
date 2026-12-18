# Cascade-LLM

Cascade-LLM is a model-streaming inference framework for workstations with ample
system RAM and limited GPU VRAM. Keep model weights in host memory, move only
the next execution units to the GPU, and budget GPU weight slots separately
from the paged KV cache and scratch space. Its aim is to make checkpoints that
do not fit in VRAM usable without pretending they fit. The current mainline
is a **test candidate**, not a production release.

## How it works

- Host-resident weights use bounded pinned staging or a full-pinned store.
  Copy and compute streams can overlap; events guard readiness, slot reuse,
  and cleanup. Overlap and throughput depend on the workload and hardware.
- The memory plan budgets weight slots, paged KV, activations, output head,
  and workspace separately. KV pages are managed per request and budgeted
  before admission; failure or cancellation must not silently switch backend.
- One **Continuous Batching** scheduler admits requests, packs variable-length
  work, and shares each staged weight unit across requests within a step.
  Model adapters handle Dense (Llama/Qwen3) or MoE (OLMoE router and experts)
  semantics; they do not define separate B2/B4 schedulers.

## Install and preview

Use Python 3.10. For a CPU development checkout (no physical GPU required):

```bash
python3.10 -m venv .venv
source .venv/bin/activate
set -a; source docker/versions.env; set +a
python -m pip install "pip==$PIP_VERSION" "setuptools==$SETUPTOOLS_VERSION" "wheel==$WHEEL_VERSION"
python -m pip install "torch==$PYTORCH_VERSION" --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.cpu.lock
python -m pip install --no-deps --no-build-isolation -e .
cascade --help
```

Use the [CUDA container instructions](deployment/docker/README.md) for the
pinned CUDA stack. Preview the opt-in short Qwen3-8B configuration with a local checkpoint.
`--plan-only` reads metadata without loading weights or initializing CUDA.

```bash
CHECKPOINT=/path/to/Qwen3-8B
cascade serve --checkpoint "$CHECKPOINT" --mode single --device cuda \
  --native-phased-decode native_flash_sdpa_decode_b4_short \
  --kv-prefill-backend gather_sdpa_prefill --max-active 4 --max-batch-size 4 \
  --prefill-chunk-tokens 64 --page-count 16 --plan-only
```

Use the [profile guide](docs/CONTINUOUS_BATCHING.md) for the validated launch
envelope and memory settings before removing `--plan-only`. Models,
datasets, caches and raw benchmark evidence stay outside the image.

## What's verified

Single RTX 3090, BF16, the [V3 evidence inventory](docs/STATUS.md). The
numerical gate is frozen HF elementwise ATOL/RTOL plus ordered Top-10.

| Model | Tested configuration | Evidence |
| --- | --- | --- |
| Llama 3.1 8B | B2 at ~2K context | 6/6 logits rows passed; bitwise match to isolated B1 |
| Qwen3-8B | Short B1/B2/B4 | 32/32 passed; bitwise match to B1; logical KV page crossing observed |
| OLMoE-1B-7B-0924 | Short B2 | 16/16 passed and matched B1 bitwise; 528 router rows matched |

CPU contract and mocked device tests are separate from real-GPU evidence.
This matrix does not qualify arbitrary models, dtypes, contexts, batch
widths, multiple GPUs, 70B, or a checkpoint larger than the entire test card.
The explicit Native path does not show that Generic CUDA passed the strict HF
gate. See [numerical limits](docs/NUMERICAL_ACCURACY.md).

## Measured trade-off and next gates

On the V3 single-3090 Qwen3-8B run, four short HTTP requests generated 32
tokens. One measured cohort per frontend concurrency cap (1/2/4) gave
**0.335 / 0.455 / 0.529 output tokens/s** in aggregate. Median per-request
time per output token increased from **2.98 to 6.60 s** at cap 4. The
observed B4 correctness run was separate: cap 4 in the timing run does not
prove four-way GPU execution. In the correctness run, logical model
H2D per step stayed about 14.10 GiB at widths 1/2/4; that is a transfer
ledger, not physical PCIe bandwidth. Do not generalize this short fixture.

Next gates are checkpoint-bound production admission, a broader numerical
matrix, sustained GPU lifecycle tests, and workloads that truly exceed
device memory. See [architecture](docs/ARCHITECTURE_FINAL.md),
[validation queue](docs/VALIDATION_QUEUE.md), and the
[documentation index](docs/README.md). No maintainer-selected repository
license has been published; see [third-party notices](docs/THIRD_PARTY_NOTICES.md).
