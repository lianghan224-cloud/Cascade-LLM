# Cascade-LLM

A research inference runtime for workstations with more RAM than GPU memory.
It streams model weights from CPU RAM, budgets GPU staging and paged KV
separately, and can reuse staged weights across requests. The multi-model V3
build is a **test candidate**, not a production release.

## Get started

Use Python 3.10 and the pinned dependencies. For the CPU development
environment, follow the [development guide](docs/DEVELOPMENT_GUIDE.md).
With the dependencies installed:

```bash
python -m pip install --no-deps --no-build-isolation -e .
cascade --help
```

For an isolated CUDA container, see the [Docker guide](deployment/docker/README.md).
Keep model files, datasets, and raw benchmark evidence outside the image.

## What was tested

The opt-in unified scheduler has single-RTX-3090 BF16 evidence for
**Llama 3.1 8B B2 at ~2K**, **Qwen3-8B short B1/B2/B4** and
**OLMoE-1B-7B-0924 short B2**. These are specific fixtures, not every
configuration. See [current status](docs/STATUS.md) for scope and the
[profile guide](docs/CONTINUOUS_BATCHING.md) for commands and limits.

Budget host RAM for weights and pinned staging; budget VRAM separately for
weight slots, KV pages, activations, the output head and attention workspace.
The 8B results do not qualify 70B, B8, or weights exceeding the whole card.
Default routing remains unchanged; the explicit phased path does not
retry on a different backend. Generic CUDA has not passed the strict HF gate.

## Documentation

- [Architecture](docs/ARCHITECTURE_FINAL.md) and [documentation index](docs/README.md)
- [Status](docs/STATUS.md), [numerical evidence](docs/NUMERICAL_ACCURACY.md)
  and [validation queue](docs/VALIDATION_QUEUE.md)
- [Third-party notices](docs/THIRD_PARTY_NOTICES.md) and [release checklist](docs/OPEN_SOURCE_READINESS.md)

No repository license has been selected by the maintainer. Do not infer
permission to redistribute code or gated model weights.
