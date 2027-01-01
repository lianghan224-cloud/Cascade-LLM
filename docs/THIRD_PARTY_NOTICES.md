# Third-party components and sources

[NOTICE](../NOTICE) records the rights reserved in original Cascade-LLM material and contains the full NVIDIA CUTLASS notice. Each upstream component retains its own terms. A reference to a dependency or model does not include a grant to redistribute it.

## Distribution boundaries

| Artifact | What to check |
| --- | --- |
| Project wheel | The project packages, entry points, package data and NOTICE are checked against source. The installer resolves dependencies separately. |
| Dependency media | Verify each actual wheel against its lock, including bundled libraries, copyright notices and applicable terms. Keep the materials supplied with the upstream packages. |
| Container | Account for Ubuntu, the NVIDIA CUDA base image, system packages and the installed Python distributions. Check [CUDA terms](https://docs.nvidia.com/cuda/archive/12.1.1/eula/index.html) for the relevant version. A successful build does not establish permission to distribute an image. |
| Optional compiled providers | Check the exact compiled inputs and accompany the binary with applicable upstream notices. The generic image selects no optional provider. |
| Models and evaluation inputs | Weights, tokenizers and third-party datasets require separate provenance and permissions. A pinned hash establishes identity only. |

## Python dependencies

The following projects are direct dependencies or optional extras from [pyproject.toml](../pyproject.toml). Follow the terms shipped with the selected version. The table identifies upstream sources and is not an inventory of all code contained in binary wheels.

| Component | Use | Upstream |
| --- | --- | --- |
| PyTorch | Tensor operations, CPU and CUDA backends | [PyTorch](https://github.com/pytorch/pytorch) |
| Transformers | Reference models and tokenizers | [Transformers](https://github.com/huggingface/transformers) |
| Safetensors | Checkpoint format | [Safetensors](https://github.com/huggingface/safetensors) |
| huggingface-hub | Model access | [Hub client](https://github.com/huggingface/huggingface_hub) |
| NumPy | Numerical arrays | [NumPy](https://github.com/numpy/numpy) |
| psutil | Resource inspection | [psutil](https://github.com/giampaolo/psutil) |
| SentencePiece | Tokenization | [SentencePiece](https://github.com/google/sentencepiece) |
| PyYAML | Optional testing | [PyYAML](https://github.com/yaml/pyyaml) |
| PyArrow | Optional evaluation | [Apache Arrow](https://github.com/apache/arrow) |

Use the matching dependency set for [CPU](../requirements.cpu.lock), [CPU reference overrides](../requirements/cpu-hf-reference.lock), [Docker](../deployment/docker/requirements.lock), [dense entry](../requirements/dense-entry-cp310-linux-x86_64.lock) or [L40S](../deployment/l40s/dependencies.json). The L40S lock includes NVIDIA and Triton packages. Their separate terms apply to any copies supplied with an installation.

## Integrations and technical references

- The optional SM86 implementation references [NVIDIA CUTLASS v3.5.1](https://github.com/NVIDIA/cutlass/tree/v3.5.1) headers. See [upstream terms](https://github.com/NVIDIA/cutlass/blob/v3.5.1/LICENSE.txt) and [build notes](CUTLASS_PROVIDER.md). Confirm the actual header revision before shipping a binary.
- The paged attention wrappers use PyTorch ATen interfaces and optional external operator bindings. [FlashAttention integration notes](DIRECT_FLASH2_PHYSICAL.md) identify the vLLM and FlashAttention revisions, ABI and runtime checks.
- [Qwen4 metadata mapping](../layer_streaming/qwen4_text_weights.py) cites the [Transformers Qwen4 MoE implementation](https://github.com/huggingface/transformers/tree/v5.27.0/src/transformers/models/qwen4_moe). Preserve applicable source notices for any adapted upstream material.
- The selected deployment models are identified in [model pins](../deployment/l40s/model-pins.json). For example, review the [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) and [Llama 3.1](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct) terms independently. Use authorized copies for validation.

When preparing a distribution, reconcile these references with the actual files, revisions, compiled libraries and destination. Record any additional terms alongside the artifact.
