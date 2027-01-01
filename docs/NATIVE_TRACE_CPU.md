# Native first-difference controls on CPU

Run these commands in the project root, in the offline CPU-only Python environment
with Torch 2.4.1+cpu, Transformers 4.51.3 and one CPU thread. The capture process
uses scoped hooks on Python functions. Keep it separate from servers and timing
runs. Ordinary execution imports none of these probes.

```bash
set -eu
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES=-1 NVIDIA_VISIBLE_DEVICES=void
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
D=$(mktemp -d)
python -B -m tools.native_trace capture --output "$D/qwen"
python -B -m tools.native_trace replay --input "$D/qwen" --output "$D/replayed"
for model in llama qwen3; do
  python -B -m tools.native_trace capture --model "$model" --panel boundary --output "$D/$model"
  python -B -m tools.native_trace replay --input "$D/$model" --output "$D/$model-replayed"
done
python -B tools/run_cpu_file.py test_native_trace --out "$D/guard"
```

The default case preserves the Qwen3 seed 782, two BF16 layers, omitted
`rms_norm_eps`, prompt [1, 3, 6] and the original eight common greedy tokens.
Rows 0–2 are Prefill. Row 2 predicts token 1 and row 10 predicts token 9.
The worker verifies this prefix using nine independent HF greedy calls.
Run the original HTTP assertion separately. A successful capture means the
measurements completed. A failed numerical comparison remains a failure.

The boundary fixture uses p129 from the 127/128/129 CPU panel. A 64-token
chunk limit produces Prefill lengths 64, 64, 1 followed by three Decode steps.
To diagnose one complete request from a local D2 case with a supported untied
BF16 Dense checkpoint, supply the following arguments. Indexing starts at zero.
Only run when the CPU has enough memory for the full model and all saved activations.

```bash
python -B -m tools.native_trace capture --case "$CASE" --request 0 --checkpoint "$CKPT" --output "$D/request"
python -B -m tools.native_trace replay --input "$D/request" --output "$D/request-replayed"
```

## Reading the evidence

- `input.json` records IDs, absolute request order, chunk size and checkpoint hashes.
  The reference worker first checks uninstrumented versus instrumented logits.
  `hf_full` uses whole Prefill and cached one-token continuation. It also saves a
  single forward over all IDs. `hf_chunk` is a separate diagnostic.
- `report.json` records first unequal and first out-of-tolerance elements across
  all rows, ordered by work step, stage, then logical position. Intermediate
  layers use the element threshold only for localization. The per-provider
  `*_scores.json` files use D2 full-vocabulary row metrics, independently for
  Prefill and Decode. The selected-logits control reruns the same projection
  with and without tracing. No D2 qualification follows from these N1 controls.
- Each trace pairs JSON metadata with CPU safetensors. Layer numbers are
  zero-based. `pre_o` is the input to the output projection and `attention` is
  its output. `step64` denotes a work item starting at logical token 64.
  Per-step readback uses the owner's block table and checks every previous
  token against a contiguous copy taken before append. The SDPA observer
  snapshots real operands, masks and output. Decode also runs the real
  Native operand pack under the provider's pins as a CPU shadow check.
  This does not run Flash or change the observed provider.
- Replay requires the saved HF detail tensors and capture metadata only.
  It validates the recorded positions and expanded SDPA operands, then
  writes identical HF Q/K/V through each provider's paged path, including
  the first Decode with an independently checked prefix. Compare with
  unpaged SDPA and explicit FP64 softmax times V rounded to BF16.
  `two_keys` isolates the earliest nontrivial causal normalization.

## Original CPU counterexample

On the CPU11 tree, the first Qwen3 discrepancy is layer 0, position 1,
head 1, dimension 10 of the Attention result, before O projection.
The page-wise two-pass FP32 result 0.051513671875 agrees with the FP64
control rounded to BF16. HF and unpaged BF16 SDPA yield 0.0517578125.
Position 0 gives the mapped V in both implementations. The two-token
control reproduces 10 differing elements. On the common prefix, the last
HF logits rank 69 then 30 at 0.310546875 and 0.30859375. The default
provider reverses the order. Its token 9 assertion remains **FAIL**.
The explicit Gather control is reported separately. No provider change,
tolerance change or GPU conclusion follows. L40S p128 remains GPU_NOT_RUN.
