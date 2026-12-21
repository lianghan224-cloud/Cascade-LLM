# N0-N6: isolated model-architecture research candidate

This candidate is not production qualification. No GPU was probed or used
during development. Ordinary run/chat/serve/benchmark admission, existing
Generic/Native providers, and production hybrid allowlists remain unchanged.
Do not start the commands below until a single GPU has been explicitly made
available. Never use another job's device or automatically wait for a card.

## Workloads and environment

Use the sealed candidate source, not main or an earlier checkout. Record the
commit/tree, source checksums, model revision and all actual software/device
identities. Keep output directories unique. The old-model Native routes use
their original pinned Torch 2.4.1+cu121 runtime. Qwen4's matched CPU reference
uses Python 3.11.18 / Torch 2.8.0+cpu / Transformers 5.27.0 eager CPU.
The first *unvalidated* Qwen4 CUDA candidate requires Torch 2.8.0 CUDA 12.6.
These are separate environments: do not upgrade the old Native environment
in place. CUDA execution must never silently become CPU simulation.

Real Qwen4 is a hybrid Gated DeltaNet/QSA/PLE/MoE model, not Qwen3 with more
experts. On one 24 GiB card, B1 only, BF16 text, the declared plan allows
up to 4096 tokens with explicit budget (default 128), not a qualified length.
Two staging slots, common weights per layer, routed expert union, row-only
embedding and PLE reads, bounded LM-head chunks and physical QSA KV pages.
State is published only after the compute/copy completion proof; no retry
after submission with unknown completion. Workspace is an allowance, not
an allocator or physical PCIe measurement. B2 is explicitly rejected.

## N0/N6 CPU-only regression

From sealed source with installed project dependencies (no downloads):
```bash
export CUDA_VISIBLE_DEVICES=-1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
out=$(mktemp -d "$HOME/cascade-results/n0n6.XXXXXXXX")
for p in basic paged_correctness dense_fake lifecycle deployment alpha_service kv_retirement no_gpu_research backend_plan model_compat backend_optimization; do
  python tools/run_cpu_profile.py --profile "$p" --output "$out/$p"
done
python deployment/docker/source_integrity.py verify --root .
```

The CPU profile uses exact selected methods for mixed modules and actual
CUDA/driver/kernel guards. Real-model HF/streaming replays are separate from
the unit-test totals. Full independent Qwen4 35B CPU BF16 reference can be
generated with its isolated interpreter; it requires ample host RAM:
```bash
$HF_CPU_PY -m tools.export_qwen4_hf_cpu --checkpoint "$Q4" --ids 9419,1814,0 --chunks 2,1 --trace --out "$OUT/ref-2plus1.pt"
$HF_CPU_PY -m tools.export_qwen4_hf_cpu --checkpoint "$Q4" --g3-suite --out "$OUT/hf-suite"
$HF_CPU_PY -m tools.replay_qwen4_stream_cpu --checkpoint "$Q4" --ref "$OUT/ref-2plus1.pt" --out "$OUT/sim-2plus1.pt"
$HF_CPU_PY -m tools.compare_qwen4_artifacts --ref "$OUT/ref-2plus1.pt" --got "$OUT/sim-2plus1.pt" --trace
```
Use fixed token IDs, not a substitute tokenizer. A checkpoint metadata and
download-receipt identity is not a fresh hash of every physical weight byte.
Verify original checkpoint shard SHA256 against the official manifest before
moving it between machines. For synthetic fixtures, payload hash is checked.

## GPU commands (manual only)

Set explicit GPU visibility only when authorized; one workload at a time.
```bash
export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
export MODELS="$HOME/models"
export Q4="$MODELS/Qwen4-35B-A3B"
export Q3="$MODELS/Qwen3-30B-A3B"
export TINY4=/node2/home/liangh/cascade-deliveries/no-gpu-state.G30u6SBO/tiny4
export OUT=$(mktemp -d "$HOME/cascade-results/gpu-research.XXXXXXXX")
# Define OLD_PY, Q4_CUDA_PY, HF_CPU_PY as absolute interpreters in their
# respective environments. On another server transfer fixture/weight/oracle
# files and adjust paths, never silently replace a missing model.
```

G0 / G3 four-layer model (before real 35B). Generate an independent
fixture oracle in CPU-only environment first; the same prompt and chunk
sequence are immutable. If using previously generated fixture, its
fixture_identity.json verifies its actual payload.
```bash
CUDA_VISIBLE_DEVICES=-1 $HF_CPU_PY -m tools.export_qwen4_hf_cpu --checkpoint "$TINY4" --ids 11,17,23,31,37,41,47,53,59 --chunks 5,3,1 --trace --out "$OUT/tiny-hf.pt"
$Q4_CUDA_PY -m tools.qwen4_streaming_research --checkpoint "$TINY4" --cuda cuda:0 --input-ids 11,17,23,31,37 --forced-continuation 41,47,53,59 --chunks 5,3,1 --context 32 --prefill-chunk 5 --head-rows 128 --slots 1 --no-prefetch --trace --output "$OUT/tiny-gpu1"
$Q4_CUDA_PY -m tools.qwen4_streaming_research --checkpoint "$TINY4" --cuda cuda:0 --input-ids 11,17,23,31,37 --forced-continuation 41,47,53,59 --chunks 5,3,1 --context 32 --prefill-chunk 5 --head-rows 128 --slots 2 --trace --output "$OUT/tiny-gpu2"
CUDA_VISIBLE_DEVICES=-1 $HF_CPU_PY -m tools.compare_qwen4_artifacts --ref "$OUT/tiny-hf.pt" --got "$OUT/tiny-gpu1/raw_logits.pt" --trace --got-trace-dir "$OUT/tiny-gpu1" --expect-device cuda:0
CUDA_VISIBLE_DEVICES=-1 $HF_CPU_PY -m tools.compare_qwen4_artifacts --ref "$OUT/tiny-hf.pt" --got "$OUT/tiny-gpu2/raw_logits.pt" --trace --got-trace-dir "$OUT/tiny-gpu2" --expect-device cuda:0
```

G1 old Native profiles. New deterministic token witnesses are provided by
default; pass the original historical ID arrays with --samples if recovered.
Do not claim that these are the historical exact inputs. The driver captures
raw selected logits, actual packed batch widths, actual route/complete/fallback
ledgers, resource release, and bitwise serial-versus-burst. A reference is
mandatory to pass. Independent CPU HF can be exported before GPU allocation,
or explicit GPU HF SDPA can be exported on the authorized single card on a
separate run. Record reference device and attention implementation; do not
treat CPU and GPU reference arithmetic as interchangeable.
```bash
# Run each model sequentially. If HF is incompatible in OLD_PY, use its
# compatible isolated reference interpreter; do not change OLD_PY.
for model in llama qwen3 olmoe; do
  CUDA_VISIBLE_DEVICES=-1 $OLD_PY -m tools.research_old_model_replay --model "$model" --models-root "$MODELS" --plan-only --output "$OUT/g1-plan-$model"
  $OLD_PY -m tools.research_old_model_replay --model "$model" --models-root "$MODELS" --reference-only --reference-gpu --reference-attn sdpa --output "$OUT/g1-hf-$model"
  $OLD_PY -m tools.research_old_model_replay --model "$model" --models-root "$MODELS" --cuda-execute --reference-attn sdpa --reference "$OUT/g1-hf-$model/hf_reference.pt" --output "$OUT/g1-$model"
done
```
Llama requires actual width 2 long, Qwen3 widths 2 and 4, OLMoE width 2.
If an actual width is missing, the test fails instead of equating a client
concurrency setting with an executed batch. An incomplete original historical
sample provenance remains explicitly unqualified.

G2 Qwen3-MoE: real 30B weights are absent on the development host. Do not
substitute Qwen3-8B. Start with an independent tiny Qwen3-MoE fixture and then
run real 30B after the official weights are verified. Both phases use the
explicit reference_paged_exact provider; this is a private research B1 path,
not a Native 32/4/128 or B2 qualification.
```bash
CUDA_VISIBLE_DEVICES=-1 $HF_CPU_PY -m tools.qwen3_moe_b1_reference export --checkpoint "$Q3" --tokens 3 7 11 --forced 13 19 --output "$OUT/q3-hf" --host-budget-gib 128
$OLD_PY -m layer_streaming.moe.research_b1 --execute-cuda --checkpoint "$Q3" --tokens 3 7 11 --forced 13 19 --prefill-backend reference_paged_exact --decode-backend reference_paged_exact --output "$OUT/q3-gpu"
CUDA_VISIBLE_DEVICES=-1 $HF_CPU_PY -m tools.qwen3_moe_b1_reference compare --reference "$OUT/q3-hf" --observed "$OUT/q3-gpu"
```

G3 actual Qwen4 B1. First strict 2+1, then the separately generated 8+2,
16+4, 32+8 goldens. Use exact prompt/forced/chunk partition and traces.
The route-only goldens require exact routing IDs and weights; a full reference
requires all stage fields. Never infer a GPU pass from CPU bitwise parity.
```bash
CUDA_VISIBLE_DEVICES=-1 $HF_CPU_PY -m tools.export_qwen4_hf_cpu --checkpoint "$Q4" --ids 9419,1814,0 --chunks 2,1 --trace --out "$OUT/hf-real.pt"
$Q4_CUDA_PY -m tools.qwen4_streaming_research --checkpoint "$Q4" --cuda cuda:0 --input-ids 9419,1814 --forced-continuation 0 --chunks 2,1 --trace --output "$OUT/real-gpu"
CUDA_VISIBLE_DEVICES=-1 $HF_CPU_PY -m tools.compare_qwen4_artifacts --ref "$OUT/hf-real.pt" --got "$OUT/real-gpu/raw_logits.pt" --trace --got-trace-dir "$OUT/real-gpu" --expect-device cuda:0
# Actual independent free-running greedy B1; not teacher-forced output.
CUDA_VISIBLE_DEVICES=-1 $HF_CPU_PY -m tools.export_qwen4_hf_cpu --checkpoint "$Q4" --ids 9419,1814 --chunks 2 --greedy-steps 2 --trace --out "$OUT/hf-greedy.pt"
$Q4_CUDA_PY -m tools.qwen4_streaming_research --checkpoint "$Q4" --cuda cuda:0 --input-ids 9419,1814 --max-new-tokens 2 --trace --output "$OUT/real-greedy"
CUDA_VISIBLE_DEVICES=-1 $HF_CPU_PY -m tools.compare_qwen4_artifacts --ref "$OUT/hf-greedy.pt" --got "$OUT/real-greedy/raw_logits.pt" --trace --got-trace-dir "$OUT/real-greedy" --expect-device cuda:0
```

The additional actual 35B fixed witnesses can be run directly as follows
(after generation of the independent HF suite in the CPU-only command above):
```bash
$Q4_CUDA_PY -m tools.qwen4_streaming_research --checkpoint "$Q4" --cuda cuda:0 --input-ids 9419,1814,11,17,23,31,37,41 --forced-continuation 47,53 --trace --output "$OUT/g3-8plus2"
$Q4_CUDA_PY -m tools.qwen4_streaming_research --checkpoint "$Q4" --cuda cuda:0 --input-ids 9419,1814,11,17,23,31,37,41,47,53,59,61,67,71,73,79 --forced-continuation 83,89,97,101 --trace --output "$OUT/g3-16plus4"
$Q4_CUDA_PY -m tools.qwen4_streaming_research --checkpoint "$Q4" --cuda cuda:0 --input-ids 9419,1814,11,17,23,31,37,41,47,53,59,61,67,71,73,79,83,89,97,101,103,107,109,113,127,131,137,139,149,151,157,163 --forced-continuation 167,173,179,181,191,193,197,199 --trace --output "$OUT/g3-32plus8"
for case in 8plus2 16plus4 32plus8; do
  CUDA_VISIBLE_DEVICES=-1 $HF_CPU_PY -m tools.compare_qwen4_artifacts --ref "$OUT/hf-suite/hf-$case.pt" --got "$OUT/g3-$case/raw_logits.pt" --trace --got-trace-dir "$OUT/g3-$case" --expect-device cuda:0
done
```

G4 long sequence and real B2 are separate qualification tasks. Current
research binding refuses B2. QSA 2047-2053 is an analytic/synthetic physical
page witness, not real 35B 2K acceptance. Do not claim arbitrary context.
G5 benchmark, pressure, cancel/disconnect, PCIe and allocator peaks ONLY
after all applicable G0/G1/G2/G3 numeric and lifecycle gates pass. At least
three independent repetitions. Use Qwen4 --timing (no --trace or forced continuation)
only after correctness; compare token IDs against the accepted diagnostic run.
A single timing receipt explicitly reports insufficient_samples. Safety reserve and
logical byte counts do not establish real memory or transfer measurements.

Rollback: stop research launch, preserve failed raw data and do not replay
an in-flight failed step. Select the previous sealed candidate commit in a
separate worktree; never reset or overwrite the live service or main.
