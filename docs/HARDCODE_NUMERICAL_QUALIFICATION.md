# Independent qualification (22/23/24/26)

Research-only. No change to kernel, production defaults, or frozen tolerances.

**22. Reference placement.** Default is resident official HF BF16 SDPA. Explicit
`--reference-mode cpu_weight_offload` keeps backing weights on CPU; Accelerate
places each weight-bearing module on the target device for its official HF
forward and evicts afterward. Observe direct parameter device/dtype/owner/calls
in the actual forward (after loading). Unobserved weight owners fail closed.
Candidate and reference independently record physical identity. Different-card
substitution is not supported. Small, same-family resident-fit calibration
uses the same UUID/driver/ABI, HF class/source, Torch/Transformers/Accelerate,
frozen inventory and independent non-overlapping processes. Both HF placements
must match bitwise on every vocabulary row, teacher and free; require complete
per-layer hardware SDPA evidence. No automatic fallback. Some MoE conditional
owners or nonstandard HF nesting may be rejected rather than silently approved.

CPU check: independent tiny official Llama, 83-token vocabulary, 8x16+32.
Resident vs real Accelerate CPU offload on CPU: **384/384 teacher rows and
384/384 free rows bitwise equal**. In each mode all 21 weight owners executed
528 times each. Two raw tensors saved outside repository. No card was used;
this proves neither 8B/35B GPU numerical agreement nor an over-VRAM result.

**23. Cases.** The original 8 prompts/forced continuations and strict/practical
gates are unchanged. D2 selects representative admitted widths, neighbors of
the upper limit, and explicit repeatable `--probe-width N`; over-limit widths
are refusal/queue cases, not execution. Width >8 requires additional owners
for physical-width evidence; the frozen primary panel still grades exactly
128 prefill and 256 decode rows per config. On real checkpoint metadata (Llama,
Qwen3, OLMoE), requested N<=13, context 2052, 1024 MiB workspace generated
28 cases/checkpoint without opening CUDA. 256 MiB rejected Llama/Qwen3 at
that scope. Plan-only is not runtime support.

**24. Performance.** `peak_batch_width` is a legacy alias of `peak_emitted_rows`,
scheduler-return mapping size including rows not yet emitting a token. Never
use it as physical width. Record HTTP concurrency, scheduled requests, actual
per-layer operator width and GEMM M separately. Gather prefill uses width 1
per call, even when the work item contains several requests. Two warmups and
three independent paired timing processes per arm; no operator tracing or
PCIe rate sampling during timing. Software completed weight-copy payload per
step/per output token is not measured link traffic. An explicit card diagnostic
samples NVML's whole-device RX/TX rates (device UUID, monotonic times, vendor
KB/s unit, 20-ms counter window); includes other processes, may report
UNAVAILABLE. Never integrate sampled rates into per-request physical bytes.
No GPU measurement, speedup, or over-VRAM claim in this work.

**26. Generic.** Do not promote Generic or borrow Native results. Produce one
primary panel per frozen model/config as follows. `python -m tools.generic_d2_panel
prepare --case PRIMARY.json --out CASES` emits the 8 fixed inputs. For each
run `python -m tools.qualify_generic_decode --arm ARM --checkpoint CHECKPOINT
--model MODEL --target-sm SM --case CASES/owner-I.json --mode forced --output
NEW_RUN_DIR` (one hf-cuda, two independent generic processes). Supply JSON
ARM_MATRIX mapping each owner ID to candidate/reference/repeat directories.
`python -m tools.generic_d2_panel grade --case PRIMARY.json --arms ARM_MATRIX
--sm SM --out REPORT`. Verifies each original producer/real route, full row
and same-card HF with original independent repeat before grading both phases
separately. Scope: B1 teacher-forced, reference_paged_exact Prefill and original
Generic Decode. Not free-generation, large-service, full MoE or production
qualification. Never replace the previous L40S 253/256 failed Decode result.

- Re-read immutable historical GPU captures **on CPU**. Llama GQA: 935/8192
  Prefill and 958/4096 Decode BF16 attention elements differ at identical
  layer-0 Q/K/V. OLMoE MHA: 0/2048 then 296/2048 (documented FP32 same-input
  proxy); its historic Decode full-vocab has 415/50304 outside the frozen
  element gate and both ordered Top-10 rankings fail. Qwen3 historical raw
  Q/K/V is missing. These are distinct captures, not one universal diagnosis.
- `python -m tools.generic_qkv_holdout_cpu --out NEW.json`: 16 actual tiny
  official HF CPU runs, Llama GQA/OLMoE MHA, two unseen seeds and four lengths
  15/17/31/33, each prefill + cached decode. Same captured Q/K/V and causal
  visibility pinned; vary accumulator, summation ordering and BF16 exponent
  rounding one at a time. Across these 32 phase rows, BF16 numerator reproduced
  the CPU local SDPA result; does not generalize. Seven independent synthetic
  boundary geometries vs FP64-to-BF16: FP32 tree 1/19456 unequal vs BF16
  numerator 6099/19456. Not a basis for model-name-specific rounding.
- An eager-vs-SDPA difference does not exclude wrong pages/position or prove
  Cascade's root cause. The older attribution tool now reports UNKNOWN instead
  of an unconditional causal conclusion.

## Real card follow-up (not run)

Use a clean frozen checkout and the matching wheel. FIT is a small
same-family reference checkpoint; LARGE is verified larger than physical VRAM.
Freeze both checkpoint inventories in FROZEN_WEIGHTS. Use separate new
directories and the same explicit target and entry budgets throughout.

```bash
args=(--manifest "$FROZEN_WEIGHTS" --sm "$SM" --wheel "$WHEEL")
python -m tools.qualify_release_d2 hf "${args[@]}" --checkpoint "$FIT" --case "$FIT_PRIMARY" --output "$OUT/fit-res"
python -m tools.qualify_release_d2 hf "${args[@]}" --checkpoint "$FIT" --case "$FIT_PRIMARY" --reference-mode cpu_weight_offload --output "$OUT/fit-off"
python -m tools.qualify_release_d2 hf "${args[@]}" --checkpoint "$LARGE" --case "$PRIMARY" --entry-manifest "$ENTRY" --reference-mode cpu_weight_offload --output "$OUT/large-hf"
for spec in teacher:t serial:s1 serial:s2 free:f; do
  python -m tools.qualify_release_d2 "${spec%:*}" "${args[@]}" --checkpoint "$LARGE" --case "$PRIMARY" --entry-manifest "$ENTRY" --output "$OUT/${spec#*:}"
done
python -m tools.qualify_release_d2 grade --case "$PRIMARY" --manifest "$FROZEN_WEIGHTS" --entry-manifest "$ENTRY" --reference-mode cpu_weight_offload --reference-calibration "$OUT/fit-res" "$OUT/fit-off" --inputs "$OUT/t" "$OUT/large-hf" "$OUT/s1" "$OUT/s2" "$OUT/f" --output "$OUT/grade"
python -m tools.d3_benchmark suite --manifest "$ENTRY" --workload "$D3_WORKLOAD" --warmups 2 --repeats 3 --allow-cuda --output "$OUT/d3"
```

Join the requested matched external baseline separately with tools.d3_external /
tools.d3_external_score. Without independently verified real-card over-VRAM
raw runs and numerical evidence, release acceptance remains outstanding.

### 超物理显存专项（不可由小模型结果代替）
D2 使用已校准的 `cpu_weight_offload` HF，再给原 grade 命令附加
`--over-vram-checkpoint "$CKPT"`；D3 在独立的 `score` 子命令附加同一参数。
两者均在评分端流式重读冻结 safetensors 索引、每个分片和每个 BF16 张量区间，
以内容 SHA、dtype、shape 的多重集合对照**实际加载的去别名权重**，再与该 UUID 的
NVML 整卡字节数作严格大于比较，不使用磁盘占用、压缩包、预留预算或显存峰值。
本专项不支持的权重布局或精度拒绝，不推断。D2 同时要求 strict 和 practical；
D3 同时要求真实批宽及完整资源证据，速度提升仍是独立结论。不带参数默认
`NOT_RUN`，CPU 不能写成绩。当前未运行任何 GPU 或真正超显存实验。
同形 K/V 张量不可交换：评分核对每个权重名、dtype、shape、内容摘要及其真实物理别名组。
只有冻结 safetensors 元数据显式声明的别名可以增加逻辑名称；无法核实的布局不授予专项资格。
NVML 与 nvidia-smi 容量差超过 1 MiB 或使严格大于结论产生分歧，均拒绝。
