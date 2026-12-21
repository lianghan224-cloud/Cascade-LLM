# Model compatibility architecture (research candidate)

Model discovery, model semantics, execution admission, backend capability, and
numerical qualification are separate decisions. Identifying a model or matching
its head dimensions does not authorize a GPU operation or production deployment.

## Extension boundary

- Register an exact model_type and exact architectures with the model registry.
  Collisions are rejected; checkpoint names and arbitrary remote Python code are
  not a model factory. Installed plugins are trusted in-process code.
- Declare layer semantics (attention family, head geometry, norm, position,
  FFN, residual and retained state) in the model-owned declaration. Unknown
  semantics stay undeclared, never inferred from a nearby model family.
- Implement the existing ModelAdapter contract: geometry, weight enumeration,
  checkpoint validation, transfer units and execution planning. For unusual
  stored layouts or state budgets use model-owned inspection code. Metadata
  reports cannot qualify an implementation or select a tokenizer implicitly.
- Reuse the common scheduler, work-item intent, KV and weight-transfer resources.
  Implement model-specific math and state handling only where necessary.
- Normal public execution and research-only routes are not interchangeable.
  External adapters must explicitly bind a trusted phased service/provider and
  validate the actual executor. A declaration alone never expands a model's
  numerical, device, batch, context or production qualification.
- Keep independent CPU and GPU reference evidence by exact source, model and
  runtime. Never loosen the existing HF gate or silently fallback.

## Admission boundaries carried forward

Llama, Qwen3 and OLMoE keep their old verified-route restrictions; a same-shape
checkpoint is not a blanket qualification. Qwen3-MoE and Qwen4 keep explicit
private B1 research entry points. Qwen4 has mixed DeltaNet / QSA / PLE / MoE
semantics, not an ordinary dense/generic attention substitute. Qwen4 real B2,
Qwen3-MoE real 30B weights and new-source GPU tests remain separate work.
Qwen3.5 and DeepSeek advanced model metadata do not establish streaming support.
No new model is accredited as production-ready by this CPU refactor.

## Validation policy

Compare real checkpoint header reports and frozen legacy plan-only JSON against
the previous sealed source, run all original guarded profiles plus compatibility
negatives, validate source and wheel integrity, and repeat real Qwen4 CPU HF
reference checks when the isolated CPU runtime is available. Keep the original
backend-plan research acceptance and G0-G5 GPU release gates unchanged.
