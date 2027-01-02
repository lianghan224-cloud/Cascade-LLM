#!/usr/bin/env python3
"""Check every Llama linear shape before execution; never select fallback."""

import argparse
import json
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from layer_streaming.model_registry import resolve_model
from layer_streaming.model_inspection import matrix_specs
from layer_streaming import ExecutionPolicy  # noqa: E402
from layer_streaming.hardware import (  # noqa: E402
    CompatibilityRequest,
    CompatibilityResolver,
    HardwareDetector,
    build_compatibility_report,
    default_provider_registry,
)


def _dtype_tag(value):
    return {"bfloat16": "bf16", "float16": "fp16"}.get(value, value)


def _requests(spec, policy, backend, phase, m, workspace):
    requests = []
    for row in matrix_specs(spec, policy):
        quant = row["quantization"]
        weight_format = (_dtype_tag(row["dtype"]) if quant is None else
                         "int{}_{}_{}".format(quant["bits"],quant["scheme"],quant["granularity"]))
        requests.append((row["matrix"],CompatibilityRequest(
            phase=phase, backend_requested=backend, weight_format=weight_format,
            activation_dtype=_dtype_tag("bfloat16" if "bf16" in policy.weight_format.value else "float16"),
            scale_dtype=_dtype_tag(quant["scale_dtype"]) if quant else None,
            group_size=quant["group_size"] if quant else None, m=int(m), n=row["n"], k=row["k"],
            physical_layout="row_major", workspace_limit_bytes=int(workspace),
        )))
    return tuple(requests)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--backend", required=True)
    parser.add_argument("--phase", choices=("prefill", "decode"), default="decode")
    parser.add_argument("--m", type=int, default=1)
    parser.add_argument("--workspace-limit-bytes", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--load-cutlass", action="store_true")
    parser.add_argument("--provider-library")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    spec = resolve_model(args.checkpoint)
    if args.load_cutlass:
        from layer_streaming.providers.cutlass import load_cutlass_w8a16_provider

        load_cutlass_w8a16_provider(args.provider_library)
    policy = ExecutionPolicy.from_config(spec.text_config)
    hardware, runtime = HardwareDetector().detect(args.device, refresh=True)
    registry = default_provider_registry()
    resolver = CompatibilityResolver(registry)
    named_decisions = tuple(
        (name, resolver.resolve(hardware, runtime, request))
        for name, request in _requests(
            spec,
            policy,
            args.backend,
            args.phase,
            args.m,
            args.workspace_limit_bytes,
        )
    )
    report = build_compatibility_report(
        hardware,
        runtime,
        registry,
        decisions=tuple(item[1] for item in named_decisions),
        selected_backend=args.backend,
    )
    payload = report.as_dict()
    payload["model_type"] = spec.model_type
    payload["scope"] = "linear_operator_compatibility_only"
    payload["production_admitted"] = False
    for target, (_, decision) in zip(payload["decisions"], named_decisions):
        target["matrix"] = _
    rendered = json.dumps(payload, indent=2, ensure_ascii=False)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0 if named_decisions and all(item[1].supported for item in named_decisions) else 2


if __name__ == "__main__":
    raise SystemExit(main())
