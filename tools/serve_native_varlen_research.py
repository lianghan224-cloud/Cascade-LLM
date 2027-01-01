"""Explicit Native varlen *research* HTTP entry. No default or production registration.

Example: python -m tools.serve_native_varlen_research --research-sm sm89
 --research-max-context 129 --research-max-requests 7 --research-workspace-mib 128
 -- --checkpoint PATH --max-active 9 --max-batch-size 5 --prefill-chunk-tokens 32
 --page-count 128 --plan-only
"""
import argparse
import sys


def main(argv=None, *, on_listening=None, _manifest=None, _on_ready=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--gather-sdpa", action="store_true", help="Explicit PyTorch SDPA for both phases")
    parser.add_argument("--attention-mode", choices=("requestwise", "bucketed_sdpa"), default="requestwise",
                        help="Opt in to bounded physical SDPA batches, independent of Dense projection mode")
    parser.add_argument("--research-sm", required=True)
    parser.add_argument("--research-max-context", type=int, required=True)
    parser.add_argument("--research-max-requests", type=int, required=True)
    parser.add_argument("--research-workspace-mib", type=int, required=True)
    parser.add_argument("--research-prefill-batch-tokens",type=int,help="opt-in grouped/chunked Gather Prefill aggregate bound; omitted = original singleton")
    cut = argv.index("--") if "--" in argv else len(argv)
    args = parser.parse_args(argv[:cut])
    if args.attention_mode != "requestwise" and not args.gather_sdpa:
        parser.error("bucketed_sdpa requires the explicit Gather SDPA profile")
    if _manifest is not None and dict(_manifest.native).get("attention_mode","requestwise") != args.attention_mode:
        parser.error("manifest and physical Attention mode differ")
    extra = argv[cut + 1:]
    if not extra:
        parser.error("supply service options after --, including --checkpoint")
    # The common service re-parses these exact options, then checks their binding.
    view = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    view.add_argument("--checkpoint", required=True)
    view.add_argument("--page-size", type=int, default=16)
    view.add_argument("--prefill-chunk-tokens", type=int, default=128)
    parsed, _ = view.parse_known_args(extra)
    reserved = ("--mode","--device","--devices","--native-phased-decode","--kv-attention-backend",
                "--kv-prefill-backend","--native-b2","--native-b4-short","--native-b2-2k",
                "--native-b2-2k-serial-attention","--aligned-bf16","--requestwise-numerics")
    if any(a.split("=", 1)[0] in reserved for a in extra):
        parser.error("research launcher fixes the explicit single CUDA phased route; do not override it")
    from layer_streaming.attention_target import AttentionTarget
    from layer_streaming.attention.paged.native_varlen_research import NativeVarlenResearchPlan, NAME, SDPA
    from layer_streaming.model_config import load_local_model_config
    from layer_streaming.model_registry import resolve_model
    from tools.serve_gloo_pp_cpu import main as serve
    try:
        config = load_local_model_config(parsed.checkpoint)
        g = resolve_model(config).adapter().build_geometry(config)
        if args.research_max_context > g.max_position_embeddings:
            raise ValueError("research context exceeds model position limit")
        plan = NativeVarlenResearchPlan(target=AttentionTarget(args.research_sm), device_index=0,
            provider=SDPA if args.gather_sdpa else NAME,
            geometry=(g.num_attention_heads, g.num_key_value_heads, g.head_dim),
            page_size=parsed.page_size, max_batch_requests=args.research_max_requests,
            max_visible_length=args.research_max_context,
            max_prefill_tokens=parsed.prefill_chunk_tokens,max_prefill_batch_tokens=args.research_prefill_batch_tokens,
            workspace_bytes=args.research_workspace_mib * 1024 ** 2,
            attention_mode=args.attention_mode)
    except (TypeError, ValueError) as exc:
        parser.error(str(exc))
    from contextlib import nullcontext
    scope = nullcontext()
    if _manifest is not None and "dense_compute_mode" in dict(_manifest.native):
        from pathlib import Path
        from tools.t07_selection import runtime_selection
        from layer_streaming.dense_fusion import current, fusion_scope, selected
        from layer_streaming.entry_manifest import service_arguments
        _manifest.verify()
        mode, _, names, _ = runtime_selection(_manifest.profile,_manifest.native,_manifest.limits)
        opts=argparse.ArgumentParser(add_help=False,allow_abbrev=False)
        opts.add_argument("--port", type=int, required=True)
        actual,_=opts.parse_known_args(extra)
        expected=service_arguments(_manifest.profile,_manifest.checkpoint,_manifest.limits,
                                   _manifest.native,port=actual.port)
        if (argv not in (expected, [*expected,"--plan-only"])
                or Path(parsed.checkpoint).resolve()!=_manifest.checkpoint
                or current() is not None and selected()!=names):
            parser.error("service arguments or fusion scope differ from frozen Dense entry")
        if names and current() is None and "--plan-only" not in extra:
            scope=fusion_scope(names)
    with scope:
        return serve([*extra, "--mode", "single", "--device", "cuda",
                  "--native-phased-decode", plan.provider, "--kv-prefill-backend", "gather_sdpa_prefill"],
                 on_listening=on_listening, _native_research_plan=plan,
                 **({'_manifest': _manifest, '_on_ready': _on_ready} if _manifest is not None else {}))


if __name__ == "__main__":
    main()
