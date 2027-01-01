"""JSON configuration precedence for maintained command-line tools."""

import argparse
import json
from pathlib import Path
import sys


def parse_cuda_device(raw):
    """Require a lossless ordinal: some PyTorch builds wrap e.g. cuda:256 to cuda:0."""
    import torch

    prefix, sep, ordinal = raw.partition(":")
    if prefix == "cuda" and sep and ordinal.isascii() and ordinal.isdecimal():
        try:
            index = int(ordinal)
            parsed = torch.device(raw)
            if parsed.index == index and str(parsed) == raw:
                return raw
        except (ValueError, RuntimeError, OverflowError):
            pass
    raise argparse.ArgumentTypeError("expected an exact CUDA device cuda:N, got {!r}".format(raw))


def require_visible_cuda(devices):
    """Check process-local ordinals only at execution time, never in offline planning."""
    import torch

    count = torch.cuda.device_count()
    for device in devices:
        if int(device.partition(":")[2]) >= count:
            raise SystemExit("{} is not visible ({} local CUDA devices)".format(device, count))


def resolve_kv_prefill_default(args):
    """Leave explicit settings intact. Generic CUDA itself only runs Decode."""
    source = getattr(args, "_option_sources", {}).get("kv_prefill_backend")
    if source == "default" or (source is None and args.kv_prefill_backend is None):
        args.kv_prefill_backend = (
            "gather_sdpa_prefill"
            if str(args.device).split(":")[0] != "cpu"
            and args.kv_attention_backend == "generic_cuda" and not args.allow_kv_reference
            else "reference_paged_exact"
        )
    return args


def parse_with_config(parser, argv=None):
    """Parse defaults, a JSON config, then explicit CLI options in that order."""
    parser.allow_abbrev = False
    parser.add_argument("--config", type=Path, help="JSON file of CLI option names")
    argv = list(sys.argv[1:] if argv is None else argv)
    locator = argparse.ArgumentParser(add_help=False)
    locator.add_argument("--config", type=Path)
    config_path = locator.parse_known_args(argv)[0].config
    values = {}
    if config_path is not None:
        try:
            values = json.loads(config_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            parser.error("cannot read --config {}: {}".format(config_path, error))
    if not isinstance(values, dict):
        parser.error("--config must contain a JSON object")
    actions = {action.dest: action for action in parser._actions}
    options = {
        option: action
        for action in parser._actions
        for option in action.option_strings
    }
    explicit = {
        options[token.split("=", 1)[0]].dest
        for token in argv
        if token.split("=", 1)[0] in options
    }
    configured = []
    applied = set()
    for name, value in values.items():
        action = actions.get(name)
        if action is None or not any(opt.startswith("--") for opt in action.option_strings):
            parser.error("unknown --config option {!r}".format(name))
        if name in {"config", "help"}:
            parser.error("--config cannot set {!r}".format(name))
        if name in explicit or value is None:
            continue
        option = next(opt for opt in action.option_strings if opt.startswith("--"))
        if action.nargs == 0:
            if not isinstance(value, bool):
                parser.error("--config option {!r} must be boolean".format(name))
            if value == action.const:
                configured.append(option)
        elif isinstance(action, argparse._AppendAction):
            if not isinstance(value, list):
                parser.error("--config option {!r} must be a list".format(name))
            for item in value:
                configured.extend((option, str(item)))
        elif isinstance(value, (str, int, float)) and not isinstance(value, bool):
            configured.extend((option, str(value)))
        else:
            parser.error("--config option {!r} must be a scalar".format(name))
        applied.add(name)
    for group in parser._mutually_exclusive_groups:
        if any(action.dest in explicit for action in group._group_actions):
            for action in group._group_actions:
                if action.dest not in explicit:
                    option = next((opt for opt in action.option_strings if opt.startswith("--")), None)
                    if option in configured:
                        index = configured.index(option)
                        del configured[index : index + (1 if action.nargs == 0 else 2)]
                        applied.discard(action.dest)
    args = parser.parse_args(configured + argv)
    args._option_sources = {
        name: "cli" if name in explicit else "config" if name in applied else "default"
        for name in actions
        if name not in {"help", "config"}
    }
    return args
