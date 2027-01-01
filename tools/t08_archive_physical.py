"""Reconcile sealed CUDA and fusion records with the archived plan. Metadata only.

The caller has pinned the complete export. This check reads trace JSON
and imports the CPU planner, without opening the source checkpoint, tensor
files or a device. It does not authorize a worker or attest model outputs.
"""
from math import prod
from types import SimpleNamespace

from .t06_gemm_proof import _fields, _int, _need
from .t07_selection import digest as pin
from .t08_model import _geometry, _required, logical_tensors
from .t08_physical import _Replay, plan_pipeline_rank
from .t08_worker import _layout, _limits, _rank_options


def _headers(manifest):
    geometry = _geometry(manifest["config"])
    _fields(manifest, dict(schema="cascade.t08.model.v1", geometry=geometry), "sealed geometry")
    result = {}
    backing = logical_tensors(manifest)
    for name, shape in _required(geometry):
        item = backing[name]
        _fields(item, dict(shape=shape, dtype="BF16"), "sealed weight " + name)
        start, stop = item["offsets"]
        _need(_int(start, 0) and _int(stop) and stop-start == 2*prod(shape), "sealed weight bytes")
        result[name] = SimpleNamespace(file=item["shard"], data_offsets=(start, stop),
                                       nbytes=stop-start, shape=shape)
    _need(result.keys() == backing.keys(), "extra sealed tensors")
    return result


def check_rank(run, spec, manifest, planned, row):
    """Recompute rank-local allocations, fused sites and operand descriptors."""
    try:
        index = planned["rank"]
        config = manifest["config"]
        headers = _headers(manifest)
        limits = _limits(spec, config=config)
        options = _rank_options(spec, index)
        _need(options.get("validate_headers", True) is True and (options["fusions"] or spec["device"] == "cuda")
              and spec.get("observe", True) and not spec.get("timing")
              and row["device"].split(":")[0] == spec["device"], "invalid sealed fusion plan")
        # No checkpoint files are present in a completed export. Only this
        # non-executable plan uses the already sealed, measured tensor table.
        stage = plan_pipeline_rank(config, _layout(spec), index, device=row["device"],
                                   **limits, **dict(options, validate_headers=False))
        budget = (stage.budget.as_dict() if stage.budget is not None else
                  dict(host_weight_bytes=stage.rank.host_weight_bytes, storage="cpu_resident"))
        _fields(planned, dict(fusion_sites=stage.fusion_sites(), budget=budget), "sealed rank plan")
        trace = run / f"rank-{index}.jsonl"
        rank = _Replay(stage, spec, limits).read(trace, spec["session"], headers)
        _need(pin(rank.summary()) == pin(row), "inconsistent sealed physical summary")
    except (StopIteration, KeyError, IndexError, TypeError, AttributeError, OSError, RuntimeError) as error:
        raise ValueError(f"incomplete sealed fusion evidence: {error}") from error
