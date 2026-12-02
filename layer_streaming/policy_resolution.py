"""Shared checkpoint and CLI execution-policy resolution."""

from dataclasses import fields, replace
from enum import Enum

from .adapter import ExecutionPolicy, WeightFormat
from .specs import QuantizationSpec


def resolve_execution_policy(
    config,
    *,
    granularity="matrix_group",
    weight_store="pinned_staging",
    slots=2,
    prefetch_depth=None,
    vocab_mode=None,
    embedding_mode="auto",
    lm_head_mode="auto",
    weight_format="auto",
    quant_granularity="auto",
    group_size=None,
    scale_dtype="auto",
    embedding_dtype="auto",
    lm_head_dtype="auto",
    norm_dtype="auto",
    vocab_chunk_bytes=None,
    linear_backend=None,
):
    """Resolve the common policy while preserving entry-point defaults."""
    inferred = ExecutionPolicy.from_config(config)
    quant_config = (
        config.get("quantization_config") if isinstance(config, dict)
        else getattr(config, "quantization_config", None)
    ) or {}
    selected_format = (
        inferred.weight_format if weight_format == "auto" else WeightFormat(weight_format)
    )
    if (
        weight_format != "auto"
        and (inferred.quantization is not None or
             quant_config.get("quant_method") in {"awq", "gptq"})
        and selected_format != inferred.weight_format
    ):
        raise ValueError(
            "weight format {} conflicts with checkpoint metadata {}".format(
                selected_format.value, inferred.weight_format.value
            )
        )
    quantization = inferred.quantization
    if "int8" in selected_format.value or "int4" in selected_format.value:
        bits = 8 if "int8" in selected_format.value else 4
        if quantization is None or quantization.bits != bits:
            quantization = QuantizationSpec(
                bits=bits,
                granularity="per_channel" if bits == 8 else "per_group",
                group_size=None if bits == 8 else (group_size or 64),
            )
        selected_granularity = (
            quantization.granularity
            if quant_granularity == "auto"
            else quant_granularity
        )
        selected_group_size = group_size if selected_granularity == "per_group" else None
        if selected_granularity == "per_group" and selected_group_size is None:
            selected_group_size = quantization.group_size or 64
        quantization = QuantizationSpec(
            bits=bits,
            scheme=quantization.scheme,
            granularity=selected_granularity,
            group_size=selected_group_size,
            scale_dtype=(
                quantization.scale_dtype if scale_dtype == "auto" else scale_dtype
            ),
            zero_point=quantization.zero_point,
            zero_point_dtype=quantization.zero_point_dtype,
            packing=quantization.packing,
            axis=quantization.axis,
        )
    else:
        if quant_granularity != "auto" or group_size is not None or scale_dtype != "auto":
            raise ValueError("quantization options require an INT8 or INT4 weight format")
        quantization = None
    selected_embedding = (
        "streamed" if embedding_mode == "auto" else embedding_mode
    )
    selected_lm_head = "streamed" if lm_head_mode == "auto" else lm_head_mode
    if vocab_mode is not None:
        for name, value in (("embedding_mode", embedding_mode),
                            ("lm_head_mode", lm_head_mode)):
            if value != "auto" and value != vocab_mode:
                raise ValueError("vocab_mode conflicts with explicit {}".format(name))
        selected_embedding = vocab_mode
        selected_lm_head = vocab_mode
    return replace(
        inferred,
        granularity=granularity,
        weight_format=selected_format,
        quantization=quantization,
        cpu_weight_mode=weight_store,
        embedding_mode=selected_embedding,
        lm_head_mode=selected_lm_head,
        slot_count=slots,
        prefetch_depth=slots if prefetch_depth is None else prefetch_depth,
        embedding_dtype=(
            inferred.embedding_dtype if embedding_dtype == "auto" else embedding_dtype
        ),
        lm_head_dtype=(
            inferred.lm_head_dtype if lm_head_dtype == "auto" else lm_head_dtype
        ),
        norm_dtype=inferred.norm_dtype if norm_dtype == "auto" else norm_dtype,
        vocab_chunk_bytes=(
            inferred.vocab_chunk_bytes
            if vocab_chunk_bytes is None
            else vocab_chunk_bytes
        ),
        linear_backend=linear_backend,
    )


def effective_policy_report(policy, option_sources):
    """Describe effective values beside the input sources that selected them."""
    values = {}
    for field in fields(policy):
        value = getattr(policy, field.name)
        if isinstance(value, Enum):
            value = value.value
        elif value is not None and hasattr(value, "as_dict"):
            value = value.as_dict()
        values[field.name] = value
    return {
        "values": values,
        "option_sources": dict(sorted(option_sources.items())),
        "inferred_from": "checkpoint config.json",
    }
