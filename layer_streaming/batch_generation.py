"""One shared Transformer work item for fixed or packed ragged requests."""

import torch

from .kv.api import FixedBatchKVCache
from .kv.ragged_api import RaggedBatchKVCache
from .parallel_topology import LocalLayerKVCache


def run_batch_work_item(executor, runtime, request_ids, token_ids, positions):
    """Run each request once, sharing the model's weight transfer for this step."""

    cache = executor.kv_cache
    base_cache = cache.cache if isinstance(cache, LocalLayerKVCache) else cache
    if not isinstance(base_cache, (FixedBatchKVCache, RaggedBatchKVCache)):
        raise TypeError("batch work item requires a batch KV adapter")
    request_ids = tuple(int(item) for item in request_ids)
    if request_ids != tuple(state.request_id for state in cache.states):
        raise ValueError("work item request IDs do not match the KV batch")
    if len(token_ids) != len(request_ids) or len(positions) != len(request_ids):
        raise ValueError("work item needs tokens and positions for each request")
    meta = getattr(base_cache, "work_item_meta", None)
    if isinstance(base_cache, RaggedBatchKVCache) and not getattr(base_cache, "_legacy_shape_phase", False):
        from .batch_schedule import WorkItemMeta
        if type(meta) is not WorkItemMeta:
            raise ValueError("strict ragged submission requires scheduler WorkItemMeta")
    if meta is not None:
        meta.check_live(base_cache.states)
        meta.check_positions(positions)
        if request_ids != meta.request_ids or tuple(map(len, token_ids)) != meta.query_lengths:
            raise ValueError("packed rows disagree with scheduler work item")
    envelope = getattr(runtime, "resource_envelope", None)
    if envelope is not None:
        if meta is None or meta.phase not in ("prefill", "decode"):
            raise ValueError("budget-bound rank needs an authoritative phase")
        bounds = runtime.phase_workspace_bounds
        if len(bounds) != 2 or sum(bounds) != envelope.phase_workspace:
            raise ValueError("rank phase workspace reservations changed after planning")
        envelope.check_step(sum(meta.query_lengths), bounds[0 if meta.phase == "prefill" else 1])
    tokens = tuple(
        torch.as_tensor(item, dtype=torch.long, device=runtime.device)
        for item in token_ids
    )
    strict_positions = isinstance(base_cache, RaggedBatchKVCache) and not base_cache._legacy_shape_phase
    position_tensors = () if strict_positions else tuple(
        torch.as_tensor(item, dtype=torch.long, device=runtime.device)
        for item in positions
    )
    lengths = tuple(int(item.numel()) for item in tokens)
    if any(t.ndim != 1 for t in tokens) or any(length < 1 for length in lengths) or any(
        item.ndim != 1 or position.ndim != 1 or item.shape != position.shape
        for item, position in zip(tokens, position_tensors)
    ):
        raise ValueError("work item tokens and positions must be nonempty 1D pairs")
    if isinstance(base_cache, FixedBatchKVCache):
        if len(set(lengths)) != 1:
            raise ValueError("fixed batch requires equal token counts")
        input_ids = torch.stack(tokens)
        position_ids = torch.stack(position_tensors)
        output_positions = None
    else:
        cache.set_work_item(lengths)
        input_ids = torch.cat(tokens).unsqueeze(0)
        position_ids = (base_cache.create_work_positions(runtime.device) if strict_positions else
                        torch.cat(position_tensors).unsqueeze(0))
        output_positions = tuple(
            sum(lengths[:index + 1]) - 1 for index in range(len(lengths))
        )
    state = executor.begin(
        input_ids, position_ids=position_ids,
        **({"output_positions": output_positions} if output_positions is not None else {}),
    )
    state = executor.finish(runtime.run(executor, state))
    values = state.topk_values
    indices = state.topk_indices
    if isinstance(base_cache, RaggedBatchKVCache):
        values = values.squeeze(0)
        indices = indices.squeeze(0)
    else:
        values = values.squeeze(1)
        indices = indices.squeeze(1)
    return {
        request_id: (values[index], indices[index])
        for index, request_id in enumerate(request_ids)
    }
