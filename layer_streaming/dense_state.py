"""Shared execution state at a completed standard Dense layer boundary."""

from dataclasses import dataclass, field

import torch


@dataclass
class DenseExecutionState:
    hidden_states: torch.Tensor
    position_ids: torch.Tensor
    output_positions: torch.Tensor | None = None
    layer_values: dict = field(default_factory=dict)
    logits: object = None
    topk_values: object = None
    topk_indices: object = None

