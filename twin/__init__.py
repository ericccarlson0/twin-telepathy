"""twin-telepathy: contrastive weight steering for author digital twins."""

from .importance import ActivationStats, StatsPool, collect_activation_stats, combine_stats, directional_scores, importance_scores
from .models import get_linear_layers, load_model
from .weight_steering import (EditRecord, LayerMasks, apply_edit, compute_masks, random_masks_like,
                       top_fraction_indices, top_fraction_mask)

__all__ = [
    "ActivationStats", "StatsPool", "collect_activation_stats", "combine_stats", "directional_scores", "importance_scores",
    "get_linear_layers", "load_model", "EditRecord", "LayerMasks", "apply_edit",
    "compute_masks", "random_masks_like", "top_fraction_indices", "top_fraction_mask",
]
