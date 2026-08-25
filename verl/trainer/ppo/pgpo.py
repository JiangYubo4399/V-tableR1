# Copyright 2026 V-tableR1 authors
# Licensed under the Apache License, Version 2.0

"""Batch utilities for Process-Guided Policy Optimization (PGPO).

This module implements the length-aware active set from Eq. 10 of
"Anchored Reasoning on Tables". Composite rewards are produced by the
paper-specific reward function, while score-adaptive clipping is implemented
in :mod:`verl.trainer.ppo.core_algos`.
"""

from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from verl import DataProto


def _as_float_array(values: Any, name: str, expected_size: int) -> np.ndarray:
    array = np.asarray(values, dtype=np.float32).reshape(-1)
    if array.size != expected_size:
        raise ValueError(f"PGPO field {name!r} has {array.size} values; expected {expected_size}")
    if not np.isfinite(array).all():
        raise ValueError(f"PGPO field {name!r} contains non-finite values")
    return array


def length_aware_active_set(
    lengths: np.ndarray,
    group_ids: np.ndarray,
    short_quantile: float = 0.25,
    long_quantile_low: float = 0.60,
    long_quantile_high: float = 0.85,
) -> np.ndarray:
    """Return the PGPO active-set mask for grouped rollout lengths.

    Ties at quantile boundaries are retained. This is intentional: excluding
    equal-length trajectories by index would make the method order-dependent.
    """

    lengths = np.asarray(lengths, dtype=np.float32).reshape(-1)
    group_ids = np.asarray(group_ids, dtype=object).reshape(-1)
    if lengths.size != group_ids.size:
        raise ValueError("lengths and group_ids must have identical sizes")
    if not (0 <= short_quantile <= long_quantile_low <= long_quantile_high <= 1):
        raise ValueError("PGPO quantiles must satisfy 0 <= short <= long_low <= long_high <= 1")

    grouped_indices: dict[Any, list[int]] = defaultdict(list)
    for index, group_id in enumerate(group_ids):
        grouped_indices[group_id].append(index)

    active = np.zeros(lengths.size, dtype=bool)
    for indices in grouped_indices.values():
        group_lengths = lengths[indices]
        q_short, q_long_low, q_long_high = np.quantile(
            group_lengths,
            [short_quantile, long_quantile_low, long_quantile_high],
        )
        selected = (group_lengths <= q_short) | (
            (group_lengths >= q_long_low) & (group_lengths <= q_long_high)
        )
        active[np.asarray(indices)] = selected
    return active


def add_pgpo_batch_fields(batch: DataProto, pgpo_config: Any) -> dict[str, float]:
    """Attach process scores, correctness flags, and active-set masks.

    The paper-specific reward manager returns ``pgpo_process_score`` and
    ``pgpo_accuracy`` as reward extra information. They are converted to
    tensors here so they follow all later DataProto splits and device moves.
    """

    import torch

    if not pgpo_config or not pgpo_config.get("enable", False):
        return {}

    batch_size = len(batch)
    required = ("pgpo_process_score", "pgpo_accuracy")
    missing = [key for key in required if key not in batch.non_tensor_batch]
    if missing:
        raise KeyError(
            "PGPO is enabled but reward output is missing "
            f"{missing}. Use recipe/v_table_r1/reward.py with the pgpo reward manager."
        )

    process_scores = _as_float_array(batch.non_tensor_batch["pgpo_process_score"], required[0], batch_size)
    accuracy = _as_float_array(batch.non_tensor_batch["pgpo_accuracy"], required[1], batch_size)
    if ((process_scores < 0) | (process_scores > 1)).any():
        raise ValueError("PGPO process scores must be in [0, 1]")
    if not np.isin(accuracy, [0.0, 1.0]).all():
        raise ValueError("PGPO accuracy flags must be binary")

    response_mask = batch.batch["response_mask"]
    lengths = response_mask.sum(dim=-1).detach().cpu().numpy()
    group_ids = batch.non_tensor_batch["uid"]
    active = length_aware_active_set(
        lengths=lengths,
        group_ids=group_ids,
        short_quantile=float(pgpo_config.get("short_quantile", 0.25)),
        long_quantile_low=float(pgpo_config.get("long_quantile_low", 0.60)),
        long_quantile_high=float(pgpo_config.get("long_quantile_high", 0.85)),
    )

    device = response_mask.device
    batch.batch["pgpo_process_scores"] = torch.as_tensor(process_scores, device=device).unsqueeze(-1)
    batch.batch["pgpo_accuracy"] = torch.as_tensor(accuracy, device=device).unsqueeze(-1)
    batch.batch["pgpo_active_mask"] = torch.as_tensor(active, device=device, dtype=torch.float32).unsqueeze(-1)

    return {
        "pgpo/process_score_mean": float(process_scores.mean()),
        "pgpo/answer_accuracy": float(accuracy.mean()),
        "pgpo/active_fraction": float(active.mean()),
        "pgpo/response_length_mean": float(lengths.mean()),
    }
