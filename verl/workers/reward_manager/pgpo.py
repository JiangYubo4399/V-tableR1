# Copyright 2026 V-tableR1 authors
# Licensed under the Apache License, Version 2.0

"""Concurrent reward manager for the external V-tableR1 process critic."""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import torch

from verl import DataProto
from verl.workers.reward_manager import register
from verl.workers.reward_manager.abstract import AbstractRewardManager


@register("pgpo")
class PGPORewardManager(AbstractRewardManager):
    """Decode trajectories and score critic requests concurrently."""

    def __init__(
        self,
        tokenizer,
        num_examine,
        compute_score,
        reward_fn_key="data_source",
        max_workers: int = 32,
        **_: Any,
    ) -> None:
        if compute_score is None:
            raise ValueError("PGPORewardManager requires recipe/v_table_r1/reward.py")
        self.tokenizer = tokenizer
        self.num_examine = num_examine
        self.compute_score = compute_score
        self.reward_fn_key = reward_fn_key
        self.max_workers = max(1, int(max_workers))

    def _prepare(self, data_item):
        prompt_length = data_item.batch["prompts"].shape[-1]
        valid_response_length = int(data_item.batch["attention_mask"][prompt_length:].sum().item())
        valid_response_ids = data_item.batch["responses"][:valid_response_length]
        response_str = self.tokenizer.decode(valid_response_ids, skip_special_tokens=True)
        eos_token = self.tokenizer.eos_token
        if eos_token and response_str.endswith(eos_token):
            response_str = response_str[: -len(eos_token)]
        return {
            "data_source": data_item.non_tensor_batch[self.reward_fn_key],
            "solution_str": response_str,
            "ground_truth": data_item.non_tensor_batch["reward_model"]["ground_truth"],
            "extra_info": data_item.non_tensor_batch.get("extra_info", {}),
        }, valid_response_length

    def __call__(self, data: DataProto, return_dict: bool = False):
        reward_from_rm_scores = self._extract_reward_from_rm_scores(data, return_dict)
        if reward_from_rm_scores is not None:
            return reward_from_rm_scores

        prepared = [self._prepare(data[index]) for index in range(len(data))]
        arguments = [item[0] for item in prepared]
        with ThreadPoolExecutor(max_workers=min(self.max_workers, len(arguments))) as executor:
            results = list(executor.map(lambda kwargs: self.compute_score(**kwargs), arguments))

        reward_tensor = torch.zeros_like(data.batch["responses"], dtype=torch.float32)
        reward_extra_info = defaultdict(list)
        for index, (result, (_, response_length)) in enumerate(zip(results, prepared, strict=True)):
            if not isinstance(result, dict) or "score" not in result:
                raise TypeError("PGPO compute_score must return a dictionary containing 'score'")
            reward_tensor[index, max(0, response_length - 1)] = float(result["score"])
            for key, value in result.items():
                reward_extra_info[key].append(value)

        if self.num_examine > 0:
            for index in range(min(self.num_examine, len(arguments))):
                print("[pgpo response]", arguments[index]["solution_str"])
                print("[pgpo reward]", results[index])

        if return_dict:
            return {"reward_tensor": reward_tensor, "reward_extra_info": reward_extra_info}
        return reward_tensor
