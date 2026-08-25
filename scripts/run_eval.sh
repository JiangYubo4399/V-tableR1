#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
DATA_DIR=${DATA_DIR:-"${ROOT_DIR}/data/v_table_r1"}
: "${POLICY_MODEL_PATH:?Set POLICY_MODEL_PATH to a V-tableR1 checkpoint}"
: "${PGPO_CRITIC_URL:?Set PGPO_CRITIC_URL to the critic /score endpoint}"
export PGPO_CRITIC_URL

cd "${ROOT_DIR}"
python -m verl.trainer.main_ppo \
  algorithm.adv_estimator=grpo \
  data.train_files="${DATA_DIR}/validation.parquet" \
  data.val_files="${DATA_DIR}/validation.parquet" \
  data.train_batch_size=32 \
  data.val_batch_size=32 \
  data.max_prompt_length=2048 \
  data.max_response_length=2048 \
  data.image_key=images \
  actor_rollout_ref.model.path="${POLICY_MODEL_PATH}" \
  actor_rollout_ref.actor.ppo_mini_batch_size=32 \
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.rollout.name="${ROLLOUT_ENGINE:-vllm}" \
  actor_rollout_ref.rollout.n=1 \
  actor_rollout_ref.rollout.temperature=1.0 \
  actor_rollout_ref.rollout.top_p=0.9 \
  reward_model.enable=False \
  reward_model.use_reward_loop=False \
  +reward_model.reward_kwargs.max_workers="${CRITIC_CONCURRENCY:-16}" \
  reward_manager.name=pgpo \
  custom_reward_function.path="${ROOT_DIR}/recipe/v_table_r1/reward.py" \
  custom_reward_function.name=compute_score \
  trainer.val_only=True \
  trainer.val_before_train=True \
  trainer.logger='["console"]' \
  trainer.nnodes="${NNODES:-1}" \
  trainer.n_gpus_per_node="${GPUS_PER_NODE:-8}"
