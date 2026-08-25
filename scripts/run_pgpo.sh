#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
DATA_DIR=${DATA_DIR:-"${ROOT_DIR}/data/v_table_r1"}
: "${POLICY_MODEL_PATH:?Set POLICY_MODEL_PATH to the verified anchored SFT checkpoint}"
: "${PGPO_CRITIC_URL:?Set PGPO_CRITIC_URL, for example http://critic-host:8001/score}"
OUTPUT_DIR=${OUTPUT_DIR:-"${ROOT_DIR}/checkpoints/v_table_r1/pgpo"}
NNODES=${NNODES:-8}
GPUS_PER_NODE=${GPUS_PER_NODE:-8}
ROLLOUT_ENGINE=${ROLLOUT_ENGINE:-vllm}
export PGPO_CRITIC_URL

cd "${ROOT_DIR}"
python -m verl.trainer.main_ppo \
  algorithm.adv_estimator=grpo \
  algorithm.norm_adv_by_std_in_grpo=True \
  algorithm.use_kl_in_reward=False \
  algorithm.pgpo.enable=True \
  algorithm.pgpo.short_quantile=0.25 \
  algorithm.pgpo.long_quantile_low=0.60 \
  algorithm.pgpo.long_quantile_high=0.85 \
  data.train_files="${DATA_DIR}/rl_train.parquet" \
  data.val_files="${DATA_DIR}/validation.parquet" \
  data.train_batch_size=128 \
  data.max_prompt_length=2048 \
  data.max_response_length=2048 \
  data.image_key=images \
  data.seed=42 \
  data.filter_overlong_prompts=True \
  data.truncation=error \
  actor_rollout_ref.model.path="${POLICY_MODEL_PATH}" \
  actor_rollout_ref.model.enable_gradient_checkpointing=True \
  actor_rollout_ref.actor.optim.lr=5e-7 \
  actor_rollout_ref.actor.ppo_mini_batch_size=128 \
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.actor.clip_ratio_low=0.2 \
  actor_rollout_ref.actor.clip_ratio_high=0.28 \
  actor_rollout_ref.actor.policy_loss.loss_mode=pgpo \
  actor_rollout_ref.actor.policy_loss.pgpo_process_threshold_high=0.8 \
  actor_rollout_ref.actor.policy_loss.pgpo_clip_gamma="${PGPO_CLIP_GAMMA:-1.0}" \
  actor_rollout_ref.actor.loss_agg_mode=seq-mean-token-mean \
  actor_rollout_ref.actor.use_kl_loss=False \
  actor_rollout_ref.actor.entropy_coeff=0 \
  actor_rollout_ref.actor.fsdp_config.param_offload=False \
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
  actor_rollout_ref.rollout.name="${ROLLOUT_ENGINE}" \
  actor_rollout_ref.rollout.n=16 \
  actor_rollout_ref.rollout.temperature=1.0 \
  actor_rollout_ref.rollout.top_p=0.9 \
  actor_rollout_ref.rollout.tensor_model_parallel_size="${ROLLOUT_TP:-2}" \
  actor_rollout_ref.rollout.gpu_memory_utilization="${ROLLOUT_GPU_MEMORY:-0.65}" \
  reward_model.enable=False \
  reward_model.use_reward_loop=False \
  +reward_model.reward_kwargs.max_workers="${CRITIC_CONCURRENCY:-32}" \
  reward_manager.name=pgpo \
  custom_reward_function.path="${ROOT_DIR}/recipe/v_table_r1/reward.py" \
  custom_reward_function.name=compute_score \
  +custom_reward_function.reward_kwargs.tau_low=0.5 \
  +custom_reward_function.reward_kwargs.tau_high=0.8 \
  +custom_reward_function.reward_kwargs.alpha=0.5 \
  +custom_reward_function.reward_kwargs.beta=0.2 \
  trainer.project_name=v_table_r1 \
  trainer.experiment_name=pgpo \
  trainer.nnodes="${NNODES}" \
  trainer.n_gpus_per_node="${GPUS_PER_NODE}" \
  trainer.default_local_dir="${OUTPUT_DIR}" \
  trainer.save_freq="${SAVE_FREQ:-20}" \
  trainer.test_freq="${TEST_FREQ:-20}" \
  trainer.total_epochs="${RL_EPOCHS:-1}" \
  "$@"
