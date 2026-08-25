#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
DATA_DIR=${DATA_DIR:-"${ROOT_DIR}/data/v_table_r1"}
MODEL_PATH=${MODEL_PATH:-Qwen/Qwen3-VL-2B-Instruct}
OUTPUT_DIR=${OUTPUT_DIR:-"${ROOT_DIR}/checkpoints/v_table_r1/sft"}
NNODES=${NNODES:-4}
NPROC_PER_NODE=${NPROC_PER_NODE:-8}
NODE_RANK=${NODE_RANK:-0}
MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}
MASTER_PORT=${MASTER_PORT:-29500}

cd "${ROOT_DIR}"
torchrun \
  --nnodes="${NNODES}" \
  --nproc-per-node="${NPROC_PER_NODE}" \
  --node-rank="${NODE_RANK}" \
  --master-addr="${MASTER_ADDR}" \
  --master-port="${MASTER_PORT}" \
  -m verl.trainer.sft_trainer \
  data.train_files="${DATA_DIR}/sft_train.parquet" \
  data.val_files=null \
  data.train_batch_size=128 \
  data.micro_batch_size_per_gpu=1 \
  data.max_length=4096 \
  data.max_token_len_per_gpu=8192 \
  data.messages_key=messages \
  data.pad_mode=no_padding \
  model.path="${MODEL_PATH}" \
  model.enable_gradient_checkpointing=True \
  engine.strategy=fsdp2 \
  optim.lr=1e-5 \
  trainer.seed=42 \
  trainer.total_epochs="${SFT_EPOCHS:-3}" \
  trainer.project_name=v_table_r1 \
  trainer.experiment_name=sft \
  trainer.nnodes="${NNODES}" \
  trainer.n_gpus_per_node="${NPROC_PER_NODE}" \
  trainer.default_local_dir="${OUTPUT_DIR}" \
  trainer.save_freq="${SAVE_FREQ:-100}"
