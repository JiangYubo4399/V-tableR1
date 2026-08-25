#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
: "${CRITIC_MODEL_PATH:?Set CRITIC_MODEL_PATH to the trained Qwen3-VL-32B regression critic}"
CRITIC_HOST=${CRITIC_HOST:-0.0.0.0}
CRITIC_PORT=${CRITIC_PORT:-8001}

cd "${ROOT_DIR}"
python -m recipe.v_table_r1.critic_server \
  --model "${CRITIC_MODEL_PATH}" \
  --host "${CRITIC_HOST}" \
  --port "${CRITIC_PORT}" \
  --trust-remote-code
