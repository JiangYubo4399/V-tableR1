#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
: "${RAW_DATA:?Set RAW_DATA to the input JSONL file}"
DATA_DIR=${DATA_DIR:-"${ROOT_DIR}/data/v_table_r1"}

cd "${ROOT_DIR}"
python -m recipe.v_table_r1.prepare_data --input "${RAW_DATA}" --output-dir "${DATA_DIR}"
