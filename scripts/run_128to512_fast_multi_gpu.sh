#!/usr/bin/env bash
set -euo pipefail

REPO=${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
PYTHON=${PYTHON:-python}
INPUT_ROOT=${INPUT_ROOT:-$REPO/data/128to512/input}
OUTPUT_ROOT=${OUTPUT_ROOT:-$REPO/output/128to512_pu_ray_fast}
MODEL=${MODEL:-$REPO/models/buildingworld_open3d_qcache_q256_gpu45.pt}
GPUS=${GPUS:-0}

R=${R:-16}
PATCH_K=${PATCH_K:-16}
QUERY_K=${QUERY_K:-10}
NUM_OP=${NUM_OP:-256}
MARCHING_STEPS=${MARCHING_STEPS:-6}
BATCH_SIZE=${BATCH_SIZE:-8192}
QUERY_CHUNK_SIZE=${QUERY_CHUNK_SIZE:-262144}
KNN_WORKERS=${KNN_WORKERS:-8}
OUTPUT_FORMAT=${OUTPUT_FORMAT:-ply}
OP_MODE=${OP_MODE:-generated}

cd "$REPO"
"$PYTHON" scripts/pu_ray_fast.py \
    --input-root "$INPUT_ROOT" \
    --output-root "$OUTPUT_ROOT" \
    --model "$MODEL" \
    --gpus "$GPUS" \
    --r "$R" \
    --patch-k "$PATCH_K" \
    --query-k "$QUERY_K" \
    --num-op "$NUM_OP" \
    --marching-steps "$MARCHING_STEPS" \
    --batch-size "$BATCH_SIZE" \
    --query-chunk-size "$QUERY_CHUNK_SIZE" \
    --knn-workers "$KNN_WORKERS" \
    --op-mode "$OP_MODE" \
    --output-format "$OUTPUT_FORMAT" \
    --skip-existing
