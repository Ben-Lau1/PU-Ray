#!/usr/bin/env bash
set -euo pipefail

export PYTHONUNBUFFERED=1

REPO=${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
export PYTHONPATH="${PYTHONPATH:-$REPO}"
PYTHON=${PYTHON:-python}
GPU=${GPU:-0}

ZIP=${ZIP:-$REPO/data/128to512/out.zip}
INPUT_ROOT=${INPUT_ROOT:-$REPO/data/128to512/out}
OUTPUT_DIR_NAME=${OUTPUT_DIR_NAME:-128to512_buildingworld_open3d_qcache_q256}
LOG=${LOG:-$REPO/log/128to512_inference_after_training.log}
MODEL=${MODEL:-buildingworld_open3d_qcache_q256_gpu45}

R=${R:-16}
PATCH_K=${PATCH_K:-16}
QUERY_K=${QUERY_K:-10}
NUM_OP=${NUM_OP:-256}
MARCHING_STEPS=${MARCHING_STEPS:-6}
BATCH_SIZE=${BATCH_SIZE:-8192}

mkdir -p "$(dirname "$LOG")"
echo "START $(date)" > "$LOG"

wait_for_training() {
    echo "Waiting for BuildingWorld training to finish..." | tee -a "$LOG"
    while pgrep -af "scripts/train_query_cache.*buildingworld_open3d_qcache_q256_gpu45" >/dev/null; do
        tail -n 6 "$REPO/log/buildingworld_open3d_qcache_q256_gpu45.log" | tee -a "$LOG" || true
        sleep 120
    done
    echo "Training process is not running: $(date)" | tee -a "$LOG"
}

wait_for_zip() {
    echo "Waiting for input zip: $ZIP" | tee -a "$LOG"
    while true; do
        if [ -s "$ZIP" ] && unzip -tq "$ZIP" >/dev/null 2>&1; then
            break
        fi
        if [ -s "$ZIP" ]; then
            echo "Zip exists but is not complete yet: $(du -h "$ZIP" | awk '{print $1}') $ZIP" | tee -a "$LOG"
        fi
        sleep 60
    done
    echo "Found zip: $(du -h "$ZIP" | awk '{print $1}') $ZIP" | tee -a "$LOG"
}

prepare_inputs() {
    if [ ! -d "$INPUT_ROOT" ]; then
        mkdir -p "$(dirname "$INPUT_ROOT")"
        echo "Unzipping $ZIP -> $(dirname "$INPUT_ROOT")" | tee -a "$LOG"
        unzip -q "$ZIP" -d "$(dirname "$INPUT_ROOT")"
    fi

    if [ ! -d "$INPUT_ROOT" ]; then
        fallback_root=$(dirname "$INPUT_ROOT")
        echo "Expected $INPUT_ROOT was not created; falling back to $fallback_root" | tee -a "$LOG"
        INPUT_ROOT="$fallback_root"
    fi

    echo "Input tree:" | tee -a "$LOG"
    find "$INPUT_ROOT" -maxdepth 3 -type f \( -name "*.npy" -o -name "*.xyz" -o -name "*.csv" \) | sort | tee "$REPO/log/128to512_input_files.txt" | tee -a "$LOG" >/dev/null
    count=$(wc -l < "$REPO/log/128to512_input_files.txt")
    echo "Input files: $count" | tee -a "$LOG"
    if [ "$count" -eq 0 ]; then
        echo "No point cloud files found under $INPUT_ROOT" | tee -a "$LOG"
        exit 1
    fi
}

run_inference() {
    cd "$REPO"
    while IFS= read -r input_file; do
        echo "Infer: $input_file" | tee -a "$LOG"
        CUDA_VISIBLE_DEVICES="$GPU" "$PYTHON" scripts/pu_ray \
            --input "$input_file" \
            --model "$MODEL" \
            --output-dir "$OUTPUT_DIR_NAME" \
            --r "$R" \
            --patch-k "$PATCH_K" \
            --query-k "$QUERY_K" \
            --num-op "$NUM_OP" \
            --marching-steps "$MARCHING_STEPS" \
            --batch-size "$BATCH_SIZE" \
            --fps >> "$LOG" 2>&1
    done < "$REPO/log/128to512_input_files.txt"
}

wait_for_training
wait_for_zip
prepare_inputs
run_inference

echo "END $(date)" | tee -a "$LOG"
