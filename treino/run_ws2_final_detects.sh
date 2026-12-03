#!/usr/bin/env bash
set -euo pipefail

export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export NUMEXPR_NUM_THREADS=4
export YOLOV5_CONFIG_DIR=/home/andre/workspace_uda/tmp/ultralytics_cfg
export MPLCONFIGDIR=/home/andre/workspace_uda/tmp/mpl_cfg
export CUDA_CACHE_PATH=/home/andre/workspace_uda/tmp/cuda_cache
export PYTHONDONTWRITEBYTECODE=1

PY="/home/andre/miniconda3/envs/ConfMix/bin/python"
DETECT_PY="/home/andre/ConfMix/detect.py"
DATA_YAML="/home/andre/workspace_uda/ws2_configs/full_confmix_dolph2nusc_ws2.yaml"
OUT_PROJ="/home/andre/workspace_uda/piloto_controlnet/out/reavaliacao_map/detections_final"
LOG_DIR="/home/andre/workspace_uda/logs"

NUSC_VAL="/home/andre/datasets/originals/NuScenes_car_only/images/val"
CITY_VAL="/home/andre/datasets/originals/Cityscapes/images/val/all_val"

mkdir -p "$OUT_PROJ" "$LOG_DIR" /home/andre/workspace_uda/tmp

BUSY="$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader | tr -d '[:space:]')"
if [ -n "$BUSY" ]; then
  echo "ERROR: ws2 GPU 0 busy before start: $BUSY" >&2
  exit 1
fi

check_temp() {
  local temp
  temp="$(nvidia-smi -i 0 --query-gpu=temperature.gpu --format=csv,noheader,nounits | tr -d '[:space:]')"
  echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] GPU 0 temp=${temp}C"
  if [ "$temp" -ge 74 ]; then
    echo "ABORT: GPU 0 temp=${temp}C >= 74C" >&2
    exit 1
  fi
}

run_one() {
  local name="$1"
  local weights="$2"
  local src="$3"
  check_temp
  echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] Running detect.py for ${name}..."
  "$PY" "$DETECT_PY" \
    --weights "$weights" \
    --source "$src" \
    --data "$DATA_YAML" \
    --nosave \
    --exist-ok \
    --device "" \
    --project "$OUT_PROJ" \
    --name "$name" \
    > "${LOG_DIR}/detect_final_${name}.log" 2>&1
  sleep 5
}

CKPT_G1="/home/andre/workspace_uda/checkpoints_gpu1"

for pair in \
  "FULL_confmix_dolphins2nuscenes_r2_last:${CKPT_G1}/FULL_confmix_dolphins2nuscenes_r2_last.pt" \
  "SD_transonly_dolph2nusc_r2_last:${CKPT_G1}/SD_transonly_dolph2nusc_r2_last.pt" \
  "CycleGAN_C6_transonly_r1_last:${CKPT_G1}/CycleGAN_C6_transonly_r1_last.pt" \
  "CycleGAN_C6_transonly_r2_last:${CKPT_G1}/CycleGAN_C6_transonly_r2_last.pt" \
  "CycleGAN_C6_transonly_r3_last:${CKPT_G1}/CycleGAN_C6_transonly_r3_last.pt" \
  "CycleGAN_full_transonly_r1_last:${CKPT_G1}/CycleGAN_full_transonly_r1_last.pt" \
  "CycleGAN_full_transonly_r2_last:${CKPT_G1}/CycleGAN_full_transonly_r2_last.pt" \
  "CycleGAN_full_transonly_r3_last:${CKPT_G1}/CycleGAN_full_transonly_r3_last.pt"; do
  name="${pair%%:*}"
  wpath="${pair#*:}"
  run_one "$name" "$wpath" "$NUSC_VAL"
done

for pair in \
  "SD_CONS2_dolph2city_r2_last:/home/andre/workspace_uda/runs/train/SD_CONS2_dolph2city_r2/weights/last.pt" \
  "SD_CONS2_dolph2city_r3_last:/home/andre/workspace_uda/runs/train/SD_CONS2_dolph2city_r3/weights/last.pt"; do
  name="${pair%%:*}"
  wpath="${pair#*:}"
  run_one "$name" "$wpath" "$CITY_VAL"
done

echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] All 10 detect.py runs finished."
