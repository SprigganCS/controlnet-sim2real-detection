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

mkdir -p /home/andre/workspace_uda/tmp /home/andre/workspace_uda/logs /home/andre/workspace_uda/runs/train

PGID="$(ps -o pgid= -p $$ | tr -d ' ')"
echo "$PGID" > /home/andre/workspace_uda/tmp/ws2_city_sd.pgid

TS="$(date -u +%Y%m%dT%H%M%SZ)"
QUEUE_LOG="/home/andre/workspace_uda/logs/ws2_city_sd_queue_${TS}.log"
exec >> "$QUEUE_LOG" 2>&1

echo "[$(date -u +"%Y-%m-%dT%H:%M:%SZ")] Queue started PID=$$ PGID=${PGID} TS=${TS}"

cd /home/andre/ConfMix

for r in 1 2 3; do
  RUN_NAME="SD_CONS2_dolph2city_r${r}"
  if [ -e "/home/andre/workspace_uda/runs/train/${RUN_NAME}/weights/last.pt" ]; then
    echo "[$(date -u +"%Y-%m-%dT%H:%M:%SZ")] Skipping ${RUN_NAME}: weights/last.pt already exists."
    continue
  fi

  echo "[$(date -u +"%Y-%m-%dT%H:%M:%SZ")] Iniciando ${RUN_NAME}..."
  /home/andre/miniconda3/envs/ConfMix/bin/python uda_train.py \
    --weights /home/andre/ConfMix/runs/train/FULL_MODELS/dolphins_FULL/weights/last.pt \
    --teacher_weights /home/andre/ConfMix/runs/train/FULL_MODELS/dolphins_FULL/weights/last.pt \
    --use_distill \
    --data /home/andre/workspace_uda/ws2_configs/sd_dolph2city_distill_ws2.yaml \
    --hyp data/hyps/hyp.scratch-low.yaml \
    --epochs 50 \
    --batch-size 2 \
    --imgsz 600 \
    --workers 4 \
    --device "" \
    --project /home/andre/workspace_uda/runs/train \
    --name "${RUN_NAME}" \
    >> "/home/andre/workspace_uda/logs/ws2_city_sd_r${r}_${TS}.log" 2>&1

  echo "[$(date -u +"%Y-%m-%dT%H:%M:%SZ")] Concluido ${RUN_NAME}."

  if [ "$r" -lt 3 ]; then
    echo "[$(date -u +"%Y-%m-%dT%H:%M:%SZ")] Cooldown 120s antes de r$((r+1))..."
    sleep 120
  fi
done

echo "[$(date -u +"%Y-%m-%dT%H:%M:%SZ")] Fila Cityscapes SD-Distill 3/3 concluida."
