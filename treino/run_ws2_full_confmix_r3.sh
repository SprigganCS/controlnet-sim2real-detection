#!/usr/bin/env bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=0
export YOLOV5_CONFIG_DIR=/home/andre/workspace_uda/tmp/ultralytics_cfg
export MPLCONFIGDIR=/home/andre/workspace_uda/tmp/mpl_cfg
export CUDA_CACHE_PATH=/home/andre/workspace_uda/tmp/cuda_cache
export PYTHONDONTWRITEBYTECODE=1
cd /home/andre/ConfMix
exec /home/andre/miniconda3/envs/ConfMix/bin/python uda_train.py \
  --weights /home/andre/ConfMix/runs/train/FULL_MODELS/dolphins_FULL/weights/last.pt \
  --data /home/andre/workspace_uda/ws2_configs/full_confmix_dolph2nusc_ws2.yaml \
  --hyp data/hyps/hyp.scratch-low.yaml \
  --epochs 50 \
  --batch-size 2 \
  --imgsz 600 \
  --workers 4 \
  --device "" \
  --project /home/andre/workspace_uda/runs/train \
  --name FULL_confmix_dolphins2nuscenes_r3 \
  > /home/andre/workspace_uda/logs/ws2_full_confmix_r3.log 2>&1
