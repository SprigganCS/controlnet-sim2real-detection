#!/usr/bin/env bash
# Tenta reproduzir os CMMD do paper (cenario DOLPHINS -> nuScenes) com a versao LOCAL do cmmd.py.
# Paper: CMMD(s,s')=11.134, CMMD(s,t)=12.150, CMMD(s',t)=11.657. Convencao: CMMD(a,b) = --generated a, --original b.
# Candidatos de alvo t: NuScenes_car_only/images/train (27430) e /images/val (5869). Nada e escrito fora de cmmd/repro/.
set -uo pipefail
cd "$(dirname "$0")/../.."

PY=env/bin/python
L=cmmd/repro/cmmd_local_modificado.py
O=/home/andre/datasets/originals
S=$O/dolphins3_vehicle/images/train
SP=/home/andre/ConfMix/SET_EXPERIMENTS/official_FULL_dolphins2nuscenes_NOCROP_NOLOAD_NOLAMBDA_PLATEAU/images/train
T1=$O/NuScenes_car_only/images/train
T2=$O/NuScenes_car_only/images/val
LOG=cmmd/repro/dolphins2nuscenes.log
TMP=cmmd/repro/ultima_saida.txt

used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
echo "== $(date) | GPU em uso: ${used} MiB | script sha256: $(sha256sum $L | cut -c1-16)" | tee -a $LOG
if [ "$used" -gt 1000 ]; then echo "ERRO: ha outro processo na GPU; abortando." | tee -a $LOG; exit 1; fi

run() {
  echo "### $1" | tee -a $LOG
  HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 $PY -I $L --generated_folder_path "$2" --original_folder_path "$3" > $TMP 2>&1
  grep -E "CMMD result|Error|error" $TMP | tail -3 | tee -a $LOG
}

run "CMMD(s,s')         paper 11.134  [s=dolphins3_vehicle/images/train, s'=official_FULL_dolphins2nuscenes_...]" "$S"  "$SP"
run "CMMD(s',t=train)   paper 11.657  [t=NuScenes_car_only/images/train]" "$SP" "$T1"
run "CMMD(s,t=train)    paper 12.150" "$S"  "$T1"
run "CMMD(s',t=val)     paper 11.657  [t=NuScenes_car_only/images/val]" "$SP" "$T2"
run "CMMD(s,t=val)      paper 12.150" "$S"  "$T2"
echo "== fim $(date)" | tee -a $LOG
