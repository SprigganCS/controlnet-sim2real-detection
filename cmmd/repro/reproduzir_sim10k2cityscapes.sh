#!/usr/bin/env bash
# Tenta reproduzir os CMMD do paper (cenario SIM10K -> Cityscapes) com a versao LOCAL do cmmd.py.
# Alvo: CMMD(s,s')=8.039, CMMD(s,t)=12.707, CMMD(s',t)=11.827. Convencao: CMMD(a,b) = --generated a, --original b.
# Candidatos de alvo t: Cityscapes/cmma (2975 imagens) e FID (500). Nada e escrito fora de cmmd/repro/.
set -uo pipefail
cd "$(dirname "$0")/../.."

PY=env/bin/python
L=cmmd/repro/cmmd_local_modificado.py
O=/home/andre/datasets/originals
S=$O/Sim10K/cmmd
SP=/home/andre/ConfMix/SET_EXPERIMENTS/official_FULL_sim10k2cityscapes_PLATEAU/images/train
T1=$O/Cityscapes/cmma
T2=$O/FID
LOG=cmmd/repro/sim10k2cityscapes.log
TMP=cmmd/repro/ultima_saida.txt

used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
echo "== $(date) | GPU em uso: ${used} MiB | script sha256: $(sha256sum $L | cut -c1-16)" | tee -a $LOG
if [ "$used" -gt 1000 ]; then echo "ERRO: ha outro processo na GPU; abortando." | tee -a $LOG; exit 1; fi

run() {
  echo "### $1" | tee -a $LOG
  HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 $PY -I $L --generated_folder_path "$2" --original_folder_path "$3" > $TMP 2>&1
  grep -E "CMMD result|Error|error" $TMP | tail -3 | tee -a $LOG
}

run "CMMD(s,s')        paper 8.039   [s=Sim10K/cmmd, s'=official_FULL_sim10k2cityscapes_PLATEAU]" "$S"  "$SP"
run "CMMD(s,t=cmma)    paper 12.707" "$S"  "$T1"
run "CMMD(s',t=cmma)   paper 11.827" "$SP" "$T1"
run "CMMD(s,t=FID)     paper 12.707" "$S"  "$T2"
run "CMMD(s',t=FID)    paper 11.827" "$SP" "$T2"
echo "== fim $(date)" | tee -a $LOG
