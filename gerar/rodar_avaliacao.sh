#!/usr/bin/env bash
# Avaliacao de 250 imagens: gera (SD+ControlNet, escala em $1, default 1.0), roda o juiz e a comparacao pareada.
# Use dentro do tmux. Aborta se a GPU nao estiver livre. Nao sobrescreve imagens existentes.
set -euo pipefail
cd "$(dirname "$0")/.."

SCALE="${1:-1.0}"
D="traducoes/avaliacao_s${SCALE}"
OUT="out/sd_aval_s${SCALE}"
C=conferencia_juiz
mkdir -p "$D" "$OUT"
exec > >(tee -a "$D/run.log") 2>&1

echo "== $(date) | escala $SCALE"
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
echo "GPU em uso: ${used} MiB"
if [ "$used" -gt 1000 ]; then
  echo "ERRO: ha outro processo na GPU; abortando (servidor compartilhado)." >&2
  nvidia-smi --query-compute-apps=pid,used_memory --format=csv >&2 || true
  exit 1
fi
for p in $C/source $C/labels; do
  [ "$(ls $p | wc -l)" -eq 250 ] || { echo "ERRO: $p nao tem 250 links" >&2; exit 1; }
done

echo "== 1/3 geracao"
PYTHONDONTWRITEBYTECODE=1 env/bin/python -I gerar/gerar.py --stems-file amostra/avaliacao.txt \
  --scale "$SCALE" --out-dir "$D"
[ "$(ls $D/images | wc -l)" -eq 250 ] || { echo "ERRO: $D/images nao tem 250 imagens" >&2; exit 1; }

echo "== 2/3 juiz"
PYTHONDONTWRITEBYTECODE=1 /home/andre/miniconda3/envs/ConfMix/bin/python -u \
  /home/andre/exp_sobrevivencia/run_annotation_survival.py \
  --source-dir $C/source --translated-dir "$D/images" --labels-dir $C/labels \
  --out-dir "$OUT" --scenario-name "sd_aval_s${SCALE}"

echo "== 3/3 comparacao pareada com o CycleGAN"
env/bin/python -I analise/pareado.py "$OUT"
echo "== fim $(date)"
