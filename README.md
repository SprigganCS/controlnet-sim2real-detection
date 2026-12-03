# controlnet-sim2real-detection

Tradução sim-to-real com preservação de geometria (Stable Diffusion 1.5 + ControlNet Canny) para adaptação de domínio não supervisionada em detecção de veículos (YOLOv5, classe `car`).

A pergunta do projeto: a perda de anotações durante a tradução de imagem (CycleGAN) explica o platô do ConfMix-Distill no nuScenes? Para testar, o CycleGAN é substituído por um tradutor condicionado nas bordas da imagem original, e medimos (1) quantas caixas anotadas sobrevivem à tradução, (2) o mAP depois do treino de adaptação.

Cenário principal: DOLPHINS → nuScenes. Cenário secundário: DOLPHINS → Cityscapes.

## Estrutura

| Pasta | Conteúdo |
|---|---|
| `amostra/` | Sorteio da amostra do piloto (seed 2026): 20 imagens de calibração e 250 de avaliação. |
| `gerar/` | Tradução SD 1.5 + ControlNet Canny (`gerar.py` para o piloto, `gerar_lote.py` para o dataset completo em shards, `unificar_p1.py` para juntar os shards). |
| `analise/` | Sobrevivência pareada SD vs. CycleGAN, proxy de alucinação ("detecções novas"), reavaliação de mAP em três protocolos, AP por tamanho, auditoria dos rótulos de validação e preparo da ablação C6. |
| `cmmd/` | CMMD do piloto e scripts de reprodução dos valores de CMMD publicados. |
| `figuras/` | Geração de tabelas e figuras. |
| `treino/` | YAMLs e scripts de lançamento dos treinos e das inferências com o ConfMix-Distill. |

## Dependências externas

- **ConfMix-Distill** (YOLOv5 modificado): `uda_train.py`, `train.py`, `detect.py` e `tools/eval_map.py`. Os scripts de `treino/` chamam esse repositório.
- **Juiz de sobrevivência**: YOLOv5m pré-treinado no COCO (classes car/truck/bus), via o script `run_annotation_survival.py` do experimento de sobrevivência de anotações.
- **Pesos**: `stable-diffusion-v1-5/stable-diffusion-v1-5` (fp16) e `lllyasviel/control_v11p_sd15_canny` (fp16), lidos do cache do HuggingFace com `HF_HUB_OFFLINE=1`.
- **CMMD**: embeddings do CLIP `openai/clip-vit-large-patch14-336`. `cmmd/repro/cmmd_head_repo.py` e `cmmd/repro/cmmd_local_modificado.py` são cópias do script de CMMD do repositório `effl-lab/cmmd` (versão commitada e versão modificada localmente, respectivamente).

Os caminhos dos datasets e dos repositórios estão fixos nos scripts (`/home/andre/...`) e precisam ser ajustados para outro ambiente.

## Ambiente

Tradução e análises: Python 3.11, versões em `requirements.txt`. Treinos do ConfMix-Distill: ambiente próprio do repositório (Python 3.7, torch 1.13.1). A recomputação de mAP usa o pacote `mean_average_precision`.

## Tradução

```bash
# piloto: 250 imagens de avaliação, escala do ControlNet 1.0
python gerar/gerar.py --stems-file amostra/avaliacao.txt --scale 1.0 --out-dir traducoes/avaliacao_s1.0

# dataset completo em shards (uma GPU por shard)
CUDA_VISIBLE_DEVICES=0 python gerar/gerar_lote.py --src-dir <dolphins3_vehicle/images/train> \
    --stems-file shard_0.txt --out-dir traducoes/p1_shard_0 --sem-extras

# junta os shards em uma pasta única (hardlinks) e confere a integridade
python gerar/unificar_p1.py --shards-dir traducoes --out-dir traducoes/dolphins_full_s1.0 \
    --labels-src <dolphins3_vehicle/labels/train> --expected-stems stems_7538.txt
```

Configuração usada: 1024×576, 20 passos UniPC, guidance 7.5, Canny 100/200 depois do redimensionamento, `controlnet_conditioning_scale` 1.0 (fixada antes de olhar os resultados), seed `2026 + int(stem)`, sem LoRA. O prompt descreve a cena sem citar carros. A geração não é reprodutível bit a bit na GPU; as imagens foram geradas uma vez e guardadas.

## Protocolos de avaliação de mAP

O `detect.py` do YOLOv5 não grava imagens sem detecções acima de `conf_thres`, e o `eval_map.py` itera só sobre as imagens presentes no `detections.json`. Isso retira imagens do denominador e infla o mAP. Por isso os resultados são reportados em três protocolos (`analise/reavaliar_tres_protocolos.py`):

- **completo** (primário): todas as 5.869 imagens de validação do nuScenes; imagens ausentes recebem predição vazia.
- **paper**: réplica do `eval_map.py` original, para continuidade com os artigos anteriores.
- **limpo**: todas as imagens, descartando caixas GT corrompidas (centro fora da imagem ou `w`/`h` > 1), que somam cerca de 12% das caixas de validação do nuScenes.

## Observação sobre o CMMD

A função `rbf()` do script de CMMD usado nos artigos anteriores não calcula o kernel par a par; o valor resultante não vai a ~0 para duas amostras da mesma distribuição e muda quando as linhas são permutadas. `cmmd/cmmd_piloto.py` calcula esse protocolo (para comparação com os artigos) e a formulação oficial do CMMD (sigma 10, escala 1000), com e sem normalização L2.
