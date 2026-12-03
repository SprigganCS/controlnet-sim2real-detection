"""CMMD do piloto (DOLPHINS -> nuScenes): original, CycleGAN e SD+ControlNet (3 escalas) contra o alvo.

Mesmo n (=250) em todos os conjuntos, porque o valor do protocolo do paper depende de n.
Dois protocolos, calculados sobre as mesmas imagens:
  A) "paper": funcoes rbf_mmd/mmd2 de cmmd/repro/cmmd_local_modificado.py (copia do ~/cmmd/cmmd.py usado nos
     artigos), tokens de patch achatados, sigma=0.01. NAO e um MMD verdadeiro (ver README); serve a comparacao
     interna e a continuidade com o paper.
  B) "oficial": formulas do CMMD do Google (verificadas em distance.py): sigma=10, escala 1000, estimador
     enviesado, kernel exp(-gamma*||x-y||^2) com gamma=1/(2 sigma^2), sobre os embeddings projetados do CLIP
     ViT-L/14-336. Se o oficial normaliza L2 NAO foi verificado: calculamos com e sem normalizacao.
Alvo: K amostras de n imagens de NuScenes_car_only/images/train (seeds fixas), para medir a variacao do sorteio.
Somente leitura nas entradas; saidas em cmmd/ (json). Nada e sobrescrito.
"""
import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor, CLIPVisionModelWithProjection

ROOT = Path(__file__).resolve().parent.parent
O = Path("/home/andre/datasets/originals")
TARGET_DIR = O / "NuScenes_car_only" / "images" / "train"
MODEL = "openai/clip-vit-large-patch14-336"
SETS = {  # nome -> pasta com <stem>.png
    "source": ROOT / "conferencia_juiz" / "source",
    "cyclegan": ROOT / "conferencia_juiz" / "cyclegan",
    "sd_0.5": ROOT / "traducoes" / "avaliacao_s0.5" / "images",
    "sd_0.75": ROOT / "traducoes" / "avaliacao_s0.75" / "images",
    "sd_1.0": ROOT / "traducoes" / "avaliacao_s1.0" / "images",
}
TARGET_SEEDS = (2026, 2027, 2028)


def load_paper_module():
    spec = importlib.util.spec_from_file_location("cmmd_paper", ROOT / "cmmd" / "repro" / "cmmd_local_modificado.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@torch.no_grad()
def extract(paths, model, processor, device, bs=10):
    patch, emb = [], []
    for i in range(0, len(paths), bs):
        imgs = [Image.open(p).convert("RGB") for p in paths[i:i + bs]]
        inp = processor(images=imgs, return_tensors="pt").to(device)
        out = model(**inp)
        patch.append(out.last_hidden_state[:, 1:, :].flatten(1).cpu())  # igual ao cmmd.py: [b, 576*1024]
        emb.append(out.image_embeds.double().cpu())                    # projetado: [b, 768]
    return torch.cat(patch, 0), torch.cat(emb, 0)


def mmd_oficial(x, y, normalize):
    if normalize:
        x, y = x / x.norm(dim=1, keepdim=True), y / y.norm(dim=1, keepdim=True)
    gamma = 1 / (2 * 10.0 ** 2)
    k = lambda a, b: torch.exp(-gamma * torch.cdist(a, b) ** 2).mean()
    return float(1000 * (k(x, x) + k(y, y) - 2 * k(x, y)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=250)
    ap.add_argument("--out", type=Path, default=ROOT / "cmmd" / "resultados_piloto.json")
    a = ap.parse_args()
    if a.out.exists():
        raise SystemExit("ERRO: {} ja existe; nao sobrescrevo".format(a.out))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        free, _ = torch.cuda.mem_get_info()
        if free < 4e9:
            raise SystemExit("ERRO: menos de 4 GB livres na GPU (compartilhada).")
    stems = (ROOT / "amostra" / "avaliacao.txt").read_text().split()[: a.n]
    assert len(stems) == a.n
    tlist = sorted(os.listdir(TARGET_DIR))
    targets = {}
    for sd in TARGET_SEEDS:
        sel = np.random.RandomState(sd).choice(tlist, size=a.n, replace=False)
        targets["t_seed{}".format(sd)] = [str(TARGET_DIR / f) for f in sel]
    paths = {k: [str(d / (s + ".png")) for s in stems] for k, d in SETS.items()}
    for k, ps in {**paths, **targets}.items():
        missing = [p for p in ps if not Path(p).exists()]
        assert not missing, "{}: {} arquivos ausentes (ex. {})".format(k, len(missing), missing[:1])

    paper = load_paper_module()
    model = CLIPVisionModelWithProjection.from_pretrained(MODEL).eval().to(device)
    processor = AutoProcessor.from_pretrained(MODEL)
    feats = {}
    t0 = time.time()
    for k, ps in {**paths, **targets}.items():
        feats[k] = extract(ps, model, processor, device)
        print("[feat] {:12s} {} imagens | {:.0f}s".format(k, len(ps), time.time() - t0), flush=True)
    del model
    if device == "cuda":
        torch.cuda.empty_cache()

    def both(x, y):
        return {
            "paper": float(paper.rbf_mmd(feats[x][0], feats[y][0], a.n)),
            "oficial_sem_norm": mmd_oficial(feats[x][1], feats[y][1], False),
            "oficial_L2": mmd_oficial(feats[x][1], feats[y][1], True),
        }

    res = {"n": a.n, "alvo_dir": str(TARGET_DIR), "alvo_seeds": list(TARGET_SEEDS), "modelo": MODEL,
           "stems_arquivo": "amostra/avaliacao.txt", "cmmd_vs_alvo": {}, "cmmd_vs_source": {}}
    for k in SETS:
        res["cmmd_vs_alvo"][k] = {t: both(k, t) for t in targets}
        print("[cmmd] {:10s} vs alvo: {}".format(k, {t: round(v["paper"], 3) for t, v in res["cmmd_vs_alvo"][k].items()}), flush=True)
    for k in SETS:
        if k != "source":
            res["cmmd_vs_source"][k] = both("source", k)
    a.out.write_text(json.dumps(res, indent=1) + "\n")

    print("\n== resumo (media sobre {} amostras do alvo; entre parenteses, min-max) ==".format(len(TARGET_SEEDS)))
    for proto in ("paper", "oficial_sem_norm", "oficial_L2"):
        print("-- protocolo {} --".format(proto))
        base = np.mean([res["cmmd_vs_alvo"]["source"][t][proto] for t in targets])
        for k in SETS:
            v = [res["cmmd_vs_alvo"][k][t][proto] for t in targets]
            print("  CMMD({:9s}, alvo) = {:10.4f} ({:.4f}-{:.4f}) | gap vs source = {:+.4f}".format(
                k, np.mean(v), min(v), max(v), base - np.mean(v)))
    print("\nsalvo em", a.out)


if __name__ == "__main__":
    sys.exit(main())
