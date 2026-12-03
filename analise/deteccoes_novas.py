"""Proxy de alucinacao: "deteccoes novas" do juiz em x'_s (imagem traduzida). Somente CPU.

Definicao: uma deteccao do juiz em x'_s e NOVA se IoU < 0.5 com TODAS as caixas GT da imagem E
IoU < 0.5 com TODAS as deteccoes do juiz em x_s (mesma imagem sem traducao). Classes car/truck/bus,
confianca >= thr (protocolo do paper: 0.25; sensibilidade: 0.5). Coordenadas normalizadas: o IoU de caixas
alinhadas aos eixos nao muda ao reescalar cada eixo, entao source (1920x1080) e SD (1024x576) sao comparaveis.
Variante estrita (extra): as deteccoes de x_s entram com confianca >= src_floor (0.1) mesmo abaixo de thr.
Unidade de analise: a imagem. IC por bootstrap por imagem; diferenca entre tradutores pareada por imagem.
Faixa de tamanho da deteccao: area em pixels no tamanho do ORIGINAL (COCO: <32^2, <96^2, >=96^2).
NAO existe no exp_sobrevivencia; este arquivo e novo e nao altera aquela pasta.
"""
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

CLASSES = {2, 5, 7}  # car, bus, truck (COCO)
BINS = ("small", "medium", "large")


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def novas(dets_t, gts, dets_s, thr, src_floor=None, iou_thr=0.5):
    """Deteccoes novas de uma imagem. dets_*: dicts com bbox_norm, conf, coco_class; gts: [x1,y1,x2,y2]."""
    floor = thr if src_floor is None else src_floor
    ref = [d["bbox_norm"] for d in dets_s if d["coco_class"] in CLASSES and d["conf"] >= floor]
    out = []
    for d in dets_t:
        if d["coco_class"] not in CLASSES or d["conf"] < thr:
            continue
        b = d["bbox_norm"]
        if any(iou(b, g) >= iou_thr for g in gts):   # IoU < 0.5 com todos  <=>  nenhum com IoU >= 0.5
            continue
        if any(iou(b, s) >= iou_thr for s in ref):
            continue
        out.append(d)
    return out


def faixa(d, size):
    x1, y1, x2, y2 = d["bbox_norm"]
    area = (x2 - x1) * size[0] * (y2 - y1) * size[1]
    return "small" if area < 32 ** 2 else ("medium" if area < 96 ** 2 else "large")


def load_run(run_dir):
    """(gts_por_stem, dets_source, dets_translated, sizes_source) de uma pasta de saida do juiz."""
    run_dir = Path(run_dir)
    gts = defaultdict(list)
    with open(run_dir / "per_gt.csv", newline="") as f:     # stem como texto (zeros a esquerda)
        for r in csv.DictReader(f):
            gts[r["stem"]].append([float(r["gt_x1"]), float(r["gt_y1"]), float(r["gt_x2"]), float(r["gt_y2"])])
    ds = json.load(open(run_dir / "detections_source.json"))
    dt = json.load(open(run_dir / "detections_translated.json"))
    return gts, ds["images"], dt["images"], ds["image_sizes"]


def per_image(run_dir, thr, src_floor=None, collect=False):
    """Matriz [n_imagens, 4] (total, small, medium, large) e lista de stems; opcionalmente as deteccoes novas."""
    gts, ds, dt, sizes = load_run(run_dir)
    stems = sorted(set(ds) & set(dt) & set(gts))
    mat = np.zeros((len(stems), 4), dtype=int)
    found = []
    for i, s in enumerate(stems):
        for d in novas(dt[s], gts[s], ds[s], thr, src_floor):
            mat[i, 0] += 1
            b = faixa(d, sizes[s])
            mat[i, 1 + BINS.index(b)] += 1
            if collect:
                found.append({"stem": s, "bbox_norm": d["bbox_norm"], "conf": d["conf"],
                              "coco_name": d["coco_name"], "faixa": b})
    return (stems, mat, found) if collect else (stems, mat)


def boot_ci(mat, col, fn, B=2000, seed=2026):
    rng = np.random.RandomState(seed)
    n = mat.shape[0]
    vals = np.empty(B)
    for b in range(B):
        vals[b] = fn(mat[rng.randint(0, n, n), col])
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def summarize(mat, B=2000):
    out = {"n_imagens": int(mat.shape[0])}
    for j, name in enumerate(("total",) + BINS):
        out[name] = {
            "media_por_imagem": float(mat[:, j].mean()),
            "media_ic95": boot_ci(mat, j, np.mean, B),
            "frac_imagens_com_>=1": float((mat[:, j] > 0).mean()),
            "frac_ic95": boot_ci(mat, j, lambda x: (x > 0).mean(), B),
            "n_deteccoes_novas": int(mat[:, j].sum()),
        }
    return out


def paired(mat_a, mat_b, B=5000, seed=2026):
    """Diferenca a - b pareada por imagem (mesmas imagens, mesma ordem)."""
    assert mat_a.shape == mat_b.shape
    n = mat_a.shape[0]
    rng = np.random.RandomState(seed)
    out = {}
    for j, name in enumerate(("total",) + BINS):
        d, h = mat_a[:, j] - mat_b[:, j], (mat_a[:, j] > 0).astype(int) - (mat_b[:, j] > 0).astype(int)
        bd, bh = np.empty(B), np.empty(B)
        for b in range(B):
            idx = rng.randint(0, n, n)
            bd[b], bh[b] = d[idx].mean(), h[idx].mean()
        out[name] = {"dif_media_por_imagem": float(d.mean()), "ic95": [float(np.percentile(bd, 2.5)), float(np.percentile(bd, 97.5))],
                     "dif_frac_com_>=1": float(h.mean()), "frac_ic95": [float(np.percentile(bh, 2.5)), float(np.percentile(bh, 97.5))]}
    return out
