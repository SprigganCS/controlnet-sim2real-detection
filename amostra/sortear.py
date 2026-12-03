"""Sorteio da amostra do piloto (DOLPHINS -> nuScenes) e linha de base do CycleGAN.

Universo: stems com pelo menos 1 GT em per_gt.csv de exp_sobrevivencia/out/dolphins2nuscenes
(colecao dolphins3_vehicle). Uma permutacao com seed fixa define a ordem; calibracao = 20
primeiros, avaliacao = os 250 seguintes (os 100 primeiros da avaliacao formam o plano B).
Saidas: calibracao.txt, avaliacao.txt, amostra_meta.json, baseline_cyclegan.json (esta pasta).
Somente leitura sobre exp_sobrevivencia. Sem GPU.
"""
import csv
import hashlib
import json
import math
import random
from collections import defaultdict
from pathlib import Path

import numpy as np

SEED = 2026
N_CAL, N_EVAL = 20, 250
PER_GT = Path("/home/andre/exp_sobrevivencia/out/dolphins2nuscenes/per_gt.csv")
OUT = Path(__file__).resolve().parent


def wilson(k, n, z=1.96):
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [c - h, c + h]


def rates(rows):
    """Definicao do exp_sobrevivencia: survival = survived / matched_source;
    resurrection = resurrected / (GTs nao reconhecidos no source)."""
    n = len(rows)
    ms = sum(r["matched_source"] == "True" for r in rows)
    sv = sum(r["fate"] == "survived" for r in rows)
    rs = sum(r["fate"] == "resurrected" for r in rows)
    return {
        "N_gt": n, "N_matched_source": ms, "N_survived": sv, "N_resurrected": rs,
        "survival": sv / ms if ms else None, "survival_ci95_wilson": wilson(sv, ms),
        "resurrection": rs / (n - ms) if n - ms else None,
    }


def main():
    by_stem = defaultdict(list)
    with open(PER_GT, newline="") as f:  # stem lido como texto (zeros a esquerda)
        for r in csv.DictReader(f):
            by_stem[r["stem"]].append(r)
    universe = sorted(by_stem)

    order = universe[:]
    random.Random(SEED).shuffle(order)
    cal, ev = order[:N_CAL], order[N_CAL:N_CAL + N_EVAL]
    assert not set(cal) & set(ev) and len(set(ev)) == N_EVAL
    (OUT / "calibracao.txt").write_text("\n".join(sorted(cal)) + "\n")
    (OUT / "avaliacao.txt").write_text("\n".join(ev) + "\n")  # ordem do sorteio: [:100] = plano B

    meta = {
        "seed": SEED, "metodo": "random.Random(seed).shuffle(sorted(universo))",
        "universo_n": len(universe), "universo_fonte": str(PER_GT),
        "per_gt_sha256": hashlib.sha256(PER_GT.read_bytes()).hexdigest(),
        "n_calibracao": N_CAL, "n_avaliacao": N_EVAL, "colecao": "dolphins3_vehicle",
    }
    (OUT / "amostra_meta.json").write_text(json.dumps(meta, indent=1) + "\n")

    def block(stems):
        rows = [r for s in stems for r in by_stem[s]]
        out = rates(rows)
        out["n_imagens"] = len(stems)
        out["por_faixa"] = {b: rates([r for r in rows if r["area_bin"] == b])
                            for b in ("small", "medium", "large")}
        # bootstrap por imagem (GTs da mesma imagem nao sao independentes)
        rng = np.random.RandomState(SEED)
        per_img = np.array([[sum(r["matched_source"] == "True" for r in by_stem[s]),
                             sum(r["fate"] == "survived" for r in by_stem[s])] for s in stems])
        boots = []
        for _ in range(2000):
            idx = rng.randint(0, len(stems), len(stems))
            ms, sv = per_img[idx].sum(axis=0)
            if ms:
                boots.append(sv / ms)
        out["survival_ci95_bootstrap_imagem"] = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
        return out

    res = {
        "fonte": str(PER_GT),
        "universo_inteiro (checagem do filtro; deve bater com results.json)": block(universe),
        "avaliacao_250": block(ev),
        "avaliacao_100_planoB": block(ev[:100]),
        "calibracao_20": block(cal),
    }
    (OUT / "baseline_cyclegan.json").write_text(json.dumps(res, indent=1) + "\n")

    for k, v in res.items():
        if not isinstance(v, dict):
            continue
        ci = v["survival_ci95_wilson"]; bb = v["survival_ci95_bootstrap_imagem"]
        print("{:70s} img={:5d} GT={:5d} verif={:5d} surv={:.4f} W[{:.3f},{:.3f}] B[{:.3f},{:.3f}] resur={:.4f}".format(
            k[:70], v["n_imagens"], v["N_gt"], v["N_matched_source"], v["survival"], ci[0], ci[1], bb[0], bb[1], v["resurrection"]))


if __name__ == "__main__":
    main()
