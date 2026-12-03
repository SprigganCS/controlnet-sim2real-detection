"""Calcula o proxy de alucinacao (deteccoes novas) e gera folhas de contato para classificacao manual. CPU.

Saidas (novas) em out/deteccoes_novas/: resultados.json, folha_<tradutor>_<k>.png, sorteio_<tradutor>.csv
(o CSV tem a coluna 'classificacao' vazia: quem classifica e o Andre; nada e concluido aqui).
"""
import json
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
from deteccoes_novas import load_run, paired, per_image, summarize  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "out" / "deteccoes_novas"
EXP = Path("/home/andre/exp_sobrevivencia/out")
CG250 = ROOT / "out" / "cyclegan_conferencia"
SD = {s: ROOT / "out" / "sd_aval_s{}".format(s) for s in ("0.5", "0.75", "1.0")}
IMG = {  # onde estao as imagens de cada tradutor (250 da avaliacao)
    "source": ROOT / "conferencia_juiz" / "source",
    "cyclegan": ROOT / "conferencia_juiz" / "cyclegan",
    "sd_1.0": ROOT / "traducoes" / "avaliacao_s1.0" / "images",
}
CENARIOS = ("dolphins2cityscapes", "dolphins2nuscenes", "sim10k2cityscapes", "sim10k2nuscenes")
SEED = 2026


def checa_fonte_igual():
    """As deteccoes de x_s devem ser identicas entre as rodadas (mesma fonte, mesmo juiz)."""
    ref = json.load(open(CG250 / "detections_source.json"))["images"]
    for s, d in SD.items():
        o = json.load(open(d / "detections_source.json"))["images"]
        assert o.keys() == ref.keys() and all(o[k] == ref[k] for k in ref), "fonte difere em SD " + s
    print("[ok] deteccoes da fonte identicas em CycleGAN e SD (3 escalas): {} imagens".format(len(ref)))


def folha(nome, run_dir, trans_dir, found, k_max=30, per_sheet=15):
    rng = random.Random(SEED)
    pick = found if len(found) <= k_max else rng.sample(found, k_max)
    rows = []
    cols, item_w = 3, 360
    sheets = [pick[i:i + per_sheet] for i in range(0, len(pick), per_sheet)]
    idn = 0
    for si, grupo in enumerate(sheets):
        nrow = (len(grupo) + cols - 1) // cols
        item_h = 203 + 140 + 18
        sheet = Image.new("RGB", (cols * item_w, nrow * item_h), "white")
        dr = ImageDraw.Draw(sheet)
        for j, f in enumerate(grupo):
            idn += 1
            x, y = (j % cols) * item_w, (j // cols) * item_h
            t = Image.open(trans_dir / (f["stem"] + ".png")).convert("RGB")
            s = Image.open(IMG["source"] / (f["stem"] + ".png")).convert("RGB")
            b = f["bbox_norm"]
            full = t.resize((item_w - 4, 203), Image.LANCZOS)
            ImageDraw.Draw(full).rectangle([b[0] * full.width, b[1] * full.height, b[2] * full.width, b[3] * full.height],
                                           outline=(255, 0, 0), width=2)
            sheet.paste(full, (x + 2, y + 16))

            def recorte(im):
                w, h = im.size
                cx, cy, bw, bh = (b[0] + b[2]) / 2 * w, (b[1] + b[3]) / 2 * h, (b[2] - b[0]) * w, (b[3] - b[1]) * h
                half = max(bw, bh) * 0.9 + 12
                box = [int(max(0, cx - half)), int(max(0, cy - half)), int(min(w, cx + half)), int(min(h, cy + half))]
                c = im.crop(box)
                c.thumbnail((item_w // 2 - 4, 140))
                return c

            sheet.paste(recorte(t), (x + 2, y + 16 + 203 + 2))
            sheet.paste(recorte(s), (x + item_w // 2 + 2, y + 16 + 203 + 2))
            dr.text((x + 3, y + 2), "#{:02d} {} conf {:.2f} {} {}".format(idn, f["stem"], f["conf"], f["coco_name"], f["faixa"]), fill=(0, 0, 160))
            dr.text((x + 3, y + 16 + 203 + 126), "esq: traduzida | dir: original (mesma caixa)", fill=(90, 90, 90))
            rows.append({"id": idn, "folha": si + 1, "stem": f["stem"], "conf": round(f["conf"], 3), "classe": f["coco_name"],
                         "faixa": f["faixa"], "bbox_norm": [round(v, 4) for v in f["bbox_norm"]], "classificacao": ""})
        p = OUT / "folha_{}_{}.png".format(nome, si + 1)
        assert not p.exists(), "nao sobrescrevo " + str(p)
        sheet.save(p)
    import csv
    with open(OUT / "sorteio_{}.csv".format(nome), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("[folha] {}: {} deteccoes sorteadas (de {} novas), {} folha(s)".format(nome, len(pick), len(found), len(sheets)))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / "resultados.json").exists():
        raise SystemExit("ERRO: resultados.json ja existe; nao sobrescrevo")
    checa_fonte_igual()
    runs = {"cyclegan": CG250, **{"sd_" + s: d for s, d in SD.items()}}
    variantes = {"thr0.25": (0.25, None), "thr0.5": (0.5, None), "thr0.25_fonte0.1_estrita": (0.25, 0.1)}
    mats, res = {}, {"amostra_250": {}, "pareado_SD_menos_CycleGAN": {}, "cenarios_completos_cyclegan": {}}
    for v, (thr, fl) in variantes.items():
        for nome, d in runs.items():
            stems, m = per_image(d, thr, fl)
            mats[(v, nome)] = (stems, m)
            res["amostra_250"].setdefault(v, {})[nome] = summarize(m)
        for nome in runs:
            if nome != "cyclegan":
                assert mats[(v, nome)][0] == mats[(v, "cyclegan")][0]
                res["pareado_SD_menos_CycleGAN"].setdefault(v, {})[nome] = paired(mats[(v, nome)][1], mats[(v, "cyclegan")][1])
    for c in CENARIOS:
        for v in ("thr0.25", "thr0.5"):
            thr = variantes[v][0]
            stems, m = per_image(EXP / c, thr)
            res["cenarios_completos_cyclegan"].setdefault(c, {})[v] = summarize(m, B=1000)
            print("[cenario] {:20s} {} {} imagens".format(c, v, len(stems)), flush=True)
    (OUT / "resultados.json").write_text(json.dumps(res, indent=1) + "\n")

    for nome, d, tdir in (("cyclegan", CG250, IMG["cyclegan"]), ("sd_1.0", SD["1.0"], IMG["sd_1.0"])):
        _, _, found = per_image(d, 0.25, collect=True)
        folha(nome, d, tdir, found)

    print("\n== amostra de 250 imagens (thr 0.25): media de deteccoes novas por imagem [IC95 bootstrap] | fracao com >=1 ==")
    for nome in runs:
        r = res["amostra_250"]["thr0.25"][nome]["total"]
        print("  {:10s} {:.3f} [{:.3f}, {:.3f}] | {:.3f} [{:.3f}, {:.3f}] | total {}".format(
            nome, r["media_por_imagem"], *r["media_ic95"], r["frac_imagens_com_>=1"], *r["frac_ic95"], r["n_deteccoes_novas"]))
    print("salvo em", OUT)


if __name__ == "__main__":
    main()
