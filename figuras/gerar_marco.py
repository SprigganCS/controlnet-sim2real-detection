"""Gera a tabela do piloto (linhas LaTeX) e os paineis da figura qualitativa do Marco, a partir dos arquivos
de resultado (nenhum numero digitado a mao). CPU. Saidas em ~/workspace_uda/marco_projeto_overleaf/{tab,figs/qual}.

Figura: 3 imagens sorteadas (seed 2026) entre as 250 da avaliacao com >= 2 GTs verificados no source.
Faixa vertical recortada y in [0.30, 0.80] (ceu e capo removidos; declarado na legenda).
Cores: source -> GT verificado (ciano), nao verificado (cinza); traduzidas -> GT verificado que sobreviveu
(verde) ou morreu (vermelho); deteccoes novas (proxy de alucinacao, conf >= 0.25) em amarelo.
"""
import csv
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
MARCO = Path("/home/andre/workspace_uda/marco_projeto_overleaf")
sys.path.insert(0, str(ROOT / "analise"))
from deteccoes_novas import load_run, novas  # noqa: E402

RUNS = {"cyclegan": ROOT / "out" / "cyclegan_conferencia",
        "sd_0.5": ROOT / "out" / "sd_aval_s0.5", "sd_0.75": ROOT / "out" / "sd_aval_s0.75", "sd_1.0": ROOT / "out" / "sd_aval_s1.0"}
IMGS = {"source": ROOT / "conferencia_juiz" / "source", "cyclegan": ROOT / "conferencia_juiz" / "cyclegan",
        "sd_1.0": ROOT / "traducoes" / "avaliacao_s1.0" / "images"}
NOVAS = json.load(open(ROOT / "out" / "deteccoes_novas" / "resultados.json"))["amostra_250"]["thr0.25"]
CMMD = json.load(open(ROOT / "cmmd" / "resultados_piloto.json"))["cmmd_vs_alvo"]
SEED, BAND = 2026, (0.30, 0.80)


def cmmd(k):
    v = [x["oficial_L2"] for x in CMMD[k].values()]
    return sum(v) / len(v), max(v) - min(v)


def tabela():
    linhas, fontes, spreads = [], {}, []
    m, s = cmmd("source")
    spreads.append(s)
    linhas.append(r"No translation ($x_s$) & -- & -- & -- & -- & -- & -- & %.2f \\" % m)
    nomes = {"cyclegan": "CycleGAN (prior)", "sd_0.5": r"Ours, $s=0.5$", "sd_0.75": r"Ours, $s=0.75$", "sd_1.0": r"Ours, $s=1.0$"}
    for k, d in RUNS.items():
        r = json.load(open(d / "results.json"))["main"]
        sv, ci = r["rates"]["survival_rate"], r["ci95_wilson"]["survival_rate"]
        st = {b: r["strata_by_area"][b]["rates"]["survival_rate"] for b in ("small", "medium", "large")}
        nv = NOVAS[k]["total"]
        cm, s = cmmd(k)
        spreads.append(s)
        linhas.append(r"%s & %.3f {\scriptsize[%.3f, %.3f]} & %.3f & %.3f & %.3f & %.3f & %.2f {\scriptsize[%.2f, %.2f]} & %.2f \\" % (
            nomes[k], sv, ci[0], ci[1], st["small"], st["medium"], st["large"], r["rates"]["resurrection_rate"],
            nv["media_por_imagem"], nv["media_ic95"][0], nv["media_ic95"][1], cm))
        fontes[k] = {"survival": str(d / "results.json"), "novel": "out/deteccoes_novas/resultados.json",
                     "cmmd": "cmmd/resultados_piloto.json (oficial_L2, media de 3 amostras do alvo)",
                     "n_matched_source": r["counts"]["N_matched_source"], "N_survived": r["counts"]["N_survived"]}
    out = MARCO / "tab" / "pilot_rows.tex"
    out.write_text("% GERADO por piloto_controlnet/figuras/gerar_marco.py; nao editar a mao.\n" + "\n".join(linhas) + "\n")
    (ROOT / "figuras" / "fontes_tabela.json").write_text(json.dumps({"fontes": fontes, "cmmd_max_spread_entre_alvos": max(spreads)}, indent=1) + "\n")
    print(open(out).read())
    print("maior faixa do CMMD entre as 3 amostras do alvo: %.3f" % max(spreads))


def gts_por_stem(run):
    g = defaultdict(list)
    with open(run / "per_gt.csv", newline="") as f:
        for r in csv.DictReader(f):
            g[r["stem"]].append(r)
    return g


def painel(img_path, boxes, out_path, width=1000):
    im = Image.open(img_path).convert("RGB")
    W, H = im.size
    top, bot = int(BAND[0] * H), int(BAND[1] * H)
    im = im.crop((0, top, W, bot))
    sc = width / W
    im = im.resize((width, int(im.height * sc)), Image.LANCZOS)
    dr = ImageDraw.Draw(im)
    for (x1, y1, x2, y2), cor in boxes:
        dr.rectangle([x1 * W * sc, (y1 * H - top) * sc, x2 * W * sc, (y2 * H - top) * sc], outline=cor, width=3)
    im.save(out_path, quality=92)


def figura():
    g_cg, g_sd = gts_por_stem(RUNS["cyclegan"]), gts_por_stem(RUNS["sd_1.0"])
    elegiveis = sorted(s for s, rows in g_sd.items() if sum(r["matched_source"] == "True" for r in rows) >= 2)
    pick = random.Random(SEED).sample(elegiveis, 3)
    novos = {}
    for k in ("cyclegan", "sd_1.0"):
        gts, ds, dt, _ = load_run(RUNS[k])
        novos[k] = {s: [d["bbox_norm"] for d in novas(dt[s], gts[s], ds[s], 0.25)] for s in pick}
    box = lambda r: [float(r["gt_x1"]), float(r["gt_y1"]), float(r["gt_x2"]), float(r["gt_y2"])]
    CIANO, CINZA, VERDE, VERM, AMAR = (0, 220, 255), (150, 150, 150), (0, 230, 0), (255, 40, 40), (255, 230, 0)
    resumo = []
    for s in pick:
        painel(IMGS["source"] / (s + ".png"),
               [(box(r), CIANO if r["matched_source"] == "True" else CINZA) for r in g_sd[s]],
               MARCO / "figs" / "qual" / (s + "_src.jpg"))
        for k, g in (("cyclegan", g_cg), ("sd_1.0", g_sd)):
            bx = [(box(r), VERDE if r["fate"] == "survived" else VERM) for r in g[s] if r["matched_source"] == "True"]
            bx += [(b, AMAR) for b in novos[k][s]]
            painel(IMGS[k] / (s + ".png"), bx, MARCO / "figs" / "qual" / ("%s_%s.jpg" % (s, "cg" if k == "cyclegan" else "sd")))
            v = [r for r in g[s] if r["matched_source"] == "True"]
            resumo.append("%s %-8s verificados %d, sobreviveram %d, morreram %d, novas %d" % (
                s, k, len(v), sum(r["fate"] == "survived" for r in v), sum(r["fate"] == "died" for r in v), len(novos[k][s])))
    print("sorteadas (seed %d, de %d elegiveis): %s" % (SEED, len(elegiveis), pick))
    print("\n".join(resumo))
    (ROOT / "figuras" / "figura_qualitativa_sorteio.txt").write_text(
        "seed %d; elegiveis (>=2 GTs verificados no source): %d; sorteadas: %s\n%s\n" % (SEED, len(elegiveis), " ".join(pick), "\n".join(resumo)))


if __name__ == "__main__":
    tabela()
    figura()
