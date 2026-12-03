"""Casos sinteticos montados a mao para analise/deteccoes_novas.py (CPU). Sai com erro se algo falhar."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from deteccoes_novas import iou, novas, faixa, summarize, paired

D = lambda box, conf=0.9, cls=2: {"bbox_norm": box, "conf": conf, "coco_class": cls, "coco_name": "car"}
GT = [[0.0, 0.0, 1.0, 1.0]]                      # um GT: caixa unitaria (area 1)
ok = True


def check(nome, got, esperado):
    global ok
    bom = got == esperado
    ok &= bom
    print("{} {:62s} -> {} (esperado {})".format("OK  " if bom else "FALHA", nome, got, esperado))


# IoU base
check("iou identicas", iou([0, 0, 1, 1], [0, 0, 1, 1]), 1.0)
check("iou exatamente 0.5 ([0,0,1,1] x [0,0,1,0.5])", iou([0, 0, 1, 1], [0, 0, 1, 0.5]), 0.5)
check("iou disjuntas", iou([0, 0, 1, 1], [2, 2, 3, 3]), 0.0)

# 1) coincide com um GT (IoU 0.8) e nada na fonte -> NAO e nova
check("1 coincide com GT (IoU 0.8), sem deteccao na fonte", len(novas([D([0, 0, 1, 0.8])], GT, [], 0.25)), 0)
# 2) coincide com deteccao da fonte, longe de qualquer GT -> NAO e nova
check("2 coincide com deteccao de x_s sem GT", len(novas([D([5, 5, 6, 6])], GT, [D([5, 5, 6, 5.9])], 0.25)), 0)
# 3) realmente nova: longe de GT e de x_s -> E nova
check("3 realmente nova", len(novas([D([5, 5, 6, 6])], GT, [D([9, 9, 10, 10])], 0.25)), 1)
# 4) IoU exatamente 0.5 com GT -> casa (a regra e IoU < 0.5 para ser nova) -> NAO e nova
check("4 IoU exatamente 0.5 com GT", len(novas([D([0, 0, 1, 0.5])], GT, [], 0.25)), 0)
check("4b IoU exatamente 0.5 com deteccao de x_s", len(novas([D([5, 5, 6, 5.5])], GT, [D([5, 5, 6, 6])], 0.25)), 0)
# 4c) IoU 0.49 -> e nova
check("4c IoU 0.49 com GT (caixa [0,0,1,0.49])", len(novas([D([0, 0, 1, 0.49])], GT, [], 0.25)), 1)
# 5) confianca: abaixo do limiar e ignorada; no limiar entra
check("5 conf 0.2 < thr 0.25 ignorada", len(novas([D([5, 5, 6, 6], conf=0.2)], GT, [], 0.25)), 0)
check("5b conf 0.25 == thr entra", len(novas([D([5, 5, 6, 6], conf=0.25)], GT, [], 0.25)), 1)
check("5c conf 0.3 com thr 0.5 ignorada (sensibilidade)", len(novas([D([5, 5, 6, 6], conf=0.3)], GT, [], 0.5)), 0)
# 6) classe fora de car/truck/bus ignorada
check("6 classe 0 (person) ignorada", len(novas([D([5, 5, 6, 6], cls=0)], GT, [], 0.25)), 0)
# 7) variante estrita: deteccao fraca (0.15) na fonte cobre a deteccao em x'_s
fraca = [D([5, 5, 6, 6], conf=0.15)]
check("7 padrao: fonte fraca (0.15<0.25) NAO cobre -> nova", len(novas([D([5, 5, 6, 6])], GT, fraca, 0.25)), 1)
check("7b estrita (src_floor 0.1): fonte fraca cobre -> nao nova", len(novas([D([5, 5, 6, 6])], GT, fraca, 0.25, src_floor=0.1)), 0)
# 8) varias deteccoes em uma imagem
mix = [D([0, 0, 1, 0.8]), D([5, 5, 6, 6]), D([7, 7, 8, 8]), D([5, 5, 6, 6], conf=0.1)]
check("8 mistura: GT, nova, nova, fraca -> 2 novas", len(novas(mix, GT, [], 0.25)), 2)

# faixas COCO (pixels do original 1000x1000): 31x31 small, 32x32 medium, 95x95 medium, 96x96 large
sz = (1000, 1000)
for lado, esp in ((31, "small"), (32, "medium"), (95, "medium"), (96, "large")):
    check("faixa {}x{} px".format(lado, lado), faixa(D([0, 0, lado / 1000, lado / 1000]), sz), esp)

# invariancia do IoU a reescala anisotropica (SD 1024x576 vs original 1920x1080 em coordenadas normalizadas)
a, b = [0.1, 0.2, 0.5, 0.6], [0.3, 0.3, 0.7, 0.9]
esc = lambda c, sx, sy: [c[0] * sx, c[1] * sy, c[2] * sx, c[3] * sy]
check("iou invariante a reescala por eixo", abs(iou(a, b) - iou(esc(a, 1920, 1080), esc(b, 1920, 1080))) < 1e-12, True)
check("iou invariante a escalas diferentes por eixo", abs(iou(a, b) - iou(esc(a, 3, 7), esc(b, 3, 7))) < 1e-12, True)

# agregados: 4 imagens com [total, small, medium, large]
m = np.array([[0, 0, 0, 0], [2, 1, 1, 0], [1, 0, 0, 1], [1, 1, 0, 0]])
s = summarize(m, B=200)
check("agregado media por imagem (total) = 1.0", s["total"]["media_por_imagem"], 1.0)
check("agregado fracao com >=1 = 0.75", s["total"]["frac_imagens_com_>=1"], 0.75)
check("agregado small: media 0.5, fracao 0.5", (s["small"]["media_por_imagem"], s["small"]["frac_imagens_com_>=1"]), (0.5, 0.5))
p = paired(m, np.array([[0, 0, 0, 0], [1, 0, 1, 0], [1, 0, 0, 1], [0, 0, 0, 0]]), B=200)
check("pareado: dif media total = (0+1+0+1)/4 = 0.5", p["total"]["dif_media_por_imagem"], 0.5)
print("\nTODOS OS TESTES PASSARAM" if ok else "\nHA FALHAS")
sys.exit(0 if ok else 1)
