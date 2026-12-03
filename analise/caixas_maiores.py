"""Folha de contato: as 30 maiores caixas de classe 0 de dolphins3_vehicle (treino) e NuScenes_car_only (treino).
Somente leitura nas entradas. Saidas novas em out/caixas_maiores/: folha_<conjunto>.png e caixas_maiores.csv.
Ranking pela area normalizada w*h do proprio rotulo (como esta no arquivo; caixas do nuScenes podem passar da
borda da imagem: marcadas em 'fora_da_imagem'; o recorte e cortado na borda).
"""
import csv
from pathlib import Path

from PIL import Image, ImageDraw

O = Path("/home/andre/datasets/originals")
OUT = Path(__file__).resolve().parent.parent / "out" / "caixas_maiores"
SETS = {
    "dolphins3_vehicle": (O / "dolphins3_vehicle" / "labels" / "train", O / "dolphins3_vehicle" / "images" / "train", ".png"),
    "NuScenes_car_only": (O / "NuScenes_car_only" / "labels" / "train", O / "NuScenes_car_only" / "images" / "train", ".jpg"),
}
K, COLS, CELL = 30, 6, (300, 210)


def maiores(lbl_dir):
    best = []
    for p in lbl_dir.glob("*.txt"):
        for line in p.read_text().splitlines():
            f = line.split()
            if len(f) >= 5 and f[0] == "0":
                cx, cy, w, h = map(float, f[1:5])
                best.append((w * h, p.stem, cx, cy, w, h))
    best.sort(reverse=True)
    return best[:K], len(best)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for nome, (ld, idr, ext) in SETS.items():
        top, total = maiores(ld)
        sheet = Image.new("RGB", (COLS * CELL[0], ((K + COLS - 1) // COLS) * (CELL[1] + 16)), "white")
        dr = ImageDraw.Draw(sheet)
        for i, (area, stem, cx, cy, w, h) in enumerate(top):
            ip = idr / (stem + ext)
            im = Image.open(ip).convert("RGB")
            W, H = im.size
            x1, y1, x2, y2 = (cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H
            fora = x1 < 0 or y1 < 0 or x2 > W or y2 > H
            mx, my = 0.08 * (x2 - x1), 0.08 * (y2 - y1)
            crop = im.crop((int(max(0, x1 - mx)), int(max(0, y1 - my)), int(min(W, x2 + mx)), int(min(H, y2 + my))))
            crop.thumbnail((CELL[0] - 4, CELL[1] - 4))
            x0, y0 = (i % COLS) * CELL[0], (i // COLS) * (CELL[1] + 16)
            sheet.paste(crop, (x0 + 2, y0 + 16))
            dr.text((x0 + 3, y0 + 2), "#{} {} A={:.3f}{}".format(i + 1, stem, area, " (fora)" if fora else ""), fill=(0, 0, 160))
            rows.append({"conjunto": nome, "rank": i + 1, "imagem": str(ip), "rotulo": str(ld / (stem + ".txt")),
                         "area_norm": round(area, 4), "bbox_xywh_norm": [round(v, 4) for v in (cx, cy, w, h)],
                         "tamanho_px": "%dx%d" % (round(w * W), round(h * H)), "imagem_wh": "%dx%d" % (W, H), "fora_da_imagem": fora})
        p = OUT / ("folha_%s.png" % nome)
        assert not p.exists(), "nao sobrescrevo " + str(p)
        sheet.save(p)
        print("{}: {} caixas de classe 0 lidas; folha {}".format(nome, total, p))
    with open(OUT / "caixas_maiores.csv", "x", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        if r["rank"] <= 3:
            print(r["conjunto"], r["rank"], r["tamanho_px"], "A=%s" % r["area_norm"], "fora" if r["fora_da_imagem"] else "", r["imagem"])
    print("fora da imagem:", {n: sum(r["fora_da_imagem"] for r in rows if r["conjunto"] == n) for n in SETS})


if __name__ == "__main__":
    main()
