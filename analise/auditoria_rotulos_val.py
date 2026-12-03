"""Auditoria em CPU dos rotulos de validacao do NuScenes_car_only.

Usa o mesmo criterio de piloto_controlnet/analise/caixas_maiores.py
(x1 < 0 or y1 < 0 or x2 > W or y2 > H e w > 1 or h > 1), sem modificar entradas
e salvando exclusivamente em piloto_controlnet/out/auditoria_rotulos/val_nuscenes_car_only.json.
"""

import json
from collections import Counter
from pathlib import Path
from PIL import Image

LBL_DIR = Path("/home/andre/datasets/originals/NuScenes_car_only/labels/val")
IMG_DIR = Path("/home/andre/datasets/originals/NuScenes_car_only/images/val")
OUT_PATH = (
    Path(__file__).resolve().parent.parent
    / "out"
    / "auditoria_rotulos"
    / "val_nuscenes_car_only.json"
)


def percentile_nearest(sorted_vals, q):
    idx = int(round((len(sorted_vals) - 1) * q))
    return sorted_vals[idx]


def main():
    assert not OUT_PATH.exists(), f"Nao sobrescrevo arquivo existente: {OUT_PATH}"

    img_files = sorted(IMG_DIR.glob("*.jpg"))
    txt_files = sorted(LBL_DIR.glob("*.txt"))

    image_sizes = Counter()
    size_by_stem = {}
    for ip in img_files:
        with Image.open(ip) as im:
            w_im, h_im = im.size
        image_sizes[f"{w_im}x{h_im}"] += 1
        size_by_stem[ip.stem] = (w_im, h_im)

    n_empty = 0
    total_c0 = 0
    total_other = 0
    fora_px = 0
    fora_norm = 0
    files_with_fora = 0
    gt1_wh = 0
    gt1_w = 0
    gt1_h = 0
    files_with_gt1 = 0
    center_out = 0
    files_invalid_verify = 0
    areas = []
    top5 = []

    for lp in txt_files:
        lines = [ln.strip() for ln in lp.read_text().splitlines() if ln.strip()]
        if not lines:
            n_empty += 1
            continue

        W, H = size_by_stem[lp.stem]
        has_fora = False
        has_gt1 = False
        has_invalid_verify = False

        for ln in lines:
            parts = ln.split()
            if len(parts) < 5:
                continue
            if parts[0] != "0":
                total_other += 1
                if float(parts[0]) < 0:
                    has_invalid_verify = True
                continue

            cx, cy, w, h = map(float, parts[1:5])
            total_c0 += 1

            x1n, y1n, x2n, y2n = cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0
            x1, y1, x2, y2 = x1n * W, y1n * H, x2n * W, y2n * H

            if x1n < 0 or y1n < 0 or x2n > 1 or y2n > 1:
                fora_norm += 1
            if x1 < 0 or y1 < 0 or x2 > W or y2 > H:
                fora_px += 1
                has_fora = True

            if w > 1:
                gt1_w += 1
            if h > 1:
                gt1_h += 1
            if w > 1 or h > 1:
                gt1_wh += 1
                has_gt1 = True

            if cx < 0 or cy < 0 or cx > 1 or cy > 1:
                center_out += 1

            if min(cx, cy, w, h) < 0 or max(cx, cy, w, h) > 1:
                has_invalid_verify = True

            area = w * h
            areas.append(area)
            if len(top5) < 5 or area > top5[-1]["area_norm"]:
                top5.append(
                    {
                        "area_norm": round(area, 4),
                        "stem": lp.stem,
                        "cx": round(cx, 4),
                        "cy": round(cy, 4),
                        "w": round(w, 4),
                        "h": round(h, 4),
                        "tamanho_px": f"{round(w * W)}x{round(h * H)}",
                    }
                )
                top5.sort(key=lambda r: r["area_norm"], reverse=True)
                top5 = top5[:5]

        if has_fora:
            files_with_fora += 1
        if has_gt1:
            files_with_gt1 += 1
        if has_invalid_verify:
            files_invalid_verify += 1

    areas.sort()
    summary = {
        "fonte_labels": str(LBL_DIR),
        "fonte_images": str(IMG_DIR),
        "metodo_ref": "/home/andre/workspace_uda/piloto_controlnet/analise/caixas_maiores.py",
        "n_images": len(img_files),
        "image_sizes": dict(image_sizes),
        "n_label_files": len(txt_files),
        "n_empty_label_files": n_empty,
        "total_boxes_class0": total_c0,
        "total_boxes_other_classes": total_other,
        "fora_da_borda_px": fora_px,
        "pct_fora_da_borda_px": round(100.0 * fora_px / total_c0, 4),
        "fora_da_borda_norm": fora_norm,
        "pct_fora_da_borda_norm": round(100.0 * fora_norm / total_c0, 4),
        "files_with_fora": files_with_fora,
        "w_gt_1_or_h_gt_1": gt1_wh,
        "pct_w_gt_1_or_h_gt_1": round(100.0 * gt1_wh / total_c0, 4),
        "w_gt_1": gt1_w,
        "h_gt_1": gt1_h,
        "files_with_w_or_h_gt_1": files_with_gt1,
        "center_out_of_01": center_out,
        "pct_center_out_of_01": round(100.0 * center_out / total_c0, 4),
        "files_invalid_for_yolov5_verify": files_invalid_verify,
        "area_norm_percentiles": {
            "median": round(percentile_nearest(areas, 0.5), 6),
            "p95": round(percentile_nearest(areas, 0.95), 4),
            "p99": round(percentile_nearest(areas, 0.99), 4),
            "p99_9": round(percentile_nearest(areas, 0.999), 4),
            "max": round(areas[-1], 4),
        },
        "top5_largest_boxes": top5,
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "x", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
        fh.write("\n")

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
