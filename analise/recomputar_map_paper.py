"""Recomputacao em CPU do protocolo eval_map.py do paper para CONS2_dolph2nusc{,2,3}.

Replica a logica exata de /home/andre/ConfMix/tools/eval_map.py (target="nuscenes",
1600x900, classe "car", iterando sobre detections.items()) e salva exclusivamente em
piloto_controlnet/out/reavaliacao_map/cons2_dolph2nusc_paper.json.
"""

import json
import os
import warnings
from pathlib import Path
import numpy as np
from mean_average_precision import MetricBuilder

warnings.filterwarnings("ignore", category=FutureWarning)

IMG_WIDTH = 1600
IMG_HEIGHT = 900
CLASSES = {"car": 0}
GT_FOLDER = Path("/home/andre/datasets/originals/NuScenes_car_only/labels/val")
DETECT_ROOT = Path("/home/andre/ConfMix/runs/detect")
RUNS = ["CONS2_dolph2nusc", "CONS2_dolph2nusc2", "CONS2_dolph2nusc3"]
OUT_PATH = (
    Path(__file__).resolve().parent.parent
    / "out"
    / "reavaliacao_map"
    / "cons2_dolph2nusc_paper.json"
)


def eval_one_run(run_name, gt_cache):
    det_path = DETECT_ROOT / run_name / "detections.json"
    with open(det_path, "r", encoding="utf-8") as fh:
        detections = json.load(fh)

    metric_fn = MetricBuilder.build_evaluation_metric("map_2d", num_classes=len(CLASSES))
    n_eval = 0
    for filename, data in detections.items():
        label_file = filename.replace(".png", ".txt").replace(".jpg", ".txt")
        if label_file not in gt_cache:
            continue
        n_eval += 1
        preds = []
        for box, label, conf in zip(data["boxes"], data["labels"], data["confidences"]):
            if label not in CLASSES:
                continue
            xmin, ymin, xmax, ymax = box
            preds.append([xmin, ymin, xmax, ymax, CLASSES[label], conf])
        preds_np = (
            np.array(preds, dtype=np.float32)
            if preds
            else np.empty((0, 6), dtype=np.float32)
        )
        metric_fn.add(preds_np, gt_cache[label_file])

    res_voc = metric_fn.value(
        iou_thresholds=[0.5],
        recall_thresholds=np.arange(0.0, 1.01, 0.01),
    )
    res_coco = metric_fn.value(
        iou_thresholds=np.arange(0.5, 1.0, 0.05),
        recall_thresholds=np.arange(0.0, 1.01, 0.01),
        mpolicy="soft",
    )
    return {
        "run": run_name,
        "detections_json": str(det_path),
        "n_images_evaluated": n_eval,
        "mAP_0_5": round(float(res_voc["mAP"]), 6),
        "mAP_0_5_0_95": round(float(res_coco["mAP"]), 6),
    }


def main():
    assert not OUT_PATH.exists(), f"Nao sobrescrevo arquivo existente: {OUT_PATH}"

    valid_class_ids = set(CLASSES.values())
    gt_cache = {}
    for lp in sorted(GT_FOLDER.glob("*.txt")):
        gts = []
        with open(lp, "r", encoding="utf-8") as fh:
            for line in fh:
                parts = line.strip().split()
                if not parts:
                    continue
                cls_id = int(parts[0])
                if cls_id not in valid_class_ids:
                    continue
                xc, yc, w, h = map(float, parts[1:5])
                xmin = (xc - w / 2.0) * IMG_WIDTH
                ymin = (yc - h / 2.0) * IMG_HEIGHT
                xmax = (xc + w / 2.0) * IMG_WIDTH
                ymax = (yc + h / 2.0) * IMG_HEIGHT
                gts.append([xmin, ymin, xmax, ymax, cls_id, 0, 0])
        gt_cache[lp.name] = (
            np.array(gts, dtype=np.float32)
            if gts
            else np.empty((0, 7), dtype=np.float32)
        )

    per_run = [eval_one_run(r, gt_cache) for r in RUNS]
    map50_vals = [r["mAP_0_5"] for r in per_run]
    map5095_vals = [r["mAP_0_5_0_95"] for r in per_run]

    payload = {
        "protocolo": "paper_eval_map",
        "eval_ref": "/home/andre/ConfMix/tools/eval_map.py",
        "gt_folder": str(GT_FOLDER),
        "n_total_gt_files": len(gt_cache),
        "img_width": IMG_WIDTH,
        "img_height": IMG_HEIGHT,
        "nota_detect_omissao": (
            "detect.py:187-188 omite imagens sem deteccoes; "
            "eval_map.py:125 itera apenas sobre detections.items()"
        ),
        "runs": per_run,
        "summary": {
            "mean_mAP_0_5": round(float(np.mean(map50_vals)), 6),
            "sd_mAP_0_5_ddof1": round(float(np.std(map50_vals, ddof=1)), 6),
            "mean_mAP_0_5_0_95": round(float(np.mean(map5095_vals)), 6),
            "sd_mAP_0_5_0_95_ddof1": round(float(np.std(map5095_vals, ddof=1)), 6),
        },
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "x", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
        fh.write("\n")

    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
