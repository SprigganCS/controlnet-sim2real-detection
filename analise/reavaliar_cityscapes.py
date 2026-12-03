"""Reavaliacao em CPU dos detections.json existentes (DOLPHINS->Cityscapes) nos 3 protocolos.

Mesma logica de reavaliar_tres_protocolos.py, adaptada para Cityscapes val:
  - IMG_WIDTH = 2048, IMG_HEIGHT = 1024
  - GT_FOLDER = /home/andre/datasets/originals/Cityscapes/labels/val/all_val (500 .txt)

Saida exclusiva (modo 'x', nunca sobrescreve):
  piloto_controlnet/out/reavaliacao_map/dolph2city_tres_protocolos.json
"""

import json
import warnings
from pathlib import Path

import numpy as np
from mean_average_precision import MetricBuilder

warnings.filterwarnings("ignore", category=FutureWarning)

IMG_WIDTH = 2048
IMG_HEIGHT = 1024
CLASSES = {"car": 0}
VALID_CLASS_IDS = set(CLASSES.values())

GT_FOLDER = Path("/home/andre/datasets/originals/Cityscapes/labels/val/all_val")
DETECT_ROOT = Path("/home/andre/ConfMix/runs/detect")
HERE = Path(__file__).resolve().parent.parent
OUT_PATH = HERE / "out" / "reavaliacao_map" / "dolph2city_tres_protocolos.json"

GROUPS = [
    ("baseline_dolphins_cityscapes", "Source-only (DOLPHINS->Cityscapes)", ["baseline_dolphins_cityscapes", "baseline_dolphins_cityscapes2", "baseline_dolphins_cityscapes3"]),
    ("CYCLEGAN_dolphins2cityscapes", "Translation-only CycleGAN (DOLPHINS->Cityscapes)", ["CYCLEGAN_dolphins2cityscapes"]),
    ("FULL_confmix_dolphins2cityscapes", "ConfMix puro (DOLPHINS->Cityscapes)", ["FULL_confmix_dolphins2cityscapes"]),
    ("CONS2_dolph2city", "ConfMix-Distill (CycleGAN, DOLPHINS->Cityscapes)", ["CONS2_dolph2city", "CONS2_dolph2city2", "CONS2_dolph2city3"]),
    ("oracle_cityscapes", "Oracle (Cityscapes)", ["oracle_cityscapes", "oracle_cityscapes2", "oracle_cityscapes3"]),
]


def iou_xyxy(box_a, box_b):
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_area = max(0.0, inter_x2 - inter_x1) * max(0.0, inter_y2 - inter_y1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter_area
    return 0.0 if union <= 0 else inter_area / union


def update_detection_stats(predictions, groundtruths, class_stats, iou_threshold=0.5):
    for class_id in list(class_stats.keys()):
        preds_cls = sorted((p for p in predictions if int(p[4]) == class_id), key=lambda x: x[5], reverse=True)
        gts_cls = [g for g in groundtruths if int(g[4]) == class_id]
        matched_gt = set()
        tp = 0
        fp = 0
        for pred in preds_cls:
            pred_box = pred[:4]
            best_iou = -1.0
            best_gt_idx = -1
            for gt_idx, gt in enumerate(gts_cls):
                if gt_idx in matched_gt:
                    continue
                cur = iou_xyxy(pred_box, gt[:4])
                if cur > best_iou:
                    best_iou = cur
                    best_gt_idx = gt_idx
            if best_iou >= iou_threshold:
                tp += 1
                matched_gt.add(best_gt_idx)
            else:
                fp += 1
        fn = len(gts_cls) - len(matched_gt)
        class_stats[class_id]["tp"] += tp
        class_stats[class_id]["fp"] += fp
        class_stats[class_id]["fn"] += fn


def safe_div(num, den):
    return 0.0 if den == 0 else num / den


def load_ground_truths():
    raw_by_name = {}
    clean_by_name = {}
    verify_valid_stems = set()
    n_empty = 0
    n_raw_total = 0
    n_other_class = 0
    n_clean_kept = 0
    n_clean_discarded = 0
    fora_px = 0
    gt1_wh = 0
    files_with_fora = 0
    files_with_gt1 = 0
    files_invalid_verify = 0

    for lp in sorted(GT_FOLDER.glob("*.txt")):
        raw_list = []
        clean_list = []
        has_fora = False
        has_gt1 = False
        file_verify_ok = True
        lines = [ln.strip() for ln in lp.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not lines:
            n_empty += 1
        for line in lines:
            parts = line.split()
            if len(parts) < 5:
                continue
            cls_f = float(parts[0])
            cls_id = int(cls_f)
            xc, yc, w, h = map(float, parts[1:5])
            if cls_f < 0 or min(xc, yc, w, h) < 0.0 or max(xc, yc, w, h) > 1.0:
                file_verify_ok = False
            if cls_id not in VALID_CLASS_IDS:
                n_other_class += 1
                continue

            xmin_raw = (xc - w / 2.0) * IMG_WIDTH
            ymin_raw = (yc - h / 2.0) * IMG_HEIGHT
            xmax_raw = (xc + w / 2.0) * IMG_WIDTH
            ymax_raw = (yc + h / 2.0) * IMG_HEIGHT
            raw_list.append([xmin_raw, ymin_raw, xmax_raw, ymax_raw, cls_id, 0, 0])
            n_raw_total += 1

            if xmin_raw < 0 or ymin_raw < 0 or xmax_raw > IMG_WIDTH or ymax_raw > IMG_HEIGHT:
                fora_px += 1
                has_fora = True
            if w > 1.0 or h > 1.0:
                gt1_wh += 1
                has_gt1 = True

            if 0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0:
                xmin_c = max(0.0, min(float(IMG_WIDTH), xmin_raw))
                ymin_c = max(0.0, min(float(IMG_HEIGHT), ymin_raw))
                xmax_c = max(0.0, min(float(IMG_WIDTH), xmax_raw))
                ymax_c = max(0.0, min(float(IMG_HEIGHT), ymax_raw))
                if xmax_c > xmin_c and ymax_c > ymin_c:
                    clean_list.append([xmin_c, ymin_c, xmax_c, ymax_c, cls_id, 0, 0])
                    n_clean_kept += 1
                else:
                    n_clean_discarded += 1
            else:
                n_clean_discarded += 1

        if has_fora:
            files_with_fora += 1
        if has_gt1:
            files_with_gt1 += 1
        if not file_verify_ok:
            files_invalid_verify += 1

        raw_by_name[lp.name] = raw_list
        clean_by_name[lp.name] = clean_list
        if file_verify_ok:
            verify_valid_stems.add(lp.name)

    return {
        "raw_by_name": raw_by_name,
        "clean_by_name": clean_by_name,
        "verify_valid_names": sorted(verify_valid_stems),
        "all_names": sorted(raw_by_name.keys()),
        "n_empty_label_files": n_empty,
        "n_raw_boxes": n_raw_total,
        "n_other_class": n_other_class,
        "n_clean_kept": n_clean_kept,
        "n_clean_discarded": n_clean_discarded,
        "auditoria_labels": {
            "n_label_files": len(raw_by_name),
            "n_empty_label_files": n_empty,
            "total_boxes_class0": n_raw_total,
            "total_boxes_other_classes": n_other_class,
            "fora_da_borda_px": fora_px,
            "pct_fora_da_borda_px": round(100.0 * fora_px / n_raw_total, 4),
            "files_with_fora": files_with_fora,
            "w_gt_1_or_h_gt_1": gt1_wh,
            "pct_w_gt_1_or_h_gt_1": round(100.0 * gt1_wh / n_raw_total, 4),
            "files_with_w_or_h_gt_1": files_with_gt1,
            "files_invalid_for_yolov5_verify": files_invalid_verify,
        },
    }


def extract_preds(data):
    if data is None:
        return []
    preds = []
    for box, label, conf in zip(data["boxes"], data["labels"], data["confidences"]):
        if label not in CLASSES:
            continue
        xmin, ymin, xmax, ymax = box
        preds.append([xmin, ymin, xmax, ymax, CLASSES[label], conf])
    return preds


def eval_protocol(detections, gt_by_name, image_names_mode, subset_names=None):
    metric_fn = MetricBuilder.build_evaluation_metric("map_2d", num_classes=len(CLASSES))
    class_stats = {cid: {"tp": 0, "fp": 0, "fn": 0} for cid in VALID_CLASS_IDS}
    n_eval = 0
    n_gt_eval = 0

    if image_names_mode == "paper":
        for filename, data in detections.items():
            label_file = filename.replace(".png", ".txt").replace(".jpg", ".txt")
            if label_file not in gt_by_name:
                continue
            n_eval += 1
            preds = extract_preds(data)
            gts = gt_by_name[label_file]
            n_gt_eval += len(gts)
            preds_np = np.array(preds, dtype=np.float32) if preds else np.empty((0, 6), dtype=np.float32)
            gts_np = np.array(gts, dtype=np.float32) if gts else np.empty((0, 7), dtype=np.float32)
            metric_fn.add(preds_np, gts_np)
            update_detection_stats(preds, gts, class_stats, iou_threshold=0.5)
    else:
        names = subset_names if subset_names is not None else sorted(gt_by_name.keys())
        for label_file in names:
            stem = label_file[:-4]
            data = detections.get(stem + ".png")
            if data is None:
                data = detections.get(stem + ".jpg")
            n_eval += 1
            preds = extract_preds(data)
            gts = gt_by_name[label_file]
            n_gt_eval += len(gts)
            preds_np = np.array(preds, dtype=np.float32) if preds else np.empty((0, 6), dtype=np.float32)
            gts_np = np.array(gts, dtype=np.float32) if gts else np.empty((0, 7), dtype=np.float32)
            metric_fn.add(preds_np, gts_np)
            update_detection_stats(preds, gts, class_stats, iou_threshold=0.5)

    res_voc = metric_fn.value(
        iou_thresholds=[0.5],
        recall_thresholds=np.arange(0.0, 1.01, 0.01),
    )
    res_coco = metric_fn.value(
        iou_thresholds=np.arange(0.5, 1.0, 0.05),
        recall_thresholds=np.arange(0.0, 1.01, 0.01),
        mpolicy="soft",
    )

    tp = sum(s["tp"] for s in class_stats.values())
    fp = sum(s["fp"] for s in class_stats.values())
    fn = sum(s["fn"] for s in class_stats.values())
    prec = safe_div(tp, tp + fp)
    rec = safe_div(tp, tp + fn)
    f1 = safe_div(2.0 * prec * rec, prec + rec)

    return {
        "n_images_evaluated": n_eval,
        "n_gt_evaluated": n_gt_eval,
        "mAP_0_5": round(float(res_voc["mAP"]), 6),
        "mAP_0_5_0_95": round(float(res_coco["mAP"]), 6),
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "precision": round(float(prec), 6),
        "recall": round(float(rec), 6),
        "f1": round(float(f1), 6),
    }


def summarize_group(run_results):
    m50 = [r["mAP_0_5"] for r in run_results]
    m5095 = [r["mAP_0_5_0_95"] for r in run_results]
    out = {
        "n": len(run_results),
        "mean_mAP_0_5": round(float(np.mean(m50)), 6),
        "mean_mAP_0_5_0_95": round(float(np.mean(m5095)), 6),
    }
    if len(run_results) >= 2:
        out["sd_mAP_0_5_ddof1"] = round(float(np.std(m50, ddof=1)), 6)
        out["sd_mAP_0_5_0_95_ddof1"] = round(float(np.std(m5095, ddof=1)), 6)
    return out


def main():
    assert not OUT_PATH.exists(), f"Nao sobrescrevo arquivo existente: {OUT_PATH}"

    gt_data = load_ground_truths()
    assert len(gt_data["all_names"]) == 500, f"Esperado 500 .txt, achado {len(gt_data['all_names'])}"

    ausentes = {}
    groups_out = {}
    for group_key, desc, run_names in GROUPS:
        per_run = []
        for rname in run_names:
            det_path = DETECT_ROOT / rname / "detections.json"
            if not det_path.exists():
                ausentes[rname] = {"exists": False, "path": str(det_path)}
                continue
            with open(det_path, "r", encoding="utf-8") as fh:
                detections = json.load(fh)
            res = {
                "run": rname,
                "detections_json": str(det_path),
                "n_entries_detections_json": len(detections),
                "completo": eval_protocol(detections, gt_data["raw_by_name"], "completo"),
                "paper": eval_protocol(detections, gt_data["raw_by_name"], "paper"),
                "limpo": eval_protocol(detections, gt_data["clean_by_name"], "limpo"),
                "limpo_verify": eval_protocol(
                    detections,
                    gt_data["clean_by_name"],
                    "limpo_verify",
                    subset_names=gt_data["verify_valid_names"],
                ),
            }
            per_run.append(res)

        if not per_run:
            groups_out[group_key] = {"descricao": desc, "runs": [], "summary": {}}
            continue
        summary = {
            proto: summarize_group([r[proto] for r in per_run])
            for proto in ("completo", "paper", "limpo", "limpo_verify")
        }
        groups_out[group_key] = {"descricao": desc, "runs": per_run, "summary": summary}

    payload = {
        "eval_ref": "/home/andre/ConfMix/tools/eval_map.py",
        "gt_folder": str(GT_FOLDER),
        "img_width": IMG_WIDTH,
        "img_height": IMG_HEIGHT,
        "auditoria_labels": gt_data["auditoria_labels"],
        "protocolos": {
            "completo": {"papel": "PRIMARIA", "n_images": len(gt_data["all_names"]), "n_gt_boxes": gt_data["n_raw_boxes"]},
            "paper": {"papel": "SECUNDARIA", "n_images_max": len(gt_data["all_names"])},
            "limpo": {"papel": "SECUNDARIA", "n_images": len(gt_data["all_names"]), "n_gt_mantidas": gt_data["n_clean_kept"], "n_gt_descartadas": gt_data["n_clean_discarded"]},
            "limpo_verify": {"papel": "AUXILIAR DIAGNOSTICO", "auxiliar_diagnostico": True, "n_images": len(gt_data["verify_valid_names"])},
        },
        "groups": groups_out,
        "ausentes_em_disco": ausentes,
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "x", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
        fh.write("\n")

    print("OK: salvo em", OUT_PATH)
    print("Auditoria Cityscapes val:", json.dumps(gt_data["auditoria_labels"]))
    for gkey, gval in groups_out.items():
        if not gval["runs"]:
            print(f"\n[{gkey}] (sem detections.json em disco)")
            continue
        print(f"\n[{gkey}] (n={len(gval['runs'])})")
        for proto in ("completo", "paper", "limpo", "limpo_verify"):
            s = gval["summary"][proto]
            sd50 = f" +/- {s['sd_mAP_0_5_ddof1']:.6f}" if "sd_mAP_0_5_ddof1" in s else ""
            sd95 = f" +/- {s['sd_mAP_0_5_0_95_ddof1']:.6f}" if "sd_mAP_0_5_0_95_ddof1" in s else ""
            print(f"  {proto:14s}: mAP@0.5={s['mean_mAP_0_5']:.6f}{sd50} | mAP@[.5:.95]={s['mean_mAP_0_5_0_95']:.6f}{sd95}")


if __name__ == "__main__":
    main()
