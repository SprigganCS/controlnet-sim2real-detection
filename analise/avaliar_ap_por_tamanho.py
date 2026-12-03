"""Avalia AP@0.5, AP@[0.5:0.95] e Recall@0.5 estratificados por tamanho (COCO small/medium/large).

Usa load_ground_truths, extract_preds e iou_xyxy de reavaliar_tres_protocolos.py.
Definicao declarada nos metadados do JSON:
  - Faixas de area COCO em pixels (1600x900):
      small: area < 32^2 (1024 px^2)
      medium: 1024 <= area <= 96^2 (9216 px^2)
      large: area > 9216 px^2
  - Recall@0.5 estratificado exato: realiza o matching guloso completo entre TODAS
    as predicoes e TODOS os GTs da imagem em IoU>=0.5, e contabiliza TP/FN por faixa
    de area do GT (sem falsos positivos cruzados entre faixas).
  - AP@0.5 e AP@[0.5:0.95] por faixa: MetricBuilder avaliado filtrando tanto GTs quanto
    predicoes cuja caixa pertence a faixa de area avaliada.
"""
import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
from mean_average_precision import MetricBuilder

warnings.filterwarnings("ignore", category=FutureWarning)

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from reavaliar_tres_protocolos import (
    CLASSES,
    DETECT_ROOT,
    extract_preds,
    iou_xyxy,
    load_ground_truths,
    safe_div,
)

OUT_DEFAULT = HERE.parent / "out" / "reavaliacao_map" / "dolph2nusc_ap_por_tamanho.json"
GPU1_DETECT_DIR = HERE.parent / "out" / "reavaliacao_map" / "detections_gpu1"

SIZE_BINS = ("small", "medium", "large")


def box_area_bin(box_xyxy):
    area = max(0.0, box_xyxy[2] - box_xyxy[0]) * max(0.0, box_xyxy[3] - box_xyxy[1])
    if area < 32.0 * 32.0:
        return "small"
    if area <= 96.0 * 96.0:
        return "medium"
    return "large"


def eval_by_size(detections, gt_by_name):
    """Calcula AP@0.5, AP@[0.5:0.95] e Recall@0.5 exato por faixa em todas as 5.869 imagens."""
    builders = {b: MetricBuilder.build_evaluation_metric("map_2d", num_classes=len(CLASSES)) for b in SIZE_BINS}
    rec_stats = {b: {"tp": 0, "fn": 0, "n_gt": 0} for b in SIZE_BINS}
    pred_counts = {b: 0 for b in SIZE_BINS}

    for label_file in sorted(gt_by_name.keys()):
        stem = label_file[:-4]
        data = detections.get(stem + ".jpg")
        if data is None:
            data = detections.get(stem + ".png")
        preds = extract_preds(data)
        gts = gt_by_name[label_file]

        # 1) Recall@0.5 estratificado exato no matching completo da imagem
        preds_sorted = sorted(preds, key=lambda x: x[5], reverse=True)
        matched_gt = set()
        for pred in preds_sorted:
            pbox = pred[:4]
            best_iou = -1.0
            best_idx = -1
            for gi, gt in enumerate(gts):
                if gi in matched_gt:
                    continue
                cur = iou_xyxy(pbox, gt[:4])
                if cur > best_iou:
                    best_iou = cur
                    best_idx = gi
            if best_iou >= 0.5 and best_idx >= 0:
                matched_gt.add(best_idx)

        for gi, gt in enumerate(gts):
            b = box_area_bin(gt[:4])
            rec_stats[b]["n_gt"] += 1
            if gi in matched_gt:
                rec_stats[b]["tp"] += 1
            else:
                rec_stats[b]["fn"] += 1

        # 2) MetricBuilder por faixa filtrando GTs e predicoes pela mesma faixa
        preds_by_bin = {b: [] for b in SIZE_BINS}
        gts_by_bin = {b: [] for b in SIZE_BINS}
        for p in preds:
            b = box_area_bin(p[:4])
            preds_by_bin[b].append(p)
            pred_counts[b] += 1
        for g in gts:
            gts_by_bin[box_area_bin(g[:4])].append(g)

        for b in SIZE_BINS:
            p_np = np.array(preds_by_bin[b], dtype=np.float32) if preds_by_bin[b] else np.empty((0, 6), dtype=np.float32)
            g_np = np.array(gts_by_bin[b], dtype=np.float32) if gts_by_bin[b] else np.empty((0, 7), dtype=np.float32)
            builders[b].add(p_np, g_np)

    out = {}
    for b in SIZE_BINS:
        res_voc = builders[b].value(iou_thresholds=[0.5], recall_thresholds=np.arange(0.0, 1.01, 0.01))
        res_coco = builders[b].value(
            iou_thresholds=np.arange(0.5, 1.0, 0.05),
            recall_thresholds=np.arange(0.0, 1.01, 0.01),
            mpolicy="soft",
        )
        st = rec_stats[b]
        out[b] = {
            "n_gt": st["n_gt"],
            "n_pred": pred_counts[b],
            "tp_full_match_iou05": st["tp"],
            "fn_full_match_iou05": st["fn"],
            "recall_exact_iou05": round(float(safe_div(st["tp"], st["n_gt"])), 6),
            "AP_0_5_bin_filtered": round(float(res_voc["mAP"]), 6),
            "AP_0_5_0_95_bin_filtered": round(float(res_coco["mAP"]), 6),
        }
    return out


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--extra-detect-dir", type=Path, default=None, help="pasta extra com <run>/detections.json")
    p.add_argument("--runs", nargs="*", default=None, help="lista explicita de subpastas em --extra-detect-dir")
    p.add_argument("--out-json", type=Path, default=OUT_DEFAULT)
    return p.parse_args()


def main():
    a = parse_args()
    assert not a.out_json.exists(), f"Nao sobrescrevo arquivo existente: {a.out_json}"

    gt_data = load_ground_truths()
    assert len(gt_data["all_names"]) == 5869
    assert gt_data["n_raw_boxes"] == 30924

    targets = []
    if a.extra_detect_dir is not None and a.runs:
        for r in a.runs:
            targets.append(("extra", r, a.extra_detect_dir / r / "detections.json"))
    else:
        default_ws2 = [
            ("Source-only", "baseline_dolphins_nuscenes"),
            ("Source-only", "baseline_dolphins_nuscenes2"),
            ("Source-only", "baseline_dolphins_nuscenes3"),
            ("Translation-only CycleGAN (100ep)", "CYCLEGAN_dolphins2nuscenes"),
            ("ConfMix-Distill (CycleGAN)", "CONS2_dolph2nusc"),
            ("ConfMix-Distill (CycleGAN)", "CONS2_dolph2nusc2"),
            ("ConfMix-Distill (CycleGAN)", "CONS2_dolph2nusc3"),
            ("official_TRANSCONFMIX", "official_TRANSCONFMIX_dolphins2nuscenes"),
            ("official_TRANSCONFMIX", "official_TRANSCONFMIX2_dolphins2nuscenes"),
            ("Oracle (nuScenes)", "oracle_nuscenes"),
            ("Oracle (nuScenes)", "oracle_nuscenes2"),
            ("Oracle (nuScenes)", "oracle_nuscenes3"),
        ]
        for grp, r in default_ws2:
            targets.append((grp, r, DETECT_ROOT / r / "detections.json"))
        for grp, r in [
            ("Translation-only SD (50ep)", "SD_transonly_dolph2nusc2_last"),
            ("ConfMix puro (n=1)", "FULL_confmix_dolphins2nuscenes_last"),
            ("Translation-only CycleGAN (50ep)", "step1translatedDolphins2nuscenes_last"),
        ]:
            targets.append((grp, r, GPU1_DETECT_DIR / r / "detections.json"))

    results = {}
    by_group = {}
    for grp, rname, det_path in targets:
        with open(det_path, "r", encoding="utf-8") as fh:
            detections = json.load(fh)
        res = {
            "group": grp,
            "run": rname,
            "detections_json": str(det_path),
            "completo": eval_by_size(detections, gt_data["raw_by_name"]),
            "limpo": eval_by_size(detections, gt_data["clean_by_name"]),
        }
        results[rname] = res
        by_group.setdefault(grp, []).append(res)
        c = res["completo"]
        print(
            f"{rname}: AP@0.5 [S={c['small']['AP_0_5_bin_filtered']:.4f} M={c['medium']['AP_0_5_bin_filtered']:.4f} L={c['large']['AP_0_5_bin_filtered']:.4f}] | "
            f"R@0.5 [S={c['small']['recall_exact_iou05']:.4f} M={c['medium']['recall_exact_iou05']:.4f} L={c['large']['recall_exact_iou05']:.4f}]",
            flush=True,
        )

    group_summary = {}
    for grp, items in by_group.items():
        group_summary[grp] = {"n": len(items)}
        for proto in ("completo", "limpo"):
            group_summary[grp][proto] = {}
            for b in SIZE_BINS:
                ap50 = [x[proto][b]["AP_0_5_bin_filtered"] for x in items]
                ap5095 = [x[proto][b]["AP_0_5_0_95_bin_filtered"] for x in items]
                rec = [x[proto][b]["recall_exact_iou05"] for x in items]
                entry = {
                    "mean_AP_0_5": round(float(np.mean(ap50)), 6),
                    "mean_AP_0_5_0_95": round(float(np.mean(ap5095)), 6),
                    "mean_recall_exact_iou05": round(float(np.mean(rec)), 6),
                }
                if len(items) >= 2:
                    entry["sd_AP_0_5_ddof1"] = round(float(np.std(ap50, ddof=1)), 6)
                    entry["sd_recall_ddof1"] = round(float(np.std(rec, ddof=1)), 6)
                group_summary[grp][proto][b] = entry

    a.out_json.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "methodology_note": (
            "Faixas COCO em pixels 1600x900: small <32^2 (1024), medium 1024..96^2 (9216), large >9216. "
            "recall_exact_iou05 faz matching completo por imagem antes de estratificar GTs (sem FP cruzado entre faixas); "
            "AP_bin_filtered avalia MetricBuilder filtrando GTs e predicoes pela mesma faixa de area."
        ),
        "runs": results,
        "group_summary": group_summary,
    }
    with open(a.out_json, "x", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    print(f"OK salvo em {a.out_json}")


if __name__ == "__main__":
    main()
