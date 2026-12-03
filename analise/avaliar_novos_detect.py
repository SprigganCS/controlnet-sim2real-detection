"""Avalia novos detections.json em CPU nos 3 protocolos usando reavaliar_tres_protocolos."""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from reavaliar_tres_protocolos import eval_protocol, load_ground_truths


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--detect-dir", type=Path, required=True, help="pasta com subpastas <run>/detections.json")
    p.add_argument("--runs", nargs="+", required=True, help="nomes das subpastas a avaliar")
    p.add_argument("--out-json", type=Path, required=True, help="arquivo JSON de saida (nao sobrescreve)")
    return p.parse_args()


def main():
    a = parse_args()
    assert not a.out_json.exists(), f"Nao sobrescrevo arquivo existente: {a.out_json}"
    gt_data = load_ground_truths()
    assert len(gt_data["all_names"]) == 5869
    assert gt_data["n_raw_boxes"] == 30924

    runs_out = {}
    for rname in a.runs:
        det_path = a.detect_dir / rname / "detections.json"
        with open(det_path, "r", encoding="utf-8") as fh:
            detections = json.load(fh)
        res = {
            "run": rname,
            "detections_json": str(det_path),
            "n_entries_detections_json": len(detections),
            "completo": eval_protocol(detections, gt_data["raw_by_name"], "completo"),
            "paper": eval_protocol(detections, gt_data["raw_by_name"], "paper"),
            "limpo": eval_protocol(detections, gt_data["clean_by_name"], "limpo"),
            "limpo_verify_3327": eval_protocol(
                detections,
                gt_data["clean_by_name"],
                "limpo_verify_3327",
                subset_names=gt_data["verify_valid_names"],
            ),
        }
        runs_out[rname] = res
        print(
            f"{rname}: n_det={len(detections)} | "
            f"completo={res['completo']['mAP_0_5']:.4f}/{res['completo']['mAP_0_5_0_95']:.4f} | "
            f"paper={res['paper']['mAP_0_5']:.4f}/{res['paper']['mAP_0_5_0_95']:.4f} | "
            f"limpo={res['limpo']['mAP_0_5']:.4f}/{res['limpo']['mAP_0_5_0_95']:.4f}",
            flush=True,
        )

    a.out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out_json, "x", encoding="utf-8") as fh:
        json.dump({"gt_source": str(gt_data["n_raw_boxes"]), "runs": runs_out}, fh, indent=2)
    print(f"OK salvo em {a.out_json}")


if __name__ == "__main__":
    main()
