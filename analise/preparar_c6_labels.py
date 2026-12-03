"""Prepara espelho de labels C6 (CycleGAN removendo exatamente as caixas fate == 'died' de per_gt.csv)."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--per-gt-csv", type=Path, required=True)
    p.add_argument("--src-labels-dir", type=Path, required=True)
    p.add_argument("--out-labels-dir", type=Path, required=True)
    p.add_argument("--out-manifest", type=Path, required=True)
    return p.parse_args()


def main():
    a = parse_args()
    assert not a.out_manifest.exists(), f"Manifesto ja existe: {a.out_manifest}"

    died_by_stem = defaultdict(set)
    csv_total_by_stem = defaultdict(int)
    fate_counts = defaultdict(int)
    with open(a.per_gt_csv, "r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            stem = row["stem"].strip()
            gt_idx = int(row["gt_index"])
            fate = row["fate"].strip()
            fate_counts[fate] += 1
            csv_total_by_stem[stem] += 1
            if fate == "died":
                died_by_stem[stem].add(gt_idx)

    src_txts = sorted(a.src_labels_dir.glob("*.txt"))
    assert len(src_txts) == 7538, f"Esperado 7538 .txt, achado {len(src_txts)}"

    a.out_labels_dir.mkdir(parents=True, exist_ok=True)
    n_before = 0
    n_removed = 0
    n_kept = 0
    n_empty_after = 0

    for lp in src_txts:
        stem = lp.stem
        lines = [ln for ln in lp.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if stem in csv_total_by_stem:
            assert len(lines) == csv_total_by_stem[stem], (
                f"Divergencia de linhas em {stem}: txt={len(lines)} csv={csv_total_by_stem[stem]}"
            )
        died_idxs = died_by_stem.get(stem, set())
        kept_lines = []
        for idx, ln in enumerate(lines):
            cls_id = int(float(ln.split()[0]))
            assert cls_id == 0, f"Classe inesperada em {lp}: {cls_id}"
            n_before += 1
            if idx in died_idxs:
                n_removed += 1
            else:
                kept_lines.append(ln)
                n_kept += 1
        if not kept_lines:
            n_empty_after += 1
        out_lp = a.out_labels_dir / lp.name
        out_lp.write_text("\n".join(kept_lines) + ("\n" if kept_lines else ""), encoding="utf-8")

    assert n_before == 30522, f"n_before={n_before} != 30522"
    assert n_removed == 10709, f"n_removed={n_removed} != 10709"
    assert n_kept == 19813, f"n_kept={n_kept} != 19813"

    manifest = {
        "per_gt_csv": str(a.per_gt_csv),
        "src_labels_dir": str(a.src_labels_dir),
        "out_labels_dir": str(a.out_labels_dir),
        "n_files": len(src_txts),
        "n_gt_before": n_before,
        "n_removed_died": n_removed,
        "n_kept": n_kept,
        "n_empty_files_after": n_empty_after,
        "fate_counts_csv": dict(fate_counts),
    }
    a.out_manifest.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out_manifest, "x", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
