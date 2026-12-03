"""Unifica os shards de traducoes SD (P1) em uma pasta unica via hardlinks e valida integridade."""
import argparse
import csv
import hashlib
import os
from pathlib import Path


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shards-dir", type=Path, required=True, help="diretorio pai contendo p1_shard_0..3")
    p.add_argument("--out-dir", type=Path, required=True, help="ex.: traducoes/dolphins_full_s1.0")
    p.add_argument("--labels-src", type=Path, required=True, help="pasta labels/train source read-only")
    p.add_argument("--expected-stems", type=Path, required=True, help="lista completa de 7538 stems")
    return p.parse_args()


def main():
    a = parse_args()
    expected = [s.strip() for s in a.expected_stems.read_text().splitlines() if s.strip()]
    assert len(expected) == len(set(expected)), "Stems duplicados na lista esperada"

    shard_dirs = sorted(a.shards_dir.glob("p1_shard_*"))
    assert shard_dirs, f"Nenhum shard encontrado em {a.shards_dir}"

    found = {}
    for sd in shard_dirs:
        img_dir = sd / "images"
        if not img_dir.is_dir():
            continue
        for png in sorted(img_dir.glob("*.png")):
            stem = png.stem
            assert stem not in found, f"Stem duplicado entre shards: {stem} ({found[stem]} e {sd.name})"
            size = png.stat().st_size
            assert size > 0, f"PNG vazio: {png}"
            found[stem] = (sd.name, png, size)

    missing = sorted(set(expected) - set(found.keys()))
    extra = sorted(set(found.keys()) - set(expected))
    assert not missing, f"Faltam {len(missing)} stems (ex.: {missing[:5]})"
    assert not extra, f"Sobram {len(extra)} stems inesperados (ex.: {extra[:5]})"

    out_imgs = a.out_dir / "images" / "train"
    out_lbl_parent = a.out_dir / "labels"
    out_lbl_link = out_lbl_parent / "train"
    out_imgs.mkdir(parents=True, exist_ok=True)
    out_lbl_parent.mkdir(parents=True, exist_ok=True)
    if not out_lbl_link.exists():
        os.symlink(str(a.labels_src), str(out_lbl_link))

    man_path = a.out_dir / "manifesto_p1_7538.csv"
    assert not man_path.exists(), f"Manifesto ja existe: {man_path}"

    rows = []
    for stem in expected:
        shard_name, src_png, size = found[stem]
        dst_png = out_imgs / f"{stem}.png"
        if not dst_png.exists():
            os.link(src_png, dst_png)
        rows.append((stem, shard_name, sha256_file(dst_png), size))

    with open(man_path, "x", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["stem", "shard", "sha256", "size_bytes"])
        w.writerows(rows)

    print(f"OK: {len(rows)} imagens unificadas em {out_imgs} | manifesto: {man_path}")


if __name__ == "__main__":
    main()
