"""Auditoria em CPU de arquivos .cache, hashes sha256, estado git, tmux-sessao-0.txt e ambiente na ws2.

Somente leitura fora de ~/workspace_uda/; nunca importa modulos de ~/ConfMix.
Saida exclusiva (modo 'x'):
  piloto_controlnet/out/auditoria_protocolo/ws2_caches_hashes_env.json
"""

import datetime
import glob
import hashlib
import json
import os
import re
import subprocess
from pathlib import Path

import numpy as np

IMG_FORMATS = ("bmp", "dng", "jpeg", "jpg", "mpo", "png", "tif", "tiff", "webp")
EXPECTED_CACHE_VERSION = 0.6

TARGET_IMAGE_DIRS = [
    "/home/andre/datasets/originals/dolphins3_vehicle/images/train",
    "/home/andre/datasets/originals/NuScenes_car_only/images/train",
    "/home/andre/datasets/originals/NuScenes_car_only/images/val",
    "/home/andre/ConfMix/SET_EXPERIMENTS/official_FULL_dolphins2nuscenes_NOCROP_NOLOAD_NOLAMBDA_PLATEAU/images/train",
    "/home/andre/datasets/originals/Cityscapes/images/train",
    "/home/andre/datasets/originals/Cityscapes/images/val",
]

WEIGHT_PATHS = [
    "/home/andre/ConfMix/runs/train/FULL_MODELS/dolphins_FULL/weights/last.pt",
    "/home/andre/ConfMix/yolov5s.pt",
    "/home/andre/exp_sobrevivencia/weights/yolov5m.pt",
]

TMUX_LOG = Path("/home/andre/tmux-sessao-0.txt")
CONFMIX_DIR = Path("/home/andre/ConfMix")
HERE = Path(__file__).resolve().parent.parent
OUT_PATH = HERE / "out" / "auditoria_protocolo" / "ws2_caches_hashes_env.json"

ENV_PYTHONS = {
    "ConfMix": "/home/andre/miniconda3/envs/ConfMix/bin/python",
    "piloto_controlnet_env": "/home/andre/workspace_uda/piloto_controlnet/env/bin/python",
}


def get_hash(paths):
    """Replica exata de /home/andre/ConfMix/utils/dataloaders.py:47-52."""
    size = sum(os.path.getsize(p) for p in paths if os.path.exists(p))
    h = hashlib.md5(str(size).encode())
    h.update("".join(paths).encode())
    return h.hexdigest()


def img2label_paths(img_paths):
    """Replica exata de /home/andre/ConfMix/utils/dataloaders.py:538-541."""
    sa, sb = f"{os.sep}images{os.sep}", f"{os.sep}labels{os.sep}"
    return [sb.join(x.rsplit(sa, 1)).rsplit(".", 1)[0] + ".txt" for x in img_paths]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def audit_cache_dir(img_dir_str):
    p = Path(img_dir_str)
    if not p.exists():
        return {"images_dir": img_dir_str, "dir_exists": False}

    raw_files = glob.glob(str(p / "**" / "*.*"), recursive=True)
    im_files = sorted(
        x.replace("/", os.sep) for x in raw_files if x.split(".")[-1].lower() in IMG_FORMATS
    )
    label_files = img2label_paths(im_files) if im_files else []
    expected_hash = get_hash(label_files + im_files) if im_files else None

    cache_candidates = []
    if label_files:
        primary_cache = Path(label_files[0]).parent.with_suffix(".cache")
        cache_candidates.append(primary_cache)
        split_cache = Path(str(p).replace(f"{os.sep}images{os.sep}", f"{os.sep}labels{os.sep}")).with_suffix(".cache")
        if split_cache != primary_cache:
            cache_candidates.append(split_cache)

    chosen_cache = None
    for c in cache_candidates:
        if c.exists():
            chosen_cache = c
            break
    if chosen_cache is None and cache_candidates:
        chosen_cache = cache_candidates[0]

    info = {
        "images_dir": img_dir_str,
        "dir_exists": True,
        "n_images": len(im_files),
        "cache_path": str(chosen_cache) if chosen_cache else None,
        "cache_candidates_checked": [str(c) for c in cache_candidates],
        "exists": bool(chosen_cache and chosen_cache.exists()),
    }
    if not info["exists"]:
        return info

    st = chosen_cache.stat()
    info["file_size"] = st.st_size
    info["mtime_utc"] = datetime.datetime.fromtimestamp(st.st_mtime, tz=datetime.timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )
    cache = np.load(chosen_cache, allow_pickle=True).item()
    ver = cache.get("version")
    stored_hash = cache.get("hash")
    results_tuple = cache.get("results")
    msgs = cache.get("msgs", [])
    info["cache_version"] = float(ver) if ver is not None else None
    info["version_match"] = bool(ver == EXPECTED_CACHE_VERSION)
    info["stored_hash"] = stored_hash
    info["expected_hash"] = expected_hash
    info["hash_match"] = bool(stored_hash == expected_hash)
    info["results_tuple"] = [int(x) for x in results_tuple] if results_tuple is not None else None
    info["n_msgs"] = len(msgs)
    info["msgs_sample"] = list(msgs[:3])
    return info


def audit_weights():
    out = {}
    for wp in WEIGHT_PATHS:
        p = Path(wp)
        if not p.exists():
            out[wp] = {"exists": False}
            continue
        st = p.stat()
        out[wp] = {
            "exists": True,
            "size_bytes": st.st_size,
            "mtime_utc": datetime.datetime.fromtimestamp(st.st_mtime, tz=datetime.timezone.utc).strftime(
                "%Y-%m-%dT%H:%M:%SZ"
            ),
            "sha256": sha256_file(p),
        }
    return out


def audit_git():
    head = subprocess.run(
        ["git", "-C", str(CONFMIX_DIR), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    status = subprocess.run(
        ["git", "-C", str(CONFMIX_DIR), "status", "--short"],
        capture_output=True,
        text=True,
        check=False,
    )
    return {
        "repo": str(CONFMIX_DIR),
        "head": head.stdout.strip() if head.returncode == 0 else f"ERROR: {head.stderr.strip()}",
        "status_short": [ln for ln in status.stdout.splitlines() if ln.strip()],
    }


def audit_tmux_log():
    if not TMUX_LOG.exists():
        return {"exists": False, "path": str(TMUX_LOG)}

    lines = TMUX_LOG.read_text(encoding="utf-8", errors="replace").splitlines()
    priority_pat = re.compile(
        r"(CONS2_dolph2nusc|KL_TESTEdolp2nusc|CONS2_dolph2city|KL_TESTEdolp2city|train_translated|conda activate|uda_train\.py)"
    )
    secondary_pat = re.compile(r"(Scanning|YOLOv5|Python-3\.)")

    priority_hits = []
    secondary_hits = []
    seen_norm = set()

    for idx, line in enumerate(lines, 1):
        stripped = line.strip()
        if not stripped:
            continue
        if priority_pat.search(stripped):
            norm = re.sub(r"\s+", " ", stripped)[:180]
            if norm not in seen_norm:
                seen_norm.add(norm)
                priority_hits.append({"line": idx, "text": stripped[:300]})
        elif secondary_pat.search(stripped):
            norm = re.sub(r"\s+", " ", stripped)[:180]
            if norm not in seen_norm:
                seen_norm.add(norm)
                secondary_hits.append({"line": idx, "text": stripped[:300]})

    kept = priority_hits[:55]
    rem = max(0, 80 - len(kept))
    kept += secondary_hits[:rem]
    kept.sort(key=lambda r: r["line"])

    return {
        "exists": True,
        "path": str(TMUX_LOG),
        "total_lines": len(lines),
        "n_priority_unique": len(priority_hits),
        "n_secondary_unique": len(secondary_hits),
        "sample_lines_max80": kept,
    }


def probe_python_env(py_bin):
    if not Path(py_bin).exists():
        return {"exists": False, "python_bin": py_bin}
    code = (
        "import json, sys; "
        "d = {'python': sys.version.split()[0]}; "
        "import torch; "
        "d.update({'torch': torch.__version__, 'cuda': torch.version.cuda, "
        "'cudnn': torch.backends.cudnn.version(), "
        "'arch_list': torch.cuda.get_arch_list() if hasattr(torch.cuda, 'get_arch_list') else None}); "
        "print(json.dumps(d))"
    )
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    proc = subprocess.run([py_bin, "-c", code], capture_output=True, text=True, env=env, check=False)
    if proc.returncode != 0:
        return {"exists": True, "python_bin": py_bin, "error": proc.stderr.strip()}
    info = json.loads(proc.stdout.strip())
    info["exists"] = True
    info["python_bin"] = py_bin
    return info


def audit_ws2_system():
    df_h = subprocess.run(["df", "-h", "/home/andre"], capture_output=True, text=True, check=False).stdout.strip()
    df_t = subprocess.run(["df", "-T", "/home/andre"], capture_output=True, text=True, check=False).stdout.strip()
    free_h = subprocess.run(["free", "-h"], capture_output=True, text=True, check=False).stdout.strip()
    envs = {name: probe_python_env(py) for name, py in ENV_PYTHONS.items()}
    return {
        "hostname": os.uname().nodename,
        "cpu_count": os.cpu_count(),
        "df_h_home": df_h.splitlines(),
        "df_T_home": df_t.splitlines(),
        "free_h": free_h.splitlines(),
        "envs": envs,
    }


def main():
    assert not OUT_PATH.exists(), f"Nao sobrescrevo arquivo existente: {OUT_PATH}"

    payload = {
        "generated_utc": datetime.datetime.now(tz=datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "caches": [audit_cache_dir(d) for d in TARGET_IMAGE_DIRS],
        "weights_sha256": audit_weights(),
        "confmix_git": audit_git(),
        "tmux_sessao_0_evidences": audit_tmux_log(),
        "ws2_system": audit_ws2_system(),
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "x", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
        fh.write("\n")

    print("OK: salvo em", OUT_PATH)
    for c in payload["caches"]:
        print(
            f"  cache {Path(c['images_dir']).parts[-3]}/{Path(c['images_dir']).parts[-1]}: "
            f"exists={c.get('exists')} hash_match={c.get('hash_match')} version_match={c.get('version_match')}"
        )


if __name__ == "__main__":
    main()
