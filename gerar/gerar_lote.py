"""Traducao DOLPHINS -> estilo nuScenes com SD 1.5 + ControlNet Canny (sem LoRA) em lote/shards.

Baseado 100% no pipeline de piloto_controlnet/gerar/gerar.py, adicionando apenas:
  - --src-dir para apontar a pasta source no servidor atual;
  - --sem-extras para omitir edges/ e comparacao/ na producao de 7.538 imgs;
  - flush=True nos logs e manifesto.csv (stem,seed,seconds,sha256,width,height).
Nunca sobrescreve imagens existentes.
"""
import argparse
import csv
import hashlib
import json
import os
import socket
import sys
import time
from pathlib import Path
import re

os.environ.setdefault("HF_HUB_OFFLINE", "1")  # pesos ja estao no cache; nada de rede

import cv2
import numpy as np
from PIL import Image, ImageDraw

SD_REPO = "stable-diffusion-v1-5/stable-diffusion-v1-5"
CN_REPO = "lllyasviel/control_v11p_sd15_canny"
SRC_DIR = Path("/home/andre/datasets/originals/dolphins3_vehicle/images/train")
HERE = Path(__file__).resolve().parent.parent

PROMPT = "dashcam photo of a city street, daytime, overcast sky, natural light, realistic, sharp focus"
NEGATIVE = "painting, cartoon, 3d render, blurry, low quality, text, watermark"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stems-file", type=Path, default=HERE / "amostra" / "calibracao.txt")
    p.add_argument("--src-dir", type=Path, default=SRC_DIR, help="diretorio das imagens source")
    p.add_argument("--n", type=int, default=0, help="usa so os N primeiros stems da lista (0 = todos)")
    p.add_argument("--scale", type=float, default=1.0, help="controlnet_conditioning_scale")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--width", type=int, default=1024)
    p.add_argument("--height", type=int, default=576)
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--guidance", type=float, default=7.5)
    p.add_argument("--seed-base", type=int, default=2026)
    p.add_argument("--canny-low", type=int, default=100)
    p.add_argument("--canny-high", type=int, default=200)
    p.add_argument("--prompt", default=PROMPT)
    p.add_argument("--negative", default=NEGATIVE)
    p.add_argument("--so-bordas", action="store_true")
    p.add_argument("--sem-extras", action="store_true", help="nao cria nem salva edges/ nem comparacao/")
    return p.parse_args()


def check_prompt(*texts):
    for t in texts:
        if re.search(r"\b(car|cars|vehicle|vehicles|truck|trucks|bus|buses)\b", t, re.I):
            raise SystemExit("ERRO: o prompt cita veiculo: {!r}".format(t))


def canny_rgb(src_path, w, h, lo, hi):
    img = Image.open(src_path).convert("RGB")
    img = img.resize((w, h), Image.LANCZOS)
    edges = cv2.Canny(np.asarray(img.convert("L")), lo, hi)
    return img, Image.fromarray(np.stack([edges] * 3, axis=-1))


def panel(src, edges, gen, path):
    w = 640
    h = int(w * src.height / src.width)
    tiles = [(src, "original (redimensionada)"), (edges, "Canny"), (gen, "SD+ControlNet")]
    sheet = Image.new("RGB", (w * len(tiles), h), "white")
    for i, (im, label) in enumerate(tiles):
        if im is None:
            continue
        sheet.paste(im.resize((w, h), Image.LANCZOS), (i * w, 0))
        ImageDraw.Draw(sheet).text((i * w + 6, 4), label, fill=(255, 255, 0))
    sheet.save(path)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    a = parse_args()
    check_prompt(a.prompt, a.negative)
    if a.width % 64 or a.height % 64:
        raise SystemExit("ERRO: largura e altura devem ser multiplos de 64")
    stems = [s.strip() for s in a.stems_file.read_text().split() if s.strip()]
    if a.n:
        stems = stems[: a.n]

    subdirs = ("images",) if a.sem_extras else ("images", "edges", "comparacao")
    for sub in subdirs:
        (a.out_dir / sub).mkdir(parents=True, exist_ok=True)

    pipe = None
    gpu_name = None
    if not a.so_bordas:
        import torch
        free, total = torch.cuda.mem_get_info()
        gpu_name = torch.cuda.get_device_name(0)
        print("GPU ({}): {:.1f} de {:.1f} GB livres".format(gpu_name, free / 1e9, total / 1e9), flush=True)
        if free < 7e9:
            raise SystemExit("ERRO: menos de 7 GB livres na GPU (compartilhada); abortando.")
        import diffusers
        from diffusers import ControlNetModel, StableDiffusionControlNetPipeline, UniPCMultistepScheduler
        cn = ControlNetModel.from_pretrained(CN_REPO, torch_dtype=torch.float16, variant="fp16")
        pipe = StableDiffusionControlNetPipeline.from_pretrained(
            SD_REPO,
            controlnet=cn,
            torch_dtype=torch.float16,
            variant="fp16",
            safety_checker=None,
            requires_safety_checker=False,
        )
        pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
        pipe.to("cuda")
        pipe.set_progress_bar_config(disable=True)
        torch.cuda.reset_peak_memory_stats()

    cfg = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()}
    cfg.update(
        hostname=socket.gethostname(),
        gpu_name=gpu_name,
        sd_repo=SD_REPO,
        controlnet_repo=CN_REPO,
        n_stems=len(stems),
        scheduler="UniPCMultistepScheduler",
        variante_pesos="fp16",
        safety_checker=None,
        canny_nota="Canny aplicado apos redimensionar para width x height (LANCZOS)",
    )
    if pipe is not None:
        import torch
        cfg.update(diffusers=diffusers.__version__, torch=torch.__version__)
    cfg_path = a.out_dir / ("config_bordas.json" if a.so_bordas else "config.json")
    if cfg_path.exists():
        print("AVISO: {} ja existe; nao sobrescrevo (config desta rodada nao salva)".format(cfg_path.name), flush=True)
    else:
        cfg_path.write_text(json.dumps(cfg, indent=1) + "\n")

    rows = []
    manifest_rows = []
    for i, stem in enumerate(stems):
        src_path = a.src_dir / (stem + ".png")
        g_path = a.out_dir / "images" / (stem + ".png")
        if g_path.exists() and not a.so_bordas:
            print("[{}/{}] {} ja existe; pulando".format(i + 1, len(stems), stem), flush=True)
            continue

        src, edges = canny_rgb(src_path, a.width, a.height, a.canny_low, a.canny_high)
        if not a.sem_extras:
            e_path = a.out_dir / "edges" / (stem + ".png")
            if not e_path.exists():
                edges.save(e_path)
        if a.so_bordas:
            print(
                "[{}/{}] {} bordas ok ({:.1f}% pixels de borda)".format(
                    i + 1, len(stems), stem, 100 * np.asarray(edges)[..., 0].astype(bool).mean()
                ),
                flush=True,
            )
            continue

        import torch
        seed = a.seed_base + int(stem)
        gen = torch.Generator("cuda").manual_seed(seed)
        t0 = time.time()
        out = pipe(
            a.prompt,
            negative_prompt=a.negative,
            image=edges,
            width=a.width,
            height=a.height,
            num_inference_steps=a.steps,
            guidance_scale=a.guidance,
            controlnet_conditioning_scale=a.scale,
            generator=gen,
        ).images[0]
        torch.cuda.synchronize()
        dt = time.time() - t0
        out.save(g_path)
        if not a.sem_extras:
            panel(src, edges, out, a.out_dir / "comparacao" / (stem + ".png"))
        digest = sha256_file(g_path)
        rows.append((stem, seed, round(dt, 2)))
        manifest_rows.append((stem, seed, round(dt, 2), digest, out.width, out.height))
        print(
            "[{}/{}] {} {:.2f}s{}".format(i + 1, len(stems), stem, dt, "  (inclui aquecimento)" if i == 0 else ""),
            flush=True,
        )

    if rows:
        import torch
        with open(a.out_dir / "tempos.csv", "a", newline="") as f:
            w = csv.writer(f)
            for r in rows:
                w.writerow(r)
        man_path = a.out_dir / "manifesto.csv"
        write_header = not man_path.exists()
        with open(man_path, "a", newline="") as f:
            w = csv.writer(f)
            if write_header:
                w.writerow(["stem", "seed", "seconds", "sha256", "width", "height"])
            for r in manifest_rows:
                w.writerow(r)
        print(
            "pico de VRAM: {:.2f} GB | media sem a 1a: {:.2f}s/img".format(
                torch.cuda.max_memory_allocated() / 1e9,
                np.mean([r[2] for r in rows[1:]]) if len(rows) > 1 else rows[0][2],
            ),
            flush=True,
        )
    print("saidas em", a.out_dir, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
