"""Comparacao pareada SD vs CycleGAN (sobrevivencia), caixa a caixa. Somente CPU.

Uso: pareado.py <out_dir_do_juiz_sd>   (ex.: out/sd_aval_s1.0)
Pareia por (stem, gt_index) com o per_gt.csv do CycleGAN em exp_sobrevivencia (mesma colecao
dolphins3_vehicle). Denominador comum: GTs verificados no source. Reporta McNemar exato,
IC Wilson e bootstrap por imagem (as caixas de uma imagem nao sao independentes).
"""
import csv
import math
import sys
from pathlib import Path

import numpy as np

CG = Path("/home/andre/exp_sobrevivencia/out/dolphins2nuscenes/per_gt.csv")


def load(p):
    return {(r["stem"], r["gt_index"]): r for r in csv.DictReader(open(p, newline=""))}


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def main(out_dir):
    sd = load(Path(out_dir) / "per_gt.csv")
    cg_all = load(CG)
    missing = [k for k in sd if k not in cg_all]
    assert not missing, "GTs sem par no CycleGAN: {}".format(len(missing))
    cg = {k: cg_all[k] for k in sd}
    assert all(sd[k]["matched_source"] == cg[k]["matched_source"] for k in sd), "lado source difere"
    ver = [k for k in sd if sd[k]["matched_source"] == "True"]
    s = {k: sd[k]["fate"] == "survived" for k in ver}
    c = {k: cg[k]["fate"] == "survived" for k in ver}
    n = len(ver)
    both = sum(s[k] and c[k] for k in ver)
    only_sd = sum(s[k] and not c[k] for k in ver)
    only_cg = sum(c[k] and not s[k] for k in ver)
    neither = n - both - only_sd - only_cg
    d = only_sd + only_cg
    p = min(1.0, 2 * sum(math.comb(d, i) for i in range(min(only_sd, only_cg) + 1)) / 2 ** d) if d else 1.0
    ksd, kcg = sum(s.values()), sum(c.values())
    print("GTs: {} | verificados no source: {}".format(len(sd), n))
    print("SD       : {}/{} = {:.4f}  Wilson [{:.3f}, {:.3f}]".format(ksd, n, ksd / n, *wilson(ksd, n)))
    print("CycleGAN : {}/{} = {:.4f}  Wilson [{:.3f}, {:.3f}]".format(kcg, n, kcg / n, *wilson(kcg, n)))
    print("pareado  : ambos {} | so SD {} | so CycleGAN {} | nenhum {} | McNemar exato p = {:.4g}".format(
        both, only_sd, only_cg, neither, p))
    stems = sorted({k[0] for k in ver})
    idx = {st: i for i, st in enumerate(stems)}
    m = np.zeros((len(stems), 3))
    for k in ver:
        m[idx[k[0]]] += (1, s[k], c[k])
    rng = np.random.RandomState(2026)
    diffs = []
    for _ in range(5000):
        t = m[rng.randint(0, len(stems), len(stems))].sum(axis=0)
        diffs.append((t[1] - t[2]) / t[0])
    print("dif. de sobrevivencia SD - CycleGAN: {:+.4f}  bootstrap por imagem 95% [{:+.3f}, {:+.3f}] ({} imagens)".format(
        (ksd - kcg) / n, np.percentile(diffs, 2.5), np.percentile(diffs, 97.5), len(stems)))
    for b in ("small", "medium", "large"):
        v = [k for k in ver if sd[k]["area_bin"] == b]
        if v:
            print("  {:6s} verif {:4d} | SD {:.3f} | CycleGAN {:.3f}".format(
                b, len(v), sum(s[k] for k in v) / len(v), sum(c[k] for k in v) / len(v)))
    res_sd = sum(sd[k]["fate"] == "resurrected" for k in sd)
    res_cg = sum(cg[k]["fate"] == "resurrected" for k in sd)
    print("ressuscitadas: SD {} | CycleGAN {} (de {} GTs nao verificados no source)".format(res_sd, res_cg, len(sd) - n))


if __name__ == "__main__":
    main(sys.argv[1])
