"""Gera figura analitica vetorial (PDF + PNG preview) lendo exclusivamente os JSONs verificados."""
import json
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


OUT_BASE = Path("/home/andre/workspace_uda/piloto_controlnet/out")
REAV_DIR = OUT_BASE / "reavaliacao_map"
EXP_SOBR = Path("/home/andre/exp_sobrevivencia/out")
FIG_PDF = Path("/home/andre/workspace_uda/relatorio_overleaf/figs/analysis_results.pdf")
FIG_PNG = Path("/home/andre/workspace_uda/tmp/analysis_results_preview.png")


def load_data():
    nusc_base = json.loads((REAV_DIR / "dolph2nusc_tres_protocolos.json").read_text())
    city_base = json.loads((REAV_DIR / "dolph2city_tres_protocolos.json").read_text())
    nusc_novos = json.loads((REAV_DIR / "dolph2nusc_novos_3_last.json").read_text())["runs"]
    nusc_finais = json.loads((REAV_DIR / "dolph2nusc_finais_8_last.json").read_text())["runs"]
    nusc_sd = json.loads((REAV_DIR / "dolph2nusc_sd_cons2_r123_last.json").read_text())["runs"]

    city_r1 = json.loads((REAV_DIR / "dolph2city_sd_r1_last.json").read_text())
    city_r23 = json.loads((REAV_DIR / "dolph2city_sd_r23_last.json").read_text())["runs"]

    sz_base = json.loads((REAV_DIR / "dolph2nusc_ap_por_tamanho.json").read_text())
    sz_sd = json.loads((REAV_DIR / "dolph2nusc_sd_cons2_r123_ap_por_tamanho.json").read_text())
    sz_finais = json.loads((REAV_DIR / "dolph2nusc_finais_8_ap_por_tamanho.json").read_text())["runs"]

    surv_sd = json.loads((OUT_BASE / "sd_full_s1.0_juiz/results.json").read_text())
    surv_cg_nusc = json.loads((EXP_SOBR / "dolphins2nuscenes/results.json").read_text())
    surv_cg_city = json.loads((EXP_SOBR / "dolphins2cityscapes/results.json").read_text())

    cg_nusc_runs = [r["completo"]["mAP_0_5"] for r in nusc_base["groups"]["CONS2_dolph2nusc"]["runs"]]
    cg_city_runs = [r["completo"]["mAP_0_5"] for r in city_base["groups"]["CONS2_dolph2city"]["runs"]]
    sd_nusc_runs = [
        nusc_sd[f"SD_CONS2_dolph2nusc_r{i}_last"]["completo"]["mAP_0_5"] for i in (1, 2, 3)
    ]
    sd_city_runs = [
        city_r1["completo"]["mAP_0_5"],
        city_r23["SD_CONS2_dolph2city_r2_last"]["completo"]["mAP_0_5"],
        city_r23["SD_CONS2_dolph2city_r3_last"]["completo"]["mAP_0_5"],
    ]

    confmix_nusc = statistics.mean([
        nusc_novos["FULL_confmix_dolphins2nuscenes_last"]["completo"]["mAP_0_5"],
        nusc_finais["FULL_confmix_dolphins2nuscenes_r2_last"]["completo"]["mAP_0_5"],
    ])
    confmix_city = city_base["groups"]["FULL_confmix_dolphins2cityscapes"]["summary"]["completo"]["mean_mAP_0_5"]

    surv_cg_nusc_rate = 100.0 * surv_cg_nusc["main"]["rates"]["survival_rate"]
    surv_cg_city_rate = 100.0 * surv_cg_city["main"]["rates"]["survival_rate"]

    bins = ("small", "medium", "large")
    delta_surv = [
        100.0 * (
            surv_sd["main"]["strata_by_area"][b]["rates"]["survival_rate"]
            - surv_cg_nusc["main"]["strata_by_area"][b]["rates"]["survival_rate"]
        )
        for b in bins
    ]

    cg_dist_sz = sz_base["group_summary"]["ConfMix-Distill (CycleGAN)"]["completo"]
    sd_dist_sz = sz_sd["group_summary"]["extra"]["completo"]
    delta_distill = [
        100.0 * (sd_dist_sz[b]["mean_AP_0_5"] - cg_dist_sz[b]["mean_AP_0_5"])
        for b in bins
    ]
    sd_dist_r12 = [
        statistics.mean([
            sz_sd["runs"]["SD_CONS2_dolph2nusc_r1_last"]["completo"][b]["AP_0_5_bin_filtered"],
            sz_sd["runs"]["SD_CONS2_dolph2nusc_r2_last"]["completo"][b]["AP_0_5_bin_filtered"],
        ])
        for b in bins
    ]
    cg_dist_r12 = [
        statistics.mean([
            sz_base["runs"]["CONS2_dolph2nusc"]["completo"][b]["AP_0_5_bin_filtered"],
            sz_base["runs"]["CONS2_dolph2nusc2"]["completo"][b]["AP_0_5_bin_filtered"],
        ])
        for b in bins
    ]
    delta_distill_r12 = [
        100.0 * (sd_dist_r12[i] - cg_dist_r12[i])
        for i in range(3)
    ]

    sd_to_runs = [
        sz_base["runs"]["SD_transonly_dolph2nusc2_last"]["completo"],
        sz_finais["SD_transonly_dolph2nusc_r2_last"]["completo"],
    ]
    cg_full_runs = [
        sz_finais[f"CycleGAN_full_transonly_r{i}_last"]["completo"] for i in (1, 2, 3)
    ]
    delta_transonly = [
        100.0 * (
            statistics.mean([r[b]["AP_0_5_bin_filtered"] for r in sd_to_runs])
            - statistics.mean([r[b]["AP_0_5_bin_filtered"] for r in cg_full_runs])
        )
        for b in bins
    ]

    return {
        "cg_nusc_runs": cg_nusc_runs,
        "cg_city_runs": cg_city_runs,
        "sd_nusc_runs": sd_nusc_runs,
        "sd_city_runs": sd_city_runs,
        "confmix_nusc": confmix_nusc,
        "confmix_city": confmix_city,
        "surv_cg_nusc_rate": surv_cg_nusc_rate,
        "surv_cg_city_rate": surv_cg_city_rate,
        "delta_surv": delta_surv,
        "delta_distill": delta_distill,
        "delta_distill_r12": delta_distill_r12,
        "delta_transonly": delta_transonly,
    }


def make_figure(d):
    plt.rcParams.update({
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "DejaVu Sans",
        "font.size": 8.4,
        "axes.titlesize": 9.3,
        "axes.labelsize": 8.4,
        "xtick.labelsize": 7.9,
        "ytick.labelsize": 7.9,
        "legend.fontsize": 7.1,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.25), gridspec_kw={"width_ratios": [1.0, 1.12]})
    fig.subplots_adjust(wspace=0.26, top=0.71)

    xs = np.array([0.0, 1.0])
    cg_means = [statistics.mean(d["cg_nusc_runs"]), statistics.mean(d["cg_city_runs"])]
    cg_sds = [statistics.stdev(d["cg_nusc_runs"]), statistics.stdev(d["cg_city_runs"])]
    sd_means = [statistics.mean(d["sd_nusc_runs"]), statistics.mean(d["sd_city_runs"])]
    sd_sds = [statistics.stdev(d["sd_nusc_runs"]), statistics.stdev(d["sd_city_runs"])]
    sd_r12_mean = statistics.mean(d["sd_nusc_runs"][:2])

    c_cg = "#1f4e79"
    c_sd = "#d95f02"
    c_cm = "#4d4d4d"

    ax1.errorbar(
        xs - 0.04, cg_means, yerr=cg_sds, fmt="s-", color=c_cg, lw=1.8, ms=6.0,
        capsize=3.5, elinewidth=1.2, zorder=4, label="Distill + CycleGAN (n=3)"
    )
    ax1.errorbar(
        xs + 0.04, sd_means, yerr=sd_sds, fmt="o-", color=c_sd, lw=1.8, ms=6.0,
        capsize=3.5, elinewidth=1.2, zorder=4, label="Distill + SD s=1.0 (n=3)"
    )

    cg_jit_r12 = [-0.125, -0.095]
    for idx, val in enumerate(d["cg_nusc_runs"][:2]):
        ax1.scatter(0.0 + cg_jit_r12[idx], val, color=c_cg, s=20, alpha=0.85, marker="s", zorder=5)
    ax1.scatter(
        0.0 - 0.145, d["cg_nusc_runs"][2], facecolor="white", edgecolor=c_cg, lw=1.5,
        s=34, marker="s", zorder=6, label="CG r3 (37k FP)"
    )
    cg_r12_mean = statistics.mean(d["cg_nusc_runs"][:2])
    ax1.scatter(
        -0.04, cg_r12_mean, facecolor="white", edgecolor=c_cg, lw=1.3,
        s=32, marker="D", zorder=6, label=f"r1-r2 mean (CG {cg_r12_mean:.3f}, SD {sd_r12_mean:.3f})"
    )
    for idx, val in enumerate(d["cg_city_runs"]):
        ax1.scatter(1.0 + cg_jit_r12[idx % 2] - (0.04 if idx == 2 else 0.0), val, color=c_cg, s=20, alpha=0.85, marker="s", zorder=5)

    sd_jit_nusc = [0.115, 0.15]
    for idx, val in enumerate(d["sd_nusc_runs"][:2]):
        ax1.scatter(0.0 + sd_jit_nusc[idx], val, color=c_sd, s=22, alpha=0.9, marker="o", zorder=5)
    ax1.scatter(
        0.0 + 0.125, d["sd_nusc_runs"][2], facecolor="white", edgecolor=c_sd, lw=1.5,
        s=34, marker="o", zorder=6, label="SD r3 (collapse, 35k FP)"
    )
    ax1.scatter(
        0.04, sd_r12_mean, facecolor="white", edgecolor=c_sd, lw=1.3,
        s=32, marker="D", zorder=6
    )
    sd_jit_city = [0.115, 0.15, 0.13]
    for idx, val in enumerate(d["sd_city_runs"]):
        ax1.scatter(1.0 + sd_jit_city[idx], val, color=c_sd, s=22, alpha=0.9, marker="o", zorder=5)

    ax1.plot([-0.23, 0.19], [d["confmix_nusc"], d["confmix_nusc"]], ls="--", lw=1.3, color=c_cm, zorder=3, label="ConfMix pure (no trans.)")
    ax1.plot([0.77, 1.21], [d["confmix_city"], d["confmix_city"]], ls="--", lw=1.3, color=c_cm, zorder=3)
    ax1.text(-0.22, d["confmix_nusc"] + 0.005, f"ConfMix {d['confmix_nusc']:.3f}", fontsize=6.9, color=c_cm)
    ax1.text(0.91, d["confmix_city"] + 0.005, f"ConfMix {d['confmix_city']:.3f}", fontsize=6.9, color=c_cm)

    ax1.text(-0.10, cg_means[0] - 0.032, f"{cg_means[0]:.3f}", color=c_cg, ha="center", fontweight="bold", fontsize=7.6)
    ax1.text(-0.175, d["cg_nusc_runs"][2], f"r3={d['cg_nusc_runs'][2]:.3f}", color=c_cg, ha="right", va="center", fontsize=6.8)
    ax1.text(0.95, cg_means[1] + 0.014, f"{cg_means[1]:.3f}", color=c_cg, ha="center", fontweight="bold", fontsize=7.6)
    ax1.text(0.11, sd_means[0] - 0.015, f"{sd_means[0]:.3f}", color=c_sd, ha="left", fontweight="bold", fontsize=7.6)
    ax1.text(1.05, sd_means[1] - 0.019, f"{sd_means[1]:.3f}", color=c_sd, ha="center", fontweight="bold", fontsize=7.6)
    ax1.text(0.16, d["sd_nusc_runs"][2], f"r3={d['sd_nusc_runs'][2]:.3f}", color=c_sd, fontsize=7.0, va="center")

    did_pp = 100.0 * ((sd_means[0] - cg_means[0]) - (sd_means[1] - cg_means[1]))
    did_sym_pp = 100.0 * ((sd_r12_mean - cg_r12_mean) - (sd_means[1] - cg_means[1]))
    ax1.text(
        0.50, 0.254,
        f"Comparable drop (no LoRA):\n"
        f"nuSc: {100*(sd_means[0]-cg_means[0]):+.1f} p.p. (r1-r2 sym.: {100*(sd_r12_mean-cg_r12_mean):+.1f})\n"
        f"City: {100*(sd_means[1]-cg_means[1]):+.1f} p.p.\n"
        f"DiD = {did_pp:+.1f} p.p. (r1-r2 sym.: {did_sym_pp:+.1f})",
        ha="center", va="center", fontsize=6.4,
        bbox=dict(boxstyle="round,pad=0.30", fc="#f8f9fa", ec="#cccccc", lw=0.8)
    )

    ax1.set_xticks(xs)
    ax1.set_xticklabels([
        f"nuScenes\n(CycleGAN surv. {d['surv_cg_nusc_rate']:.1f}%)",
        f"Cityscapes (ctrl)\n(CycleGAN surv. {d['surv_cg_city_rate']:.1f}%)",
    ])
    ax1.set_xlim(-0.45, 1.32)
    ax1.set_ylim(0.12, 0.325)
    ax1.set_ylabel("Validation mAP@0.5 (complete protocol)")
    ax1.set_title(r"(a) $2\times 2$ Translator $\times$ Target (ConfMix-Distill)", pad=58)
    ax1.grid(axis="y", ls=":", alpha=0.5)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2,
        frameon=True, framealpha=0.95, edgecolor="#dddddd", columnspacing=0.9
    )

    x_idx = np.arange(3)
    width = 0.25
    b1 = ax2.bar(x_idx - width, d["delta_surv"], width, color="#1b9e77", label=r"$\Delta$ Survival (1920x1080 src)")
    b2 = ax2.bar(x_idx, d["delta_distill"], width, color=c_sd, label=r"$\Delta$ AP@0.5 Distill (n=3)")
    b3 = ax2.bar(x_idx + width, d["delta_transonly"], width, color="#7570b3", label=r"$\Delta$ AP@0.5 Trans.-Only")

    ax2.scatter(
        x_idx, d["delta_distill_r12"], facecolor="white", edgecolor="#7f2704",
        lw=1.3, s=28, marker="D", zorder=6, label=r"$\Delta$ AP@0.5 Distill (r1-r2 sym.)"
    )

    ax2.axhline(0.0, color="#333333", lw=0.9)

    for b_idx, bars in enumerate((b1, b2, b3)):
        for i, bar in enumerate(bars):
            h = bar.get_height()
            txt = f"{h:+.1f}"
            if abs(h) < 0.05:
                txt = "0.0"
            if h >= 0:
                ax2.text(
                    bar.get_x() + bar.get_width() / 2.0, h + 0.9,
                    txt, ha="center", va="bottom", fontsize=6.9, fontweight="bold"
                )
            else:
                if b_idx == 1 and i == 2:
                    extra = -2.8
                elif b_idx == 1 and i == 0:
                    extra = -2.1
                else:
                    extra = -0.9
                ax2.text(
                    bar.get_x() + bar.get_width() / 2.0, h + extra,
                    txt, ha="center", va="top", fontsize=6.9, fontweight="bold"
                )

    ax2.set_xticks(x_idx)
    ax2.set_xticklabels([r"Small" "\n" r"($<32^2$ px)", r"Medium" "\n" r"($32^2$–$96^2$ px)", r"Large" "\n" r"($>96^2$ px)"])
    ax2.set_ylim(-18.5, 42.5)
    ax2.set_ylabel("Delta (SD s=1.0 minus CycleGAN) [p.p.]")
    ax2.set_title("(b) Size-Stratified Dissociation (src surv. vs. nuSc. AP)", pad=58)
    ax2.grid(axis="y", ls=":", alpha=0.5)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2,
        frameon=True, framealpha=0.95, edgecolor="#dddddd", columnspacing=0.9
    )

    FIG_PDF.parent.mkdir(parents=True, exist_ok=True)
    FIG_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_PDF, bbox_inches="tight", dpi=300)
    fig.savefig(FIG_PNG, bbox_inches="tight", dpi=200)
    plt.close(fig)
    print("OK generated:", FIG_PDF, FIG_PDF.stat().st_size, "bytes")


if __name__ == "__main__":
    data = load_data()
    make_figure(data)
