#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generate Fig. (sylvester_theory.pdf):
  a) Closed-form Macro-LOO learned 6-view simplex weights (Part A & B vs. Fixed heuristic)
  b) Ontology-coupled Sylvester propagation on zero-positive & unseen cross-museum attributes
  c) Bayes Log-Odds inverse calibration (ECE % before vs. after across frequency strata)

Uses exact Morandi palette + Times New Roman / STIX vector font embedding matching all other manuscript figures.
"""

import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("/Users/gexxyy/zyDC/yunjin-ml-paper")
SRC = ROOT / "paper" / "revised" / "source_data"
FIG = ROOT / "paper" / "revised" / "figures"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.edgecolor": "#4A4A4A",
    "axes.linewidth": 0.75,
    "xtick.color": "#333333",
    "ytick.color": "#333333",
    "text.color": "#222222",
    "axes.spines.top": False,
    "axes.spines.right": False,
})

# Morandi cohesive palette matching existing figures
C_FIXED = "#8E9AAF"
C_KL_A  = "#2B6A7A"
C_KL_B  = "#5B8E7D"
C_ZERO  = "#C27D56"
C_RAW   = "#C48B8B"
C_CAL   = "#2B6A7A"


def main():
    # Load learned weights
    w_rows = list(csv.DictReader(open(SRC / "exp_sylvester_weights.csv")))
    views = ["G", "M", "T", "H", "Ch", "GxG"]
    v_labels = [r"$G$", r"$M$", r"$T$", r"$H$", r"$C_h$", r"$G{\odot}G$"]
    fixed_w = [0.30, 0.20, 0.15, 0.10, 0.10, 0.15]

    def mean_sd(part, var):
        sub = [r for r in w_rows if r["partition"] == part and r["variant"] == var]
        means = [np.mean([float(r[f"w_{v}"]) for r in sub]) for v in views]
        sds = [np.std([float(r[f"w_{v}"]) for r in sub], ddof=1) for v in views]
        return np.array(means), np.array(sds)

    m_kl_a, s_kl_a = mean_sd("A", "eta_0.005")
    m_kl_b, s_kl_b = mean_sd("B", "eta_0.005")
    m_0_a, s_0_a   = mean_sd("A", "eta_0")

    # Load cross-museum unseen propagation
    cm_rows = list(csv.DictReader(open(SRC / "exp_sylvester_cross_museum.csv")))
    lgs = [float(r["lambda_g"]) for r in cm_rows]
    unseen_map = [float(r["unseen3_mAP"]) for r in cm_rows]
    gold_ap = [eval(r["unseen_per_class"])[2] for r in cm_rows]

    # Load calibration metrics
    cal_rows = list(csv.DictReader(open(SRC / "exp_calibration_proof.csv")))
    strata = ["All", "Head", "Medium", "Tail"]
    ece_raw_a = [float(next(r["ECE_raw_pct"] for r in cal_rows if r["partition"] == "A" and r["stratum"] == s)) for s in strata]
    ece_cal_a = [float(next(r["ECE_cal_pct"] for r in cal_rows if r["partition"] == "A" and r["stratum"] == s)) for s in strata]
    ece_raw_b = [float(next(r["ECE_raw_pct"] for r in cal_rows if r["partition"] == "B" and r["stratum"] == s)) for s in strata]
    ece_cal_b = [float(next(r["ECE_cal_pct"] for r in cal_rows if r["partition"] == "B" and r["stratum"] == s)) for s in strata]

    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.35), gridspec_kw={"width_ratios": [1.28, 1.0, 1.05]})
    plt.subplots_adjust(left=0.065, right=0.985, top=0.80, bottom=0.22, wspace=0.33)

    # Panel a: Learned LOO Multi-View Weights
    ax = axes[0]
    x = np.arange(len(views))
    bw = 0.24
    ax.bar(x - bw, fixed_w, bw, color=C_FIXED, alpha=0.85, label="Fixed heuristic")
    ax.bar(x, m_kl_a, bw, yerr=s_kl_a, capsize=1.5, error_kw={"lw": 0.6}, color=C_KL_A, label=r"KL-LOO (Part. A)")
    ax.bar(x + bw, m_kl_b, bw, yerr=s_kl_b, capsize=1.5, error_kw={"lw": 0.6}, color=C_KL_B, label=r"KL-LOO (Part. B)")
    ax.set_xticks(x)
    ax.set_xticklabels(v_labels, fontsize=7.5)
    ax.set_ylabel("Simplex weight $w_m$", fontsize=8)
    ax.set_ylim(0, 0.45)
    ax.set_yticks([0.0, 0.1, 0.2, 0.3, 0.4])
    ax.tick_params(axis="y", labelsize=7.2)
    ax.grid(axis="y", linestyle=":", linewidth=0.5, alpha=0.55)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=6.4, loc="upper left", handlelength=1.1, labelspacing=0.25)
    ax.text(-0.16, 1.13, "a", transform=ax.transAxes, fontsize=9.5, fontweight="bold", va="top")
    ax.text(-0.07, 1.13, "Closed-form Macro-LOO view weights", transform=ax.transAxes, fontsize=7.6, fontweight="bold", va="top")
    ax.annotate(r"$\approx 0.30$ auto-peak", xy=(5 + 0.05, 0.335), xytext=(2.85, 0.395),
                fontsize=6.3, color="#1D4E5A",
                arrowprops=dict(arrowstyle="->", lw=0.6, color="#1D4E5A"))

    # Panel b: Ontology Diffusion Unseen-Attribute Propagation (CMA -> AIC)
    ax = axes[1]
    x_pos = np.arange(len(lgs))
    ax.plot(x_pos, unseen_map, "-o", color=C_KL_A, lw=1.4, ms=4.2, label="Unseen-3 mAP")
    ax.plot(x_pos, gold_ap, "--s", color=C_ZERO, lw=1.2, ms=3.8, label="Spun gold thread AP")
    ax.axhline(8.92, color="#888888", ls=":", lw=0.8)
    ax.text(0.08, 6.2, "Chance (8.92%)", fontsize=6.2, color="#666666")
    ax.annotate("+3.95 pp", xy=(4, 12.87), xytext=(2.45, 16.5),
                fontsize=6.5, fontweight="bold", color=C_KL_A,
                arrowprops=dict(arrowstyle="->", lw=0.6, color=C_KL_A))
    ax.annotate("+11.78 pp", xy=(4, 31.21), xytext=(1.75, 32.5),
                fontsize=6.5, fontweight="bold", color=C_ZERO,
                arrowprops=dict(arrowstyle="->", lw=0.6, color=C_ZERO))
    ax.set_xticks(x_pos)
    ax.set_xticklabels([f"{g:g}" for g in lgs], fontsize=7.3)
    ax.set_xlabel(r"Ontology coupling $\lambda_G$", fontsize=7.8)
    ax.set_ylabel("Target AP / mAP (%)", fontsize=8)
    ax.set_ylim(4, 36.5)
    ax.tick_params(axis="y", labelsize=7.2)
    ax.grid(axis="y", linestyle=":", linewidth=0.5, alpha=0.55)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=6.3, loc="center right", bbox_to_anchor=(1.0, 0.62), handlelength=1.4)
    ax.text(-0.20, 1.13, "b", transform=ax.transAxes, fontsize=9.5, fontweight="bold", va="top")
    ax.text(-0.10, 1.13, r"Unseen propagation (CMA$\to$AIC)", transform=ax.transAxes, fontsize=7.5, fontweight="bold", va="top")

    # Panel c: Bayes Log-Odds Calibration ECE Reduction
    ax = axes[2]
    xs = np.arange(len(strata))
    w2 = 0.32
    # Plot Part A bars + Part B diamond markers for compact clarity across both partitions!
    ax.bar(xs - w2 / 2, ece_raw_a, w2, color=C_RAW, alpha=0.88, label="Raw THMA (Part. A)")
    ax.bar(xs + w2 / 2, ece_cal_a, w2, color=C_CAL, alpha=0.92, label="Calibrated (Part. A)")
    ax.scatter(xs - w2 / 2, ece_raw_b, marker="D", s=16, color="#7A3E3E", zorder=5, label="Raw (Part. B)")
    ax.scatter(xs + w2 / 2, ece_cal_b, marker="D", s=16, color="#163F4A", zorder=5, label="Calibrated (Part. B)")
    for idx_s, (lbl, y_top) in [(0, ("-31%", 4.95)), (2, ("-51%", 3.55))]:
        ax.text(idx_s + w2 / 2 + 0.06, y_top, lbl, ha="center", va="bottom",
                fontsize=6.4, fontweight="bold", color=C_CAL)
    ax.set_xticks(xs)
    ax.set_xticklabels(strata, fontsize=7.5)
    ax.set_xlabel("Frequency stratum", fontsize=7.8)
    ax.set_ylabel("ECE (%, lower better)", fontsize=8)
    ax.set_ylim(0, 12.2)
    ax.set_yticks([0, 2, 4, 6, 8, 10])
    ax.tick_params(axis="y", labelsize=7.2)
    ax.grid(axis="y", linestyle=":", linewidth=0.5, alpha=0.55)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=5.8, loc="upper center", bbox_to_anchor=(0.54, 1.02),
              ncol=2, columnspacing=0.65, handlelength=0.85, labelspacing=0.2)
    ax.text(-0.18, 1.13, "c", transform=ax.transAxes, fontsize=9.5, fontweight="bold", va="top")
    ax.text(-0.08, 1.13, "Bayes log-odds calibration", transform=ax.transAxes, fontsize=7.6, fontweight="bold", va="top")

    out_pdf = FIG / "sylvester_theory.pdf"
    out_png = Path("/Users/gexxyy/.gemini/antigravity/brain/b388bae7-7e3e-40ee-9a5b-152e49892649/scratch/sylvester_theory_preview.png")
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(out_png, dpi=220, bbox_inches="tight", pad_inches=0.04)
    print("Saved:", out_pdf, "and preview:", out_png)


if __name__ == "__main__":
    main()
