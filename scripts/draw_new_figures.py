#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generate upgraded `sensitivity` and new `longtail_bootstrap` & `cross_museum` figures
using the `nature-figure` visual contract:
  - 100% Times New Roman + STIXGeneral math typography (pdf.fonttype=42, svg.fonttype='none')
  - Strict `require_matplotlib_panel_alignment(tolerance_pt=1.5)` gate
  - Restrained Nature palette, zero collisions, direct annotations
"""

import csv
import sys
from pathlib import Path
import numpy as np

import matplotlib as mpl
mpl.use("Agg")
from matplotlib import font_manager as fm, pyplot as plt
from matplotlib.lines import Line2D

BASE_DIR = Path(__file__).resolve().parent.parent  # paper/revised/
DATA_DIR = BASE_DIR / "source_data"
OUT_DIR = BASE_DIR / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

NATURE_SCRIPTS = Path("/Users/gexxyy/.gemini/config/skills/nature-figure/scripts")
if NATURE_SCRIPTS.exists():
    sys.path.insert(0, str(NATURE_SCRIPTS))
    from audit_panel_alignment import require_matplotlib_panel_alignment
else:
    require_matplotlib_panel_alignment = None

TEAL = "#2E8285"
TEAL_DARK = "#195254"
BLUE_MAIN = "#245C94"
BLUE_DARK = "#11375E"
RED_ACCENT = "#B64342"
AMBER = "#C27D2E"
SLATE = "#7A8B99"
INK = "#1E252B"
MUTED = "#59656F"
SPINE = "#333A40"
GRID = "#E5E9EC"


def apply_nature_tnr_style():
    for w in ("normal", "bold"):
        fm.findfont(fm.FontProperties(family="Times New Roman", weight=w), fallback_to_default=False)
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman"],
        "mathtext.fontset": "stix",
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": 8.0,
        "axes.labelsize": 8.2,
        "axes.titlesize": 8.8,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": True,
        "axes.spines.bottom": True,
        "axes.edgecolor": SPINE,
        "axes.linewidth": 0.72,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "xtick.major.size": 2.6,
        "ytick.major.size": 2.6,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "text.color": INK,
        "axes.labelcolor": INK,
        "legend.frameon": False,
        "axes.unicode_minus": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
    })


def read_csv(name):
    with open(DATA_DIR / f"{name}.csv", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def save_pub(fig, name, check_alignment=True):
    if check_alignment and require_matplotlib_panel_alignment is not None:
        qa = BASE_DIR / ".qa"
        qa.mkdir(exist_ok=True)
        require_matplotlib_panel_alignment(
            fig,
            json_out=str(qa / f"{name}.alignment.json"),
            overlay_svg=str(qa / f"{name}.alignment.svg"),
            tolerance_pt=1.5,
            gutter_tolerance_pt=1.5,
            strict=True,
        )
    fig.savefig(OUT_DIR / f"{name}.pdf")
    fig.savefig(OUT_DIR / f"{name}.svg")
    fig.savefig(OUT_DIR / f"{name}.png", dpi=400)
    fig.savefig(OUT_DIR / f"{name}.tiff", dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)
    print(f"Saved {name}.{{pdf,svg,png,tiff}} -> {OUT_DIR}")


def make_sensitivity_v2():
    """Upgraded Fig. 3: Full 12-point alpha frontier + Val-selected alpha* + lambda stability."""
    apply_nature_tnr_style()
    a_rows = read_csv("exp1_alpha_grid")
    adapt_rows = read_csv("exp1_adaptive_fusion")
    lam_rows = read_csv("kernel_lambda_sweep")

    fig, axes = plt.subplots(1, 2, figsize=(7.08, 2.75))
    fig.subplots_adjust(left=0.088, right=0.985, top=0.79, bottom=0.185, wspace=0.24)

    # Panel a: 12-point alpha sweep + leak-free Val-selected horizontal/star markers
    ax = axes[0]
    ax.set_axisbelow(True)
    for gy in (46.0, 47.0, 48.0, 49.0):
        ax.axhline(gy, color=GRID, linewidth=0.55, zorder=0)

    ax.plot([0.50, 0.50], [45.0, 49.45], color="#C8D2DA", lw=0.85, ls=(0, (3, 2.2)), zorder=1)
    ax.text(0.54, 49.62, "Default (0.50)", ha="left", va="bottom", fontsize=6.6, color=MUTED, zorder=6)

    for part, col, mk in [("A", TEAL, "o"), ("B", BLUE_MAIN, "s")]:
        xs = np.array([float(r["alpha"]) for r in a_rows if r["partition"] == part])
        ys = np.array([float(r["mAP"]) for r in a_rows if r["partition"] == part])
        ax.plot(xs, ys, color=col, lw=1.65, marker=mk, ms=4.0,
                mfc=col, mec="white", mew=0.55, zorder=4)
        val_r = [r for r in adapt_rows if r["partition"] == part and r["method"] == "val_global_alpha"][0]
        val_m = float(val_r["mAP"])
        x_star = 0.32 if part == "A" else 0.34
        ax.scatter([x_star], [val_m], marker="*", s=88, facecolor=RED_ACCENT,
                   edgecolor="white", linewidth=0.55, zorder=7)
        if part == "A":
            ax.text(0.22, 46.78, f"Val-α*: {val_m:.2f}%", ha="center", va="top",
                    fontsize=6.9, fontweight="bold", color=TEAL_DARK, zorder=7)
        else:
            ax.text(0.24, 49.62, f"Peak: 49.40%", ha="center", va="bottom",
                    fontsize=6.8, fontweight="bold", color=BLUE_DARK, zorder=7)

    ax.set_xlim(-0.06, 1.06)
    ax.set_ylim(45.0, 50.35)
    ax.set_xticks([0.0, 0.25, 0.50, 0.75, 1.0])
    ax.set_xticklabels(["0.00\n(Ridge)", "0.25", "0.50", "0.75", "1.00\n(THMA)"])
    ax.set_yticks([46, 47, 48, 49, 50])
    ax.set_xlabel(r"Neural fusion weight $\alpha$", labelpad=3)
    ax.set_ylabel("Five-fold macro mAP (%)", labelpad=4)
    ax.text(-0.02, 1.07, "a", transform=ax.transAxes, fontsize=9.6, fontweight="bold", color=INK, ha="left", va="bottom")
    ax.text(0.055, 1.07, "Fusion weight frontier (12-point grid)", transform=ax.transAxes,
            fontsize=8.6, fontweight="bold", color=INK, ha="left", va="bottom")

    # Panel b: Ridge regularization lambda sweep
    ax = axes[1]
    ax.set_axisbelow(True)
    for gy in (46.0, 47.0, 48.0, 49.0):
        ax.axhline(gy, color=GRID, linewidth=0.55, zorder=0)

    ax.plot([0.30, 0.30], [46.0, 49.55], color="#C8D2DA", lw=0.85, ls=(0, (3, 2.2)), zorder=1)
    ax.text(0.30, 49.68, "Default (0.3)", ha="center", va="bottom", fontsize=6.6, color=MUTED, zorder=6)

    for part, col, mk in [("A", TEAL, "o"), ("B", BLUE_MAIN, "s")]:
        xs = np.array([float(r["lam"]) for r in lam_rows if r["partition"] == part])
        y_fu = np.array([float(r["fused_mAP"]) for r in lam_rows if r["partition"] == part])
        y_st = np.array([float(r["ridge_mAP"]) for r in lam_rows if r["partition"] == part])
        ax.plot(xs, y_fu, color=col, lw=1.65, marker=mk, ms=4.5, mfc=col, mec="white", mew=0.6, zorder=4)
        ax.plot(xs, y_st, color=col, lw=1.15, ls=(0, (3.5, 2.0)), marker=mk, ms=3.8,
                mfc="white", mec=col, mew=0.85, zorder=3)

    ax.set_xscale("log")
    ax.set_xlim(0.036, 4.2)
    ax.set_ylim(46.0, 50.35)
    ax.set_xticks([0.05, 0.1, 0.3, 1.0, 3.0])
    ax.set_xticklabels(["0.05", "0.1", "0.3", "1.0", "3.0"])
    ax.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax.tick_params(axis="x", which="minor", length=0)
    ax.set_yticks([46, 47, 48, 49, 50])
    ax.set_xlabel(r"Ridge penalty $\lambda$ (log scale)", labelpad=3)
    ax.set_ylabel("Five-fold macro mAP (%)", labelpad=4)
    ax.text(-0.02, 1.07, "b", transform=ax.transAxes, fontsize=9.6, fontweight="bold", color=INK, ha="left", va="bottom")
    ax.text(0.055, 1.07, "Regularization stability", transform=ax.transAxes,
            fontsize=8.6, fontweight="bold", color=INK, ha="left", va="bottom")

    handles = [
        Line2D([0], [0], color=TEAL, lw=1.65, marker="o", ms=4.4, mfc=TEAL, mec="white", label="Partition A (fused)"),
        Line2D([0], [0], color=BLUE_MAIN, lw=1.65, marker="s", ms=4.4, mfc=BLUE_MAIN, mec="white", label="Partition B (fused)"),
        Line2D([0], [0], color="none", marker="*", ms=7.2, mfc=RED_ACCENT, mec="white", label="Val-selected α* (a)"),
        Line2D([0], [0], color=MUTED, lw=1.15, ls=(0, (3.5, 2.0)), marker="o", ms=3.6,
               mfc="white", mec=MUTED, label="Standalone ridge (b)"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.54, 0.995),
               ncol=4, frameon=False, columnspacing=1.0, handlelength=1.8, fontsize=7.0)
    save_pub(fig, "sensitivity", check_alignment=True)


def make_longtail_and_bootstrap():
    """New Figure: Panel a = Head/Medium/Tail mAP (Part A); Panel b = 10,000-Bootstrap ΔmAP forest plot."""
    apply_nature_tnr_style()
    lt_rows = read_csv("exp3_longtail_summary")
    bt_rows = read_csv("exp5_bootstrap_significance")

    fig, axes = plt.subplots(1, 2, figsize=(7.08, 2.95))
    fig.subplots_adjust(left=0.078, right=0.985, top=0.80, bottom=0.17, wspace=0.42)

    # ---- Panel a: Head / Medium / Tail mAP on Partition A ----
    ax = axes[0]
    buckets = ["Head (tr>=30)", "Medium (10-29)", "Tail (1-9)"]
    b_labels = ["Head\n(tr ≥ 30)", "Medium\n(10–29)", "Tail\n(1–9)"]
    models = [
        ("coop",             "CoOp-style",       "#A6B4C0", "#5F6E7A"),
        ("multiview",        "Multi-view Ridge", BLUE_MAIN, BLUE_DARK),
        ("full",             "THMA-Net",         AMBER,     "#7C4C16"),
        ("val_global_alpha", "Fused (Val-α*)",   TEAL,      TEAL_DARK),
    ]
    x = np.arange(len(buckets))
    w = 0.19
    offsets = np.linspace(-1.5 * w, 1.5 * w, len(models))

    ax.set_axisbelow(True)
    for gy in (20.0, 40.0):
        ax.axhline(gy, color=GRID, lw=0.55, zorder=0)
    # Break y=60 gridline cleanly around the Tail callout box (x in [1.55, 2.45])
    ax.plot([-0.5, 1.48], [60.0, 60.0], color=GRID, lw=0.55, zorder=0)

    for (mkey, mlbl, fc, ec), off in zip(models, offsets):
        vals = [
            float([r for r in lt_rows if r["partition"] == "A" and r["model"] == mkey and r["bucket"] == b][0]["mAP"])
            for b in buckets
        ]
        ax.bar(x + off, vals, width=w * 0.90, facecolor=fc, edgecolor=ec, linewidth=0.65, label=mlbl, zorder=3)
        if mkey in ("multiview", "val_global_alpha"):
            ax.text(x[2] + off, vals[2] + 1.3, f"{vals[2]:.1f}", ha="center", va="bottom",
                    fontsize=6.5, fontweight="bold", color=ec, zorder=5)

    # Clean highlight callout cleanly above y=52 with broken y=60 gridline
    ax.text(2.0, 62.0, "Tail: +3.5 pp\nvs. Ridge", ha="center", va="center",
            fontsize=6.6, fontweight="bold", color=TEAL_DARK,
            bbox=dict(boxstyle="round,pad=0.25,rounding_size=0.15",
                      facecolor="#F2F9F9", edgecolor="#B5D6D7", lw=0.55), zorder=6)

    ax.set_xticks(x)
    ax.set_xticklabels(b_labels)
    ax.set_ylim(0, 74)
    ax.set_yticks([0, 20, 40, 60])
    ax.set_ylabel("Five-fold macro mAP (%)", labelpad=4)
    ax.text(-0.02, 1.07, "a", transform=ax.transAxes, fontsize=9.6, fontweight="bold", color=INK, ha="left", va="bottom")
    ax.text(0.06, 1.07, "Long-tail frequency strata (Part. A)", transform=ax.transAxes,
            fontsize=8.4, fontweight="bold", color=INK, ha="left", va="bottom")

    # Panel a compact legend at top
    leg_a = [
        mpl.patches.Patch(facecolor=fc, edgecolor=ec, lw=0.65, label=mlbl)
        for _, mlbl, fc, ec in models
    ]
    fig.legend(handles=leg_a, loc="upper left", bbox_to_anchor=(0.055, 0.995),
               ncol=2, frameon=False, columnspacing=0.9, handlelength=1.1, fontsize=6.8)

    # ---- Panel b: Paired Bootstrap ΔmAP (95% CI, 10,000 replicates, 379 groups) ----
    ax = axes[1]
    comp_specs = [
        ("Fused (Val-α*) vs Linear Probe",     "Val-α* vs. Linear"),
        ("Fused (Val-α*) vs CoOp-style",       "Val-α* vs. CoOp"),
        ("Fused (Val-α*) vs Global Ridge",     "Val-α* vs. Global Ridge"),
        ("Fused (Val-α*) vs THMA-Net",         "Val-α* vs. THMA-Net"),
        ("Multi-view Ridge vs Global Ridge",   "MV Ridge vs. Global"),
        ("Fused (Val-α*) vs Multi-view Ridge", "Val-α* vs. MV Ridge"),
    ]
    y_pos = np.arange(len(comp_specs))[::-1]
    ax.set_axisbelow(True)
    ax.axvline(0.0, color=SPINE, lw=0.85, ls=(0, (3, 2)), zorder=1)
    for gx in (2.0, 4.0, 6.0):
        ax.axvline(gx, color=GRID, lw=0.55, zorder=0)

    for yi, (cname, _) in zip(y_pos, comp_specs):
        for part, col, mk, dy in [("A", TEAL, "o", 0.14), ("B", BLUE_MAIN, "s", -0.14)]:
            r = [x for x in bt_rows if x["partition"] == part and x["metric"] == "mAP" and x["comparison"] == cname][0]
            d = float(r["delta"])
            lo = float(r["ci95_lo"])
            hi = float(r["ci95_hi"])
            sig = r["sig_05"] == "Yes"
            ax.plot([lo, hi], [yi + dy, yi + dy], color=col, lw=1.35, zorder=3)
            ax.scatter([d], [yi + dy], marker=mk, s=26,
                       facecolor=col if sig else "white", edgecolor=col, linewidth=1.0, zorder=5)

    ax.set_yticks(y_pos)
    ax.set_yticklabels([lbl for _, lbl in comp_specs], fontsize=7.1)
    ax.set_xlim(-2.0, 8.2)
    ax.set_xticks([-2, 0, 2, 4, 6, 8])
    ax.set_xlabel(r"Paired $\Delta$mAP (pp, 95% group-bootstrap CI)", labelpad=4)
    ax.text(-0.02, 1.07, "b", transform=ax.transAxes, fontsize=9.6, fontweight="bold", color=INK, ha="left", va="bottom")
    ax.text(0.06, 1.07, "Paired group bootstrap (10,000 reps)", transform=ax.transAxes,
            fontsize=8.4, fontweight="bold", color=INK, ha="left", va="bottom")

    leg_b = [
        Line2D([0], [0], color=TEAL, lw=1.35, marker="o", ms=4.5, mfc=TEAL, mec=TEAL, label=r"Part. A (filled: $p_{\mathrm{Holm}}<0.05$)"),
        Line2D([0], [0], color=BLUE_MAIN, lw=1.35, marker="s", ms=4.5, mfc=BLUE_MAIN, mec=BLUE_MAIN, label="Part. B (open: n.s.)"),
    ]
    fig.legend(handles=leg_b, loc="upper right", bbox_to_anchor=(0.992, 0.995),
               ncol=1, frameon=False, handlelength=1.5, fontsize=7.2)

    save_pub(fig, "longtail_bootstrap", check_alignment=True)


def make_cross_museum_figure():
    """New Figure: Horizontal grouped bar comparison of In-domain vs Cross-museum (AIC->CMA & CMA->AIC)."""
    csv_path = DATA_DIR / "exp4_cross_museum_summary.csv"
    if not csv_path.exists():
        print("Skipping cross_museum figure (exp4 CSV not yet ready).")
        return
    apply_nature_tnr_style()
    cm_rows = read_csv("exp4_cross_museum_summary")
    rec_rows = read_csv("recognition_summary")
    adapt_rows = read_csv("exp1_adaptive_fusion")

    indom = {
        "Zero-shot SigLIP-2": float([r for r in rec_rows if r["model"] == "zero"][0]["mAP"]),
        "Linear Probe":       float([r for r in rec_rows if r["model"] == "linear"][0]["mAP"]),
        "CoOp-style":         float([r for r in rec_rows if r["model"] == "coop"][0]["mAP"]),
        "Global Ridge":       float([r for r in rec_rows if r["model"] == "global_ridge"][0]["mAP"]),
        "THMA-Net":           float([r for r in rec_rows if r["model"] == "full"][0]["mAP"]),
        "Multi-view Ridge":   float([r for r in rec_rows if r["model"] == "multiview"][0]["mAP"]),
        "Fused (α=0.50)":     float([r for r in rec_rows if r["model"] == "mix_full"][0]["mAP"]),
        "Fused (Val-α*)":     float([r for r in adapt_rows if r["partition"] == "A" and r["method"] == "val_global_alpha"][0]["mAP"]),
    }

    models = [
        ("Zero-shot SigLIP-2", "Zero-shot"),
        ("Linear Probe",       "Linear Probe"),
        ("CoOp-style",         "CoOp-style"),
        ("Global Ridge",       "Global Ridge"),
        ("Multi-view Ridge",   "Multi-view Ridge"),
        ("THMA-Net",           "THMA-Net"),
        ("Fused (α=0.50)",     "Fused (α=0.50)"),
        ("Fused (Val-α*)",     "Fused (Val-α*)"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(7.08, 3.25), sharey=True)
    fig.subplots_adjust(left=0.175, right=0.985, top=0.82, bottom=0.145, wspace=0.12)

    ys = np.arange(len(models))
    h = 0.36

    for ax, (direction, letter, title, fc_cross, ec_cross) in zip(axes, [
        ("AIC -> CMA", "a", "AIC (314) → CMA (188)", TEAL, TEAL_DARK),
        ("CMA -> AIC", "b", "CMA (188) → AIC (314)", BLUE_MAIN, BLUE_DARK),
    ]):
        in_vals = [indom[m] for m, _ in models]
        cr_vals = [float([r for r in cm_rows if r["direction"] == direction and r["model"] == m][0]["mAP"]) for m, _ in models]
        cr_sds = [float([r for r in cm_rows if r["direction"] == direction and r["model"] == m][0]["mAP_sd"]) for m, _ in models]

        ax.set_axisbelow(True)
        for gx in (10.0, 20.0, 30.0, 40.0, 50.0):
            ax.axvline(gx, color=GRID, lw=0.55, zorder=0)

        ax.barh(ys + h * 0.56, in_vals, height=h * 0.78, facecolor="#D6DFE6", edgecolor="#7E8E9B", lw=0.55, zorder=2)
        ax.barh(ys - h * 0.52, cr_vals, height=h * 0.78, facecolor=fc_cross, edgecolor=ec_cross, lw=0.65, zorder=3)
        ax.errorbar(cr_vals, ys - h * 0.52, xerr=cr_sds, fmt="none", ecolor=INK, elinewidth=0.7, capsize=1.5, capthick=0.7, zorder=4)

        best_i = int(np.argmax(cr_vals))
        # Place crisp callout cleanly inside open air between x=31 and x=39, centered on the shorter cross-museum bar
        ax.text(31.2, ys[best_i] - h * 0.52, f"{cr_vals[best_i]:.2f}%",
                ha="left", va="center", fontsize=6.4, fontweight="bold", color=ec_cross, zorder=6)

        ax.set_yticks(ys)
        ax.set_yticklabels([short for _, short in models], fontsize=7.4)
        ax.set_xlim(0, 54.0)
        ax.set_xticks([0, 10, 20, 30, 40, 50])
        ax.set_xlabel("Macro mAP (%, 29 shared labels)", labelpad=4)
        ax.text(-0.02, 1.06, letter, transform=ax.transAxes, fontsize=9.6, fontweight="bold", color=INK, ha="left", va="bottom")
        ax.text(0.06, 1.06, title, transform=ax.transAxes, fontsize=8.6, fontweight="bold", color=INK, ha="left", va="bottom")

    axes[1].tick_params(axis="y", labelleft=False)

    handles = [
        mpl.patches.Patch(facecolor="#D6DFE6", edgecolor="#7E8E9B", lw=0.55, label="In-domain (Part. A, 5-fold)"),
        mpl.patches.Patch(facecolor=TEAL, edgecolor=TEAL_DARK, lw=0.65, label="Cross-museum AIC → CMA"),
        mpl.patches.Patch(facecolor=BLUE_MAIN, edgecolor=BLUE_DARK, lw=0.65, label="Cross-museum CMA → AIC"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.56, 0.995),
               ncol=3, frameon=False, columnspacing=1.0, handlelength=1.3, fontsize=7.0)
    save_pub(fig, "cross_museum", check_alignment=True)


def make_fewshot_figure():
    """New Figure: Grouped Few-Shot Learning Curve (Panel a) + Zero-Pos-in-Train Recovery (Panel b)."""
    csv_sum = DATA_DIR / "exp_fewshot_summary.csv"
    csv_zp = DATA_DIR / "exp_fewshot_zero_pos.csv"
    if not csv_sum.exists() or not csv_zp.exists():
        print("Skipping few_shot_curve (CSV not found).")
        return
    apply_nature_tnr_style()
    s_rows = read_csv("exp_fewshot_summary")
    z_rows = read_csv("exp_fewshot_zero_pos")

    fracs = [10, 20, 40, 60, 80, 100]
    x_pos = np.arange(len(fracs))

    fig, axes = plt.subplots(1, 2, figsize=(7.08, 3.05), gridspec_kw={"width_ratios": [1.22, 1.0]})
    fig.subplots_adjust(left=0.075, right=0.985, top=0.77, bottom=0.16, wspace=0.25)

    # ---- Panel a: Learning Curve (mAP +/- seed SD) ----
    ax = axes[0]
    ax.set_axisbelow(True)
    for gy in (25.0, 30.0, 35.0, 40.0, 45.0, 50.0):
        ax.axhline(gy, color=GRID, lw=0.55, zorder=0)

    # Zero-shot horizontal dashed baseline
    ax.axhline(23.37, color=SLATE, lw=0.95, ls=(0, (3, 2)), zorder=1)
    ax.text(5.0, 25.6, "Zero-shot SigLIP-2 (23.37%)", ha="right", va="bottom",
            fontsize=6.5, color=SLATE, zorder=4)

    curve_specs = [
        ("Linear Probe",       "Linear Probe",       "#8A98A8", ":",  "^", 1.15, False),
        ("Global Ridge",       "Global Ridge",       "#6C7D8E", "-.", "D", 1.20, False),
        ("CoOp-style",         "CoOp-style",         "#9C6B98", "--", "v", 1.20, False),
        ("THMA-Net",           "THMA-Net",           AMBER,     "--", "s", 1.45, True),
        ("Multi-view Ridge",   "Multi-view Ridge",   BLUE_MAIN, "-",  "s", 1.65, True),
        ("Fused (Val-alpha*)", "Fused (Val-α*)",     TEAL,      "-",  "o", 2.00, True),
    ]
    for mkey, mlbl, col, ls, mk, lw, shade in curve_specs:
        ys = np.array([float([r for r in s_rows if int(r["fraction_pct"]) == f and r["method"] == mkey][0]["mAP"]) for f in fracs])
        sds = np.array([float([r for r in s_rows if int(r["fraction_pct"]) == f and r["method"] == mkey][0]["mAP_seed_sd"]) for f in fracs])
        if shade:
            ax.fill_between(x_pos, ys - sds, ys + sds, color=col, alpha=0.11, lw=0, zorder=2)
        ax.plot(x_pos, ys, color=col, ls=ls, lw=lw, marker=mk, ms=4.2 if lw >= 1.6 else 3.4,
                mfc=col, mec="white", mew=0.45, label=mlbl, zorder=4 if mkey.startswith("Fused") else 3)

    # Highlight low-resource fusion gain cleanly in upper-left open air between y=45 and y=50
    ax.text(0.08, 47.6, "10% data (n≈31):\nVal-α* +1.25 pp vs. Ridge", ha="left", va="center",
            fontsize=6.6, fontweight="bold", color=TEAL_DARK, zorder=6)

    ax.set_xticks(x_pos)
    ax.set_xticklabels([f"{f}%" for f in fracs])
    ax.set_xlabel("Training object-group fraction (Partition A)", labelpad=4)
    ax.set_ylabel("Five-fold macro mAP (%)", labelpad=4)
    ax.set_ylim(21.5, 52.0)
    ax.set_yticks([25, 30, 35, 40, 45, 50])
    ax.text(-0.02, 1.07, "a", transform=ax.transAxes, fontsize=9.6, fontweight="bold", color=INK, ha="left", va="bottom")
    ax.text(0.055, 1.07, "Grouped few-shot learning curve (5 seeds)", transform=ax.transAxes,
            fontsize=8.3, fontweight="bold", color=INK, ha="left", va="bottom")

    leg_a = [
        Line2D([0], [0], color=col, ls=ls, lw=lw, marker=mk, ms=4.0, mfc=col, mec="white", mew=0.4, label=mlbl)
        for _, mlbl, col, ls, mk, lw, _ in curve_specs
    ]
    fig.legend(handles=leg_a, loc="upper left", bbox_to_anchor=(0.045, 0.995),
               ncol=3, frameon=False, columnspacing=0.85, handlelength=1.4, fontsize=6.7)

    # ---- Panel b: Zero-Positive-in-Train Attribute Recovery (10%, 20%, 40%) ----
    ax = axes[1]
    z_fracs = [10, 20, 40]
    z_labels = ["10%\n(6.9 cls)", "20%\n(3.4 cls)", "40%\n(1.0 cls)"]
    bx = np.arange(len(z_fracs))
    z_models = [
        ("Multi-view Ridge",   "MV Ridge",       BLUE_MAIN,  BLUE_DARK),
        ("THMA-Net w/o Graph", "THMA w/o Graph", "#D9A86C",  "#9A6B2F"),
        ("THMA-Net",           "THMA-Net",       AMBER,      "#7A400D"),
        ("Fused (Val-alpha*)", "Fused (Val-α*)", TEAL,       TEAL_DARK),
        ("Zero-shot SigLIP-2", "Zero-shot",      "#BCC6D2",  "#6C7D8E"),
    ]
    w = 0.165
    offs = (np.arange(len(z_models)) - (len(z_models) - 1) / 2.0) * w
    ax.set_axisbelow(True)
    for gy in (5.0, 10.0, 15.0, 20.0, 25.0):
        ax.axhline(gy, color=GRID, lw=0.55, zorder=0)

    for (mkey, mlbl, fc, ec), off in zip(z_models, offs):
        vals = [float([r for r in z_rows if int(r["fraction_pct"]) == f and r["method"] == mkey][0]["zero_pos_mAP"]) for f in z_fracs]
        ax.bar(bx + off, vals, width=w * 0.88, facecolor=fc, edgecolor=ec, lw=0.6, label=mlbl, zorder=3)

    ax.set_xticks(bx)
    ax.set_xticklabels(z_labels)
    ax.set_xlabel("Training fraction (avg. 0-pos test classes)", labelpad=4)
    ax.set_ylabel("Zero-train-pos mAP (%)", labelpad=4)
    ax.set_ylim(0, 28.0)
    ax.set_yticks([0, 5, 10, 15, 20, 25])
    ax.text(-0.02, 1.07, "b", transform=ax.transAxes, fontsize=9.6, fontweight="bold", color=INK, ha="left", va="bottom")
    ax.text(0.065, 1.07, "Attributes with 0 training positives", transform=ax.transAxes,
            fontsize=8.3, fontweight="bold", color=INK, ha="left", va="bottom")

    leg_b = [mpl.patches.Patch(facecolor=fc, edgecolor=ec, lw=0.6, label=mlbl) for _, mlbl, fc, ec in z_models]
    fig.legend(handles=leg_b, loc="upper right", bbox_to_anchor=(0.992, 0.995),
               ncol=2, frameon=False, columnspacing=0.75, handlelength=1.05, fontsize=6.5)

    save_pub(fig, "few_shot_curve", check_alignment=True)


if __name__ == "__main__":
    make_sensitivity_v2()
    make_longtail_and_bootstrap()
    make_cross_museum_figure()
    make_fewshot_figure()
