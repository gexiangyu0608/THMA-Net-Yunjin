#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Regenerate all publication-grade vector figures for the revised THMA-Net manuscript
directly from `source_data/`.

Channels & typography:
  - Figure 1 (`architecture`): `paper-figure-style` Morandi x Vivid workflow diagram
    (delegated to `draw_architecture.py`), 100% Times New Roman.
  - Figure 2 (`gains`) & Figure 3 (`terms`): `nature-figure` restrained Nature palette,
    strict `require_matplotlib_panel_alignment(tolerance_pt=1.5)` gate, 100% Times New Roman
    (`pdf.fonttype=42`, `svg.fonttype='none'`).
"""

import csv
import json
import sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps

import matplotlib as mpl
mpl.use("Agg")
from matplotlib import font_manager as fm, pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "source_data"
OUT_DIR = BASE_DIR / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Optional Nature-Figure alignment auditor (used when available in local skill dir)
NATURE_SCRIPTS = Path("/Users/gexxyy/.gemini/config/skills/nature-figure/scripts")
if NATURE_SCRIPTS.exists():
    sys.path.insert(0, str(NATURE_SCRIPTS))
    from audit_panel_alignment import require_matplotlib_panel_alignment
else:
    require_matplotlib_panel_alignment = None

# Nature-Figure restrained palette
TEAL = "#2E8285"
TEAL_DARK = "#195254"
BLUE_MAIN = "#245C94"
BLUE_DARK = "#11375E"
RED_ACCENT = "#B64342"
SLATE_LINE = "#A6B2BC"
SLATE_DOT = "#6D7C87"
INK = "#1E252B"
MUTED = "#59656F"
SPINE = "#333A40"
GRID = "#E5E9EC"


def apply_nature_tnr_style():
    """Apply Nature-Figure publication rcParams with strict Times New Roman typography."""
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
        "xtick.labelsize": 7.6,
        "ytick.labelsize": 7.6,
        "legend.fontsize": 7.4,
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
    """Run render-time panel-alignment gate (when installed) and export PDF/SVG/PNG/TIFF."""
    if check_alignment and require_matplotlib_panel_alignment is not None:
        audit_dir = BASE_DIR / ".qa"
        audit_dir.mkdir(exist_ok=True)
        require_matplotlib_panel_alignment(
            fig,
            json_out=str(audit_dir / f"{name}.alignment.json"),
            overlay_svg=str(audit_dir / f"{name}.alignment.svg"),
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


def draw_segmented_hline(ax, y_val, x_min, x_max, avoid_intervals, **kwargs):
    """Draw a horizontal reference line with clean breaks around any text label boxes."""
    cuts = sorted(avoid_intervals)
    cur = x_min
    for a, b in cuts:
        if a > cur:
            ax.plot([cur, min(a, x_max)], [y_val, y_val], **kwargs)
        cur = max(cur, b)
    if cur < x_max:
        ax.plot([cur, x_max], [y_val, y_val], **kwargs)


def make_gains_figure():
    """Figure 2: Per-fold mAP gain from adding multi-view kernel ridge to THMA-Net."""
    apply_nature_tnr_style()
    fig, axes = plt.subplots(1, 2, figsize=(7.08, 2.58), sharey=True)
    fig.subplots_adjust(left=0.088, right=0.988, top=0.855, bottom=0.195, wspace=0.14)

    configs = [
        ("recognition", "a", "Partition A", TEAL, TEAL_DARK),
        ("recheck",     "b", "Partition B", BLUE_MAIN, BLUE_DARK),
    ]

    for idx, (ax, (stem, letter, title, fc, ec)) in enumerate(zip(axes, configs)):
        rows = read_csv(f"{stem}_folds")
        full_vals = np.array([float(r["mAP"]) for r in rows if r["model"] == "full"])
        mix_vals = np.array([float(r["mAP"]) for r in rows if r["model"] == "mix_full"])
        gains = mix_vals - full_vals
        mean_gain = float(gains.mean())
        mean_full = float(full_vals.mean())
        mean_mix = float(mix_vals.mean())

        xs = np.arange(1, 6)
        ax.set_axisbelow(True)

        # Clean horizontal gridlines that politely break around bar-top labels & summary callout
        for gy in (2.0, 4.0, 6.0):
            g_avoid = []
            for x, z in zip(xs, gains):
                if (z + 0.05) <= gy <= (z + 0.65):
                    g_avoid.append((x - 0.36, x + 0.36))
            if gy == 6.0:
                g_avoid.append((0.50, 3.05))  # keep top-left summary box completely unobstructed
            draw_segmented_hline(ax, gy, 0.45, 5.55, g_avoid,
                                 color=GRID, linewidth=0.55, zorder=0)

        # Bars with crisp dark edges (Nature restrained flat style)
        ax.bar(xs, gains, width=0.54, facecolor=fc, edgecolor=ec, linewidth=0.72, zorder=3)

        # Avoid any collision between the dashed mean line and bar-top value labels
        avoid = []
        for x, z in zip(xs, gains):
            if abs((z + 0.30) - mean_gain) < 0.44:
                avoid.append((x - 0.36, x + 0.36))
        draw_segmented_hline(
            ax, mean_gain, 0.52, 5.48, avoid,
            color=RED_ACCENT, linewidth=1.05, linestyle=(0, (4.0, 2.4)), zorder=2.5,
        )

        # Direct signed bar-top value annotations
        for x, z in zip(xs, gains):
            ax.text(x, z + 0.14, f"+{z:.2f}", ha="center", va="bottom",
                    fontsize=7.4, fontweight="bold", color=INK, zorder=5)

        # Clean summary callout tucked in top-left open space above low bars 1-3
        ax.text(
            0.035, 0.945,
            f"Mean gain: +{mean_gain:.2f} pp  (5/5 folds)\n{mean_full:.2f}% → {mean_mix:.2f}% mAP",
            transform=ax.transAxes, ha="left", va="top",
            fontsize=7.0, color=INK, linespacing=1.32,
            bbox=dict(boxstyle="round,pad=0.35,rounding_size=0.18",
                      facecolor="#FAFBFD", edgecolor="#D2DBE2", linewidth=0.55),
            zorder=6,
        )

        ax.set_xlim(0.45, 5.55)
        ax.set_ylim(0, 6.75)
        ax.set_xticks(xs)
        ax.set_xticklabels([f"Fold {i}" for i in xs])
        ax.set_yticks([0, 2, 4, 6])
        ax.set_xlabel("Test fold", labelpad=4)

        # Nature-style bold panel letter + regular-weight title
        ax.text(-0.02, 1.075, letter, transform=ax.transAxes,
                fontsize=9.6, fontweight="bold", color=INK, ha="left", va="bottom")
        ax.text(0.055, 1.075, title, transform=ax.transAxes,
                fontsize=8.8, fontweight="bold", color=INK, ha="left", va="bottom")

    axes[0].set_ylabel("Gain in mAP (percentage points)", labelpad=5)
    axes[1].tick_params(axis="y", labelleft=False)

    # Compact frameless top-right legend for the dashed mean reference line
    mean_handle = Line2D([0], [0], color=RED_ACCENT, lw=1.05, ls=(0, (4.0, 2.4)),
                         label="Five-fold mean gain")
    fig.legend(handles=[mean_handle], loc="upper right", bbox_to_anchor=(0.992, 0.995),
               ncol=1, frameon=False, handlelength=2.1, fontsize=7.3)

    save_pub(fig, "gains", check_alignment=True)


def make_terms_figure():
    """Figure 3: Paired English distractor confusion with and without MHN-Loss."""
    apply_nature_tnr_style()
    rows = read_csv("hard")

    fig, axes = plt.subplots(1, 2, figsize=(7.08, 2.72), sharey=True)
    fig.subplots_adjust(left=0.088, right=0.988, top=0.815, bottom=0.155, wspace=0.16)

    panels = [
        ("Unseen_MCR_down", "a", "Graph-based reference", TEAL, TEAL_DARK),
        ("sym_MCR",         "b", "Shared text adapter",   BLUE_MAIN, BLUE_DARK),
    ]

    for idx, (ax, (col, letter, title, accent, accent_dark)) in enumerate(zip(axes, panels)):
        no_mhn = np.array([float(r[col]) for r in rows if r["model"] == "noMHN"])
        with_mhn = np.array([float(r[col]) for r in rows if r["model"] == "full"])
        mu = np.array([no_mhn.mean(), with_mhn.mean()])
        sd = np.array([no_mhn.std(ddof=1), with_mhn.std(ddof=1)])
        delta = mu[1] - mu[0]

        ax.set_axisbelow(True)
        # Clean horizontal gridlines that break politely around right/left mean callouts
        for gy in (10.0, 20.0, 30.0):
            g_avoid = []
            if abs(mu[0] - gy) < 1.8:
                g_avoid.append((-0.56, -0.15))
            if abs(mu[1] - gy) < 1.8:
                g_avoid.append((1.15, 1.56))
            draw_segmented_hline(ax, gy, -0.56, 1.56, g_avoid,
                                 color=GRID, linewidth=0.55, zorder=0)

        # Individual paired fold slopes (gray lines + subtle dots per caption)
        for j in range(len(no_mhn)):
            ax.plot([0, 1], [no_mhn[j], with_mhn[j]],
                    color=SLATE_LINE, linewidth=0.95, alpha=0.92, zorder=2)
            ax.scatter([0, 1], [no_mhn[j], with_mhn[j]],
                       s=18, facecolor=SLATE_DOT, edgecolor="white", linewidth=0.45, zorder=3)

        # Offset +/-1 SD whiskers outside the x=0 and x=1 columns so points stay crisp
        whisker_x = [-0.115, 1.115]
        for wx, m_val, s_val in zip(whisker_x, mu, sd):
            ax.errorbar(wx, m_val, yerr=s_val, fmt="none", ecolor=accent,
                        elinewidth=0.95, capsize=2.4, capthick=0.95, alpha=0.85, zorder=4)

        # Five-fold mean trajectory + diamond markers (matching caption verbatim)
        ax.plot([0, 1], mu, color=accent, linewidth=2.0, zorder=5)
        ax.scatter([0, 1], mu, marker="D", s=40, facecolor=accent,
                   edgecolor="white", linewidth=0.85, zorder=6)

        # Direct mean +/- SD callouts positioned cleanly outside whiskers
        ax.text(-0.185, mu[0], f"{mu[0]:.2f}%", ha="right", va="center",
                fontsize=7.8, fontweight="bold", color=accent_dark, zorder=7)
        ax.text(1.185, mu[1], f"{mu[1]:.2f}%", ha="left", va="center",
                fontsize=7.8, fontweight="bold", color=accent_dark, zorder=7)

        # Non-overlapping summary badge cleanly above y=30 gridline (max data point is 27.31%)
        ax.text(
            0.965, 0.985,
            f"Δ = {delta:.2f} pp  (5/5 folds)",
            transform=ax.transAxes, ha="right", va="top",
            fontsize=7.1, fontweight="bold", color=accent_dark,
            bbox=dict(boxstyle="round,pad=0.28,rounding_size=0.18",
                      facecolor="#FAFBFD", edgecolor="#D2DBE2", linewidth=0.55),
            zorder=7,
        )

        ax.set_xlim(-0.56, 1.56)
        ax.set_ylim(0, 35.8)
        ax.set_yticks([0, 10, 20, 30])
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Without MHN", "With MHN"])

        # Nature-style bold panel letter + title
        ax.text(-0.02, 1.07, letter, transform=ax.transAxes,
                fontsize=9.6, fontweight="bold", color=INK, ha="left", va="bottom")
        ax.text(0.055, 1.07, title, transform=ax.transAxes,
                fontsize=8.8, fontweight="bold", color=INK, ha="left", va="bottom")

    axes[0].set_ylabel("Candidate confusion (%)", labelpad=5)
    axes[1].tick_params(axis="y", labelleft=False)

    # Frameless top-right legend explaining individual folds vs mean +/- SD
    handles = [
        Line2D([0], [0], color=SLATE_LINE, lw=1.0, marker="o", ms=4.2,
               mfc=SLATE_DOT, mec="white", mew=0.45, label="Paired folds (n = 5)"),
        Line2D([0], [0], color=INK, lw=1.8, marker="D", ms=5.0,
               mfc=INK, mec="white", mew=0.6, label="Five-fold mean ± SD"),
    ]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.992, 0.995),
               ncol=2, frameon=False, columnspacing=1.2, handlelength=1.9, fontsize=7.2)

    save_pub(fig, "terms", check_alignment=True)


def make_sensitivity_figure():
    """Figure 3: Fusion weight alpha frontier and ridge regularization lambda stability."""
    apply_nature_tnr_style()
    alpha_rows = read_csv("fusion_alpha_sweep")
    lam_rows = read_csv("kernel_lambda_sweep")

    fig, axes = plt.subplots(1, 2, figsize=(7.08, 2.68))
    fig.subplots_adjust(left=0.088, right=0.985, top=0.805, bottom=0.185, wspace=0.24)

    # ---- Panel a: Fusion weight alpha in [0, 1] (mAP across Partition A & B) ----
    ax = axes[0]
    ax.set_axisbelow(True)
    for gy in (46.0, 47.0, 48.0, 49.0):
        ax.axhline(gy, color=GRID, linewidth=0.55, zorder=0)

    # Subtle vertical guide at pre-specified default alpha=0.50 (broken cleanly below annotations)
    ax.plot([0.50, 0.50], [45.0, 49.45], color="#C8D2DA", lw=0.85, ls=(0, (3, 2.2)), zorder=1)
    ax.text(0.50, 49.58, "Default (0.50)", ha="center", va="bottom",
            fontsize=6.6, color=MUTED, zorder=6)

    for part, col, mk, lbl in [
        ("A", TEAL,      "o", "Partition A"),
        ("B", BLUE_MAIN, "s", "Partition B"),
    ]:
        xs = np.array([float(r["alpha"]) for r in alpha_rows if r["partition"] == part])
        ys = np.array([float(r["mAP"]) for r in alpha_rows if r["partition"] == part])
        ax.plot(xs, ys, color=col, lw=1.75, marker=mk, ms=4.8,
                mfc=col, mec="white", mew=0.65, label=lbl, zorder=4)
        # Highlight peak at alpha=0.25 with crisp direct callout
        p_idx = int(np.argmax(ys))
        dy = 0.24 if part == "B" else -0.34
        va = "bottom" if part == "B" else "top"
        ax.text(xs[p_idx], ys[p_idx] + dy, f"{ys[p_idx]:.2f}%",
                ha="center", va=va, fontsize=7.0, fontweight="bold", color=col, zorder=6)

    ax.set_xlim(-0.07, 1.07)
    ax.set_ylim(45.0, 50.25)
    ax.set_xticks([0.0, 0.25, 0.50, 0.75, 1.0])
    ax.set_xticklabels(["0.00\n(Ridge)", "0.25", "0.50", "0.75", "1.00\n(THMA)"])
    ax.set_yticks([46, 47, 48, 49, 50])
    ax.set_xlabel(r"Neural fusion weight $\alpha$", labelpad=3)
    ax.set_ylabel("Five-fold macro mAP (%)", labelpad=4)
    ax.text(-0.02, 1.07, "a", transform=ax.transAxes,
            fontsize=9.6, fontweight="bold", color=INK, ha="left", va="bottom")
    ax.text(0.055, 1.07, "Fusion weight frontier", transform=ax.transAxes,
            fontsize=8.8, fontweight="bold", color=INK, ha="left", va="bottom")

    # ---- Panel b: Ridge regularization lambda sweep (log-x, Fused vs Standalone) ----
    ax = axes[1]
    ax.set_axisbelow(True)
    for gy in (46.0, 47.0, 48.0, 49.0):
        ax.axhline(gy, color=GRID, linewidth=0.55, zorder=0)

    ax.plot([0.30, 0.30], [46.0, 49.45], color="#C8D2DA", lw=0.85, ls=(0, (3, 2.2)), zorder=1)
    ax.text(0.30, 49.58, "Default (0.3)", ha="center", va="bottom",
            fontsize=6.6, color=MUTED, zorder=6)

    for part, col, mk in [("A", TEAL, "o"), ("B", BLUE_MAIN, "s")]:
        xs = np.array([float(r["lam"]) for r in lam_rows if r["partition"] == part])
        y_fu = np.array([float(r["fused_mAP"]) for r in lam_rows if r["partition"] == part])
        y_st = np.array([float(r["ridge_mAP"]) for r in lam_rows if r["partition"] == part])
        ax.plot(xs, y_fu, color=col, lw=1.75, marker=mk, ms=4.8,
                mfc=col, mec="white", mew=0.65, zorder=4)
        ax.plot(xs, y_st, color=col, lw=1.15, ls=(0, (3.5, 2.0)), marker=mk, ms=3.8,
                mfc="white", mec=col, mew=0.85, zorder=3)

    ax.set_xscale("log")
    ax.set_xlim(0.036, 4.2)
    ax.set_ylim(46.0, 50.25)
    ax.set_xticks([0.05, 0.1, 0.3, 1.0, 3.0])
    ax.set_xticklabels(["0.05", "0.1", "0.3", "1.0", "3.0"])
    ax.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax.tick_params(axis="x", which="minor", length=0)
    ax.set_yticks([46, 47, 48, 49, 50])
    ax.set_xlabel(r"Ridge penalty $\lambda$ (log scale)", labelpad=3)
    ax.set_ylabel("Five-fold macro mAP (%)", labelpad=4)
    ax.text(-0.02, 1.07, "b", transform=ax.transAxes,
            fontsize=9.6, fontweight="bold", color=INK, ha="left", va="bottom")
    ax.text(0.055, 1.07, "Regularization stability", transform=ax.transAxes,
            fontsize=8.8, fontweight="bold", color=INK, ha="left", va="bottom")

    handles = [
        Line2D([0], [0], color=TEAL, lw=1.75, marker="o", ms=4.6, mfc=TEAL, mec="white", label="Partition A (fused)"),
        Line2D([0], [0], color=BLUE_MAIN, lw=1.75, marker="s", ms=4.6, mfc=BLUE_MAIN, mec="white", label="Partition B (fused)"),
        Line2D([0], [0], color=MUTED, lw=1.15, ls=(0, (3.5, 2.0)), marker="o", ms=3.8,
               mfc="white", mec=MUTED, label="Standalone ridge (b)"),
    ]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.992, 0.995),
               ncol=3, frameon=False, columnspacing=1.1, handlelength=2.0, fontsize=7.1)

    save_pub(fig, "sensitivity", check_alignment=True)


def make_qualitative_figure():
    """Figure 5: Four held-out Partition A Fold-0 museum specimens (3 successes + 1 boundary case)."""
    apply_nature_tnr_style()
    cases = json.loads((DATA_DIR / "qualitative_cases.json").read_text(encoding="utf-8"))
    spec_dir = DATA_DIR / "specimens"

    fig = plt.figure(figsize=(7.08, 3.32))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.50, 1.0],
                          left=0.015, right=0.985, top=0.845, bottom=0.032,
                          wspace=0.095, hspace=0.065)

    for col, rec in enumerate(cases):
        # Top row: crisp square letterboxed museum photograph on dark studio neutral mat
        ax_im = fig.add_subplot(gs[0, col])
        im = Image.open(spec_dir / f"{rec['sample_id']}.jpg").convert("RGB")
        sq = ImageOps.pad(im, (420, 420), method=Image.Resampling.LANCZOS, color=(244, 245, 247))
        ax_im.imshow(sq)
        ax_im.set_xticks([])
        ax_im.set_yticks([])
        for sp in ax_im.spines.values():
            sp.set_visible(True)
            sp.set_edgecolor("#C9D1D7" if rec["hits"] >= 3 else "#C9958B")
            sp.set_linewidth(0.75)

        # Bold panel letter + specimen title cleanly above each image
        ax_im.text(0.0, 1.05, rec["letter"], transform=ax_im.transAxes,
                   fontsize=9.0, fontweight="bold", color=INK, ha="left", va="bottom")
        ax_im.text(0.11, 1.05, rec["heading"], transform=ax_im.transAxes,
                   fontsize=7.0, fontweight="bold", color=INK, ha="left", va="bottom")

        # Bottom row: clean score card listing top-4 fused predictions + hit/miss status
        ax_tx = fig.add_subplot(gs[1, col])
        ax_tx.set_xlim(0, 1)
        ax_tx.set_ylim(0, 1)
        ax_tx.axis("off")

        is_ok = rec["hits"] >= 3
        card_ec = "#CBD6DC" if is_ok else "#D9A89F"
        card_fc = "#FAFBFD" if is_ok else "#FDF8F6"
        ax_tx.add_patch(FancyBboxPatch(
            (0.0, 0.0), 1.0, 1.0,
            boxstyle="round,pad=0,rounding_size=0.05",
            facecolor=card_fc, edgecolor=card_ec, linewidth=0.65, zorder=1,
        ))

        # Status header strip
        st_col = TEAL_DARK if is_ok else RED_ACCENT
        ax_tx.text(0.05, 0.87, rec["status"], ha="left", va="center",
                   fontsize=6.8, fontweight="bold", color=st_col, zorder=3)

        # Top-4 ranked predictions with score aligned on right
        ys = [0.68, 0.50, 0.32, 0.14]
        if rec.get("note"):
            ys = [0.71, 0.55, 0.39, 0.23]
        for y_pos, pr in zip(ys, rec["preds"]):
            mark = "[+]" if pr["hit"] else "[×]"
            m_col = TEAL_DARK if pr["hit"] else RED_ACCENT
            ax_tx.text(0.045, y_pos, mark, ha="left", va="center",
                       fontsize=6.3, fontweight="bold", color=m_col, zorder=3)
            ax_tx.text(0.185, y_pos, pr["label"], ha="left", va="center",
                       fontsize=6.3, color=INK, zorder=3)
            ax_tx.text(0.955, y_pos, f"{pr['score']:.2f}", ha="right", va="center",
                       fontsize=6.3, color=MUTED, zorder=3)

        if rec.get("note"):
            ax_tx.text(0.05, 0.08, rec["note"], ha="left", va="center",
                       fontsize=5.8, style="italic", color=RED_ACCENT, zorder=3)

    # Compact legend cleanly above all panel headers
    fig.text(0.985, 0.962, "[+] Catalogue match    [×] Unlisted in catalogue    (scores: fused u)",
             ha="right", va="center", fontsize=7.0, color=MUTED)

    save_pub(fig, "qualitative", check_alignment=False)


def main():
    # 1. Architecture diagram (paper-figure-style Morandi x Vivid)
    import draw_architecture
    draw_architecture.draw_architecture()
    # 2. Data & qualitative figures (nature-figure)
    make_gains_figure()
    make_sensitivity_figure()
    make_terms_figure()
    make_qualitative_figure()


if __name__ == "__main__":
    main()
