#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Experiment 5 (Exact 379-Group Fold-Averaged Paired Bootstrap, B=10,000 + Holm-Bonferroni).

Resamples the exact 379 title+medium object groups (from `data/yunjin_bimm/annotations.json`)
within each test fold across 10,000 replicates, computing the exact fold-averaged mAP, Exact Match,
and Micro-F1 matching Table 2's evaluation protocol. Partition A and Partition B are evaluated
independently (never pooled as 10 independent folds).
"""

import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, f1_score

ROOT = Path(__file__).resolve().parents[3]
SUPP = ROOT / "supplement"
OUT_DIR = ROOT / "paper" / "revised" / "source_data"


def load_exact_groups():
    keep = json.load(open(SUPP / "keep.json"))
    ann = json.load(open(ROOT / "data/yunjin_bimm/annotations.json"))["samples"]
    items = [ann[i] for i in keep]
    gnames = [re.sub(r"\W+", " ", (x["title"] + " " + x["medium"]).casefold()).strip() for x in items]
    g2id = {g: idx for idx, g in enumerate(sorted(set(gnames)))}
    return np.array([g2id[g] for g in gnames], dtype=np.int32), len(g2id)


def fit_thresh(val_p, y_val):
    ref = y_val.astype(bool)
    th = np.unique(np.quantile(val_p, np.linspace(0.0, 1.0, 501)))
    pred = val_p[None, :, :] >= th[:, None, None]
    exact = (pred == ref).all(axis=2).sum(1)
    f1 = 2 * (pred & ref).sum((1, 2)) / np.maximum(pred.sum((1, 2)) + ref.sum(), 1)
    return float(th[int(np.argmax(exact + 0.5 * f1))])


def val_map(scores, y_val):
    truth = y_val.astype(bool)
    mask = (truth.sum(0) > 0) & (truth.sum(0) < len(y_val))
    return float(average_precision_score(truth[:, mask], scores[:, mask], average=None).mean() * 100.0)


def fast_metrics(yt, yp, yb):
    order = np.argsort(-yp, axis=0, kind="mergesort")
    yt_s = np.take_along_axis(yt, order, axis=0)
    pos = yt_s.sum(axis=0)
    valid = (pos > 0) & (pos < len(yt))
    if not valid.any():
        return 0.0, 0.0, 0.0
    tp_cum = np.cumsum(yt_s[:, valid], axis=0)
    ranks = np.arange(1, len(yt) + 1)[:, None]
    ap = (tp_cum / ranks * yt_s[:, valid]).sum(axis=0) / pos[valid]
    const_mask = np.ptp(yp[:, valid], axis=0) == 0.0
    if const_mask.any():
        ap[const_mask] = pos[valid][const_mask] / float(len(yt))
    mAP = float(ap.mean() * 100.0)
    em = float((yb == yt).all(axis=1).mean() * 100.0)
    tp = (yb & yt).sum()
    micro = float(2.0 * tp / max(yb.sum() + yt.sum(), 1) * 100.0)
    return mAP, em, micro


def main(n_boot=10000):
    group_ids, n_total_groups = load_exact_groups()
    print(f"[Exp 5 Exact Bootstrap] Loaded exact {n_total_groups} object groups across 502 images.")
    alpha_grid = [0.0, 0.1, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

    comparisons = [
        ("val_alpha",    "multiview",    "Fused (Val-α*) vs Multi-view Ridge"),
        ("val_alpha",    "fixed_0.5",    "Fused (Val-α*) vs Fused (α=0.50)"),
        ("val_alpha",    "full",         "Fused (Val-α*) vs THMA-Net"),
        ("val_alpha",    "global_ridge", "Fused (Val-α*) vs Global Ridge"),
        ("val_alpha",    "coop",         "Fused (Val-α*) vs CoOp-style"),
        ("val_alpha",    "linear",       "Fused (Val-α*) vs Linear Probe"),
        ("fixed_0.5",    "multiview",    "Fused (α=0.50) vs Multi-view Ridge"),
        ("fixed_0.5",    "full",         "Fused (α=0.50) vs THMA-Net"),
        ("fixed_0.5",    "coop",         "Fused (α=0.50) vs CoOp-style"),
        ("multiview",    "global_ridge", "Multi-view Ridge vs Global Ridge"),
    ]
    needed = sorted({m for a, b, _ in comparisons for m in (a, b)})

    rng = np.random.default_rng(2026)
    all_rows = []

    for part, folder_name in [("A", "recognition"), ("B", "recheck")]:
        folder = SUPP / folder_name
        fold_objs = []
        for i in range(5):
            ker = np.load(folder / f"kernel_G{i}.npz")
            all_s = np.load(folder / f"all_G{i}.npz")
            tr, va, te = ker["tr"], ker["va"], ker["te"]
            y = ker["truth"].astype(bool)
            v = len(va)
            counts = y[tr].sum(0)
            wt = np.sqrt(np.maximum(len(tr) - counts, 1) / np.maximum(counts, 1)).clip(1, 5)
            p_full = all_s["full"]
            q_full = p_full / (p_full + wt * (1.0 - p_full) + 1e-12)
            r_mv = all_s["multiview"]

            # Val-selected alpha* strictly on validation split
            best_a, best_vm = 0.5, -1.0
            for a in alpha_grid:
                vm = val_map((1.0 - a) * r_mv[:v] + a * q_full[:v], y[va])
                if vm > best_vm:
                    best_vm, best_a = vm, a

            preds_p, preds_b = {}, {}
            for m in needed:
                if m == "val_alpha":
                    p_va = (1.0 - best_a) * r_mv[:v] + best_a * q_full[:v]
                    p_te = (1.0 - best_a) * r_mv[v:] + best_a * q_full[v:]
                elif m == "fixed_0.5":
                    p_va = 0.5 * (r_mv[:v] + q_full[:v])
                    p_te = 0.5 * (r_mv[v:] + q_full[v:])
                else:
                    P = all_s[m]
                    p_va, p_te = P[:v], P[v:]
                tau = fit_thresh(p_va, y[va])
                preds_p[m] = p_te
                preds_b[m] = p_te >= tau

            # Group indices inside this test fold (local indices 0..len(te)-1)
            gmap = defaultdict(list)
            for loc, global_idx in enumerate(te):
                gmap[int(group_ids[global_idx])].append(loc)
            fold_objs.append(dict(yt=y[te], groups=list(gmap.values()), p=preds_p, b=preds_b))

        # Exact point estimates (arithmetic mean across 5 test folds)
        point_est = {}
        for m in needed:
            vals = np.array([fast_metrics(fo["yt"], fo["p"][m], fo["b"][m]) for fo in fold_objs])
            point_est[m] = vals.mean(axis=0)

        # Stratified-by-fold object-group paired Bootstrap (B=10,000)
        boot_mat = {m: np.zeros((n_boot, 3), dtype=np.float64) for m in needed}
        for fo in fold_objs:
            fg = fo["groups"]
            ng = len(fg)
            yt = fo["yt"]
            for b_i in range(n_boot):
                draw = rng.integers(0, ng, size=ng)
                idx = np.array([loc for gi in draw for loc in fg[gi]], dtype=np.int32)
                yt_b = yt[idx]
                for m in needed:
                    boot_mat[m][b_i] += fast_metrics(yt_b, fo["p"][m][idx], fo["b"][m][idx])
        for m in needed:
            boot_mat[m] /= 5.0

        part_rows = []
        for ma, mb, desc in comparisons:
            for m_i, mname in enumerate(("mAP", "EM", "Micro-F1")):
                diff_obs = float(point_est[ma][m_i] - point_est[mb][m_i])
                diffs = boot_mat[ma][:, m_i] - boot_mat[mb][:, m_i]
                ci_lo, ci_hi = np.percentile(diffs, [2.5, 97.5])
                p_pos = (np.sum(diffs <= 0.0) + 1) / (n_boot + 1)
                p_neg = (np.sum(diffs >= 0.0) + 1) / (n_boot + 1)
                p_two = float(min(1.0, 2.0 * min(p_pos, p_neg)))
                sd_d = float(diffs.std(ddof=1))
                eff_z = diff_obs / sd_d if sd_d > 1e-9 else 0.0
                part_rows.append(dict(
                    partition=part, comparison=desc, model_a=ma, model_b=mb, metric=mname,
                    val_a=round(float(point_est[ma][m_i]), 2), val_b=round(float(point_est[mb][m_i]), 2),
                    delta=round(diff_obs, 2), ci95_lo=round(float(ci_lo), 2), ci95_hi=round(float(ci_hi), 2),
                    p_raw=round(p_two, 5), z_effect=round(eff_z, 2),
                ))

        # Holm-Bonferroni correction within each (partition, metric) family
        for mname in ("mAP", "EM", "Micro-F1"):
            fam = [r for r in part_rows if r["metric"] == mname]
            order = np.argsort([r["p_raw"] for r in fam])
            m_tot = len(fam)
            running_max = 0.0
            for rank, idx in enumerate(order):
                adj = min(1.0, fam[idx]["p_raw"] * (m_tot - rank))
                running_max = max(running_max, adj)
                fam[idx]["p_holm"] = round(running_max, 5)
                fam[idx]["sig_05"] = "Yes" if running_max < 0.05 else "No"

        all_rows.extend(part_rows)

    with open(OUT_DIR / "exp5_bootstrap_significance.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)

    for mname in ("mAP", "EM", "Micro-F1"):
        print(f"\n=== Bootstrap Paired Significance ({mname}, 379 groups, B={n_boot}) ===")
        for r in all_rows:
            if r["metric"] == mname:
                print(f"  Part {r['partition']} | {r['comparison']:36s} | {r['val_a']:5.2f} vs {r['val_b']:5.2f} | "
                      f"Δ={r['delta']:+5.2f} [{r['ci95_lo']:+5.2f}, {r['ci95_hi']:+5.2f}] | "
                      f"p={r['p_raw']:.4f} | p_holm={r['p_holm']:.4f} ({r['sig_05']})")


if __name__ == "__main__":
    main()
