#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Supplementary Experiments 1, 3, 5, and 9b on cached Partition A & B fold predictions
(502 cleaned AIC+CMA museum photographs, 379 title+medium groups, 32 attributes).

Strict leakage discipline:
  - Every fusion weight, adaptive parameter, and operating threshold is fitted ONLY on
    each fold's training/validation split and evaluated strictly on the held-out test fold.
  - Partition A (seed 42) and Partition B (seed 2026) are analyzed separately; their 10 folds
    are NEVER pooled as independent observations.

Outputs written to `paper/revised/source_data/`:
  - exp1_alpha_grid.csv               : Full 12-point alpha sweep (Part A & B)
  - exp1_adaptive_fusion.csv          : Fixed vs Val-Selected vs Adaptive fusion summary
  - exp3_longtail_summary.csv         : Head / Medium / Tail performance across models
  - exp3_per_class_ap.csv             : Per-attribute frequency, category, and AP comparison
  - exp3_zero_pos_analysis.csv        : Zero-positive-in-train attribute analysis
  - exp5_bootstrap_significance.csv   : 10,000-replicate grouped paired Bootstrap + Holm-Bonferroni
  - exp9b_completion_full.csv         : 385-record completion including Multi-view Ridge
"""

import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score

ROOT = Path(__file__).resolve().parents[3]  # yunjin-ml-paper/
SUPP = ROOT / "supplement"
OUT_DIR = ROOT / "paper" / "revised" / "source_data"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def fit_threshold_and_eval(val_p, test_p, y_val, y_test):
    """Fit single global threshold on validation split (exact match, tie-break micro-F1) and evaluate on test."""
    ref = y_val.astype(bool)
    truth = y_test.astype(bool)
    th = np.unique(np.quantile(val_p, np.linspace(0.0, 1.0, 501)))
    pred = val_p[None, :, :] >= th[:, None, None]
    exact = (pred == ref).all(axis=2).sum(1)
    f1 = 2 * (pred & ref).sum((1, 2)) / np.maximum(pred.sum((1, 2)) + ref.sum(), 1)
    j = int(np.argmax(exact + 0.5 * f1))
    tau = float(th[j])
    test_bin = test_p >= tau

    mask = (truth.sum(0) > 0) & (truth.sum(0) < len(y_test))
    ap = average_precision_score(truth[:, mask], test_p[:, mask], average=None)
    return dict(
        threshold=tau,
        mAP=float(ap.mean() * 100.0),
        exact=float((test_bin == truth).all(1).mean() * 100.0),
        micro=float(f1_score(truth, test_bin, average="micro", zero_division=0) * 100.0),
        macro=float(f1_score(truth[:, mask], test_bin[:, mask], average="macro", zero_division=0) * 100.0),
        test_bin=test_bin,
    )


def val_map(scores, y_val):
    truth = y_val.astype(bool)
    mask = (truth.sum(0) > 0) & (truth.sum(0) < len(y_val))
    return float(average_precision_score(truth[:, mask], scores[:, mask], average=None).mean() * 100.0)


def load_partition(part_name):
    folder = SUPP / ("recognition" if part_name == "A" else "recheck")
    folds = []
    for i in range(5):
        ker = np.load(folder / f"kernel_G{i}.npz")
        all_s = np.load(folder / f"all_G{i}.npz")
        tr, va, te = ker["tr"], ker["va"], ker["te"]
        y = ker["truth"]
        v = len(va)
        counts = y[tr].sum(0)
        wt = np.sqrt(np.maximum(len(tr) - counts, 1) / np.maximum(counts, 1)).clip(1, 5)
        p_full = all_s["full"]
        q_full = p_full / (p_full + wt * (1.0 - p_full) + 1e-12)
        folds.append(dict(
            fold=i, tr=tr, va=va, te=te, y=y, v=v, counts=counts, wt=wt,
            r=all_s["multiview"], q=q_full, p_raw=p_full, scores=all_s,
        ))
    return folds


def run_exp1_adaptive_fusion(part_folds):
    """Exp 1: 12-point alpha sweep + strict val-selected alpha* + lightweight adaptive fusion."""
    alpha_grid = [0.0, 0.1, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    grid_rows = []
    summary_rows = []
    oof_extra = {}  # part -> method -> (502, 32) continuous & binary OOF arrays

    for part, folds in part_folds.items():
        oof_extra[part] = {}
        # 1a. Full 12-point fixed-alpha sweep (descriptive sensitivity)
        for alpha in alpha_grid:
            f_res = []
            for f in folds:
                u = (1.0 - alpha) * f["r"] + alpha * f["q"]
                v = f["v"]
                f_res.append(fit_threshold_and_eval(u[:v], u[v:], f["y"][f["va"]], f["y"][f["te"]]))
            grid_rows.append(dict(
                partition=part, alpha=alpha,
                mAP=round(np.mean([x["mAP"] for x in f_res]), 2),
                mAP_sd=round(np.std([x["mAP"] for x in f_res], ddof=1), 2),
                exact=round(np.mean([x["exact"] for x in f_res]), 2),
                exact_sd=round(np.std([x["exact"] for x in f_res], ddof=1), 2),
                micro=round(np.mean([x["micro"] for x in f_res]), 2),
                micro_sd=round(np.std([x["micro"] for x in f_res], ddof=1), 2),
                macro=round(np.mean([x["macro"] for x in f_res]), 2),
                macro_sd=round(np.std([x["macro"] for x in f_res], ddof=1), 2),
            ))

        # 1b. Compare leak-free fusion strategies per fold (hyperparams chosen ONLY on val!)
        method_folds = defaultdict(list)
        chosen_alphas = defaultdict(list)
        oof_cont = {k: np.zeros((502, 32), dtype=np.float64) for k in
                    ("ridge_only", "thma_only", "fixed_0.5", "val_global_alpha", "freq_adaptive", "conf_adaptive", "agree_adaptive")}
        oof_bin = {k: np.zeros((502, 32), dtype=bool) for k in oof_cont}

        for f in folds:
            v = f["v"]
            r_va, r_te = f["r"][:v], f["r"][v:]
            q_va, q_te = f["q"][:v], f["q"][v:]
            y_va, y_te = f["y"][f["va"]], f["y"][f["te"]]
            te = f["te"]

            # Baselines
            for name, u_va, u_te in [
                ("ridge_only", r_va, r_te),
                ("thma_only",  q_va, q_te),
                ("fixed_0.5",  0.5 * (r_va + q_va), 0.5 * (r_te + q_te)),
            ]:
                res = fit_threshold_and_eval(u_va, u_te, y_va, y_te)
                method_folds[name].append(res)
                oof_cont[name][te] = u_te
                oof_bin[name][te] = res["test_bin"]

            # Strategy A: Validation-selected global alpha* from alpha_grid
            best_a, best_vm = 0.5, -1.0
            for a in alpha_grid:
                vm = val_map((1.0 - a) * r_va + a * q_va, y_va)
                if vm > best_vm:
                    best_vm, best_a = vm, a
            chosen_alphas["val_global_alpha"].append(best_a)
            res = fit_threshold_and_eval((1.0 - best_a) * r_va + best_a * q_va,
                                         (1.0 - best_a) * r_te + best_a * q_te, y_va, y_te)
            method_folds["val_global_alpha"].append(res)
            oof_cont["val_global_alpha"][te] = (1.0 - best_a) * r_te + best_a * q_te
            oof_bin["val_global_alpha"][te] = res["test_bin"]

            # Strategy B: Frequency-aware per-class alpha_c = clip(a0 + b * rarity_c, 0, 1)
            # rarity_c in [0, 1]: 0 for most frequent class in train fold, 1 for rarest
            log_n = np.log1p(f["counts"])
            rarity = 1.0 - log_n / max(log_n.max(), 1e-8)
            best_cfg, best_vm = (best_a, 0.0), -1.0
            for a0 in [0.1, 0.2, 0.25, 0.3, 0.4, 0.5]:
                for b in [-0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3]:
                    ac = np.clip(a0 + b * rarity, 0.0, 1.0)[None, :]
                    vm = val_map((1.0 - ac) * r_va + ac * q_va, y_va)
                    if vm > best_vm:
                        best_vm, best_cfg = vm, (a0, b)
            a0, b = best_cfg
            ac = np.clip(a0 + b * rarity, 0.0, 1.0)[None, :]
            chosen_alphas["freq_adaptive"].append(f"({a0},{b:+.1f})")
            res = fit_threshold_and_eval((1.0 - ac) * r_va + ac * q_va,
                                         (1.0 - ac) * r_te + ac * q_te, y_va, y_te)
            method_folds["freq_adaptive"].append(res)
            oof_cont["freq_adaptive"][te] = (1.0 - ac) * r_te + ac * q_te
            oof_bin["freq_adaptive"][te] = res["test_bin"]

            # Strategy C: Confidence-aware per-sample fusion: alpha_{i,c} = clip(a0 + g*(|2q-1| - 0.5), 0, 1)
            conf_va = np.abs(2.0 * q_va - 1.0) - 0.5
            conf_te = np.abs(2.0 * q_te - 1.0) - 0.5
            best_cfg, best_vm = (best_a, 0.0), -1.0
            for a0 in [0.15, 0.2, 0.25, 0.3, 0.4]:
                for g in [-0.3, -0.15, 0.0, 0.15, 0.3]:
                    al = np.clip(a0 + g * conf_va, 0.0, 1.0)
                    vm = val_map((1.0 - al) * r_va + al * q_va, y_va)
                    if vm > best_vm:
                        best_vm, best_cfg = vm, (a0, g)
            a0, g = best_cfg
            al_va = np.clip(a0 + g * conf_va, 0.0, 1.0)
            al_te = np.clip(a0 + g * conf_te, 0.0, 1.0)
            chosen_alphas["conf_adaptive"].append(f"({a0},{g:+.2f})")
            res = fit_threshold_and_eval((1.0 - al_va) * r_va + al_va * q_va,
                                         (1.0 - al_te) * r_te + al_te * q_te, y_va, y_te)
            method_folds["conf_adaptive"].append(res)
            oof_cont["conf_adaptive"][te] = (1.0 - al_te) * r_te + al_te * q_te
            oof_bin["conf_adaptive"][te] = res["test_bin"]

            # Strategy D: Branch-agreement adaptive fusion: alpha_{i,c} = clip(a0 + g*(1 - |r - q|), 0, 1)
            ag_va = np.clip(1.0 - np.abs(r_va - q_va), 0.0, 1.0) - 0.5
            ag_te = np.clip(1.0 - np.abs(r_te - q_te), 0.0, 1.0) - 0.5
            best_cfg, best_vm = (best_a, 0.0), -1.0
            for a0 in [0.15, 0.2, 0.25, 0.3, 0.4]:
                for g in [-0.3, -0.15, 0.0, 0.15, 0.3]:
                    al = np.clip(a0 + g * ag_va, 0.0, 1.0)
                    vm = val_map((1.0 - al) * r_va + al * q_va, y_va)
                    if vm > best_vm:
                        best_vm, best_cfg = vm, (a0, g)
            a0, g = best_cfg
            al_va = np.clip(a0 + g * ag_va, 0.0, 1.0)
            al_te = np.clip(a0 + g * ag_te, 0.0, 1.0)
            chosen_alphas["agree_adaptive"].append(f"({a0},{g:+.2f})")
            res = fit_threshold_and_eval((1.0 - al_va) * r_va + al_va * q_va,
                                         (1.0 - al_te) * r_te + al_te * q_te, y_va, y_te)
            method_folds["agree_adaptive"].append(res)
            oof_cont["agree_adaptive"][te] = (1.0 - al_te) * r_te + al_te * q_te
            oof_bin["agree_adaptive"][te] = res["test_bin"]

        oof_extra[part] = (oof_cont, oof_bin)
        for name in ("ridge_only", "thma_only", "fixed_0.5", "val_global_alpha",
                     "freq_adaptive", "conf_adaptive", "agree_adaptive"):
            fr = method_folds[name]
            summary_rows.append(dict(
                partition=part, method=name,
                selected=str(chosen_alphas.get(name, ["fixed"])),
                mAP=round(np.mean([x["mAP"] for x in fr]), 2),
                mAP_sd=round(np.std([x["mAP"] for x in fr], ddof=1), 2),
                exact=round(np.mean([x["exact"] for x in fr]), 2),
                exact_sd=round(np.std([x["exact"] for x in fr], ddof=1), 2),
                micro=round(np.mean([x["micro"] for x in fr]), 2),
                micro_sd=round(np.std([x["micro"] for x in fr], ddof=1), 2),
                macro=round(np.mean([x["macro"] for x in fr]), 2),
                macro_sd=round(np.std([x["macro"] for x in fr], ddof=1), 2),
            ))

    write_csv(OUT_DIR / "exp1_alpha_grid.csv", grid_rows)
    write_csv(OUT_DIR / "exp1_adaptive_fusion.csv", summary_rows)
    return summary_rows, oof_extra


def run_exp3_longtail(part_folds, oof_extra):
    """Exp 3: Long-tailed recognition across Head (>50), Medium (16-50), Tail (<=15) + per-class AP."""
    keep = json.load(open(SUPP / "keep.json"))
    cache = torch.load(ROOT / "data/cache/yunjin_bimm_siglip_cache.pt", weights_only=False, map_location="cpu")
    labels_meta = cache["active_labels"]

    models_list = [
        ("linear",           "Linear Probe"),
        ("coop",             "CoOp-style"),
        ("dual",             "DualCoOp-style"),
        ("global_ridge",     "Global Ridge"),
        ("multiview",        "Multi-view Ridge"),
        ("full",             "THMA-Net"),
        ("noGraph",          "THMA w/o Graph"),
        ("noMHN",            "THMA w/o MHN"),
        ("mix_full",         "Fused (α=0.50)"),
        ("val_global_alpha", "Fused (Val-α*)"),
    ]

    lt_summary = []
    per_class_rows = []
    zero_pos_rows = []

    for part, folds in part_folds.items():
        oof_cont_extra, oof_bin_extra = oof_extra[part]
        y_all = folds[0]["y"].astype(bool)
        tot_counts = y_all.sum(0)

        # Track zero-positive-in-train classes per fold
        for f in folds:
            tr_cnt = f["y"][f["tr"]].sum(0)
            te_cnt = f["y"][f["te"]].sum(0)
            for c_idx in range(32):
                if tr_cnt[c_idx] == 0:
                    zero_pos_rows.append(dict(
                        partition=part, fold=f["fold"], class_idx=c_idx,
                        term_en=labels_meta[c_idx]["termEn"],
                        category=labels_meta[c_idx]["category"],
                        total_502=int(tot_counts[c_idx]),
                        train_pos=0, test_pos=int(te_cnt[c_idx]),
                    ))

        # Collect OOF scores & thresholded binary predictions for each model
        model_oof_p = {}
        model_oof_b = {}
        fold_bucket_stats = {mkey: defaultdict(list) for mkey, _ in models_list}

        for mkey, mlabel in models_list:
            oof_p = np.zeros((502, 32), dtype=np.float64)
            oof_b = np.zeros((502, 32), dtype=bool)
            for f in folds:
                te = f["te"]
                v = f["v"]
                if mkey == "val_global_alpha":
                    p_te = oof_cont_extra["val_global_alpha"][te]
                    b_te = oof_bin_extra["val_global_alpha"][te]
                else:
                    P = f["scores"][mkey]
                    res = fit_threshold_and_eval(P[:v], P[v:], f["y"][f["va"]], f["y"][te])
                    p_te = P[v:]
                    b_te = res["test_bin"]
                oof_p[te] = p_te
                oof_b[te] = b_te

                # Fold-specific frequency buckets defined STRICTLY on training fold counts:
                # Head: train_pos >= 30 (~>=50 in full 502), Medium: 10 <= train_pos < 30, Tail: 1 <= train_pos < 10
                tr_c = f["y"][f["tr"]].sum(0)
                truth = f["y"][te].astype(bool)
                valid = (truth.sum(0) > 0) & (truth.sum(0) < len(te))
                for bname, cond in [
                    ("Head (tr>=30)",    (tr_c >= 30) & valid),
                    ("Medium (10-29)",   (tr_c >= 10) & (tr_c < 30) & valid),
                    ("Tail (1-9)",       (tr_c >= 1) & (tr_c < 10) & valid),
                    ("Tail (incl. 0)",   (tr_c < 10) & valid),
                ]:
                    idxs = np.where(cond)[0]
                    if len(idxs) == 0:
                        continue
                    aps = average_precision_score(truth[:, idxs], p_te[:, idxs], average=None)
                    mf1 = f1_score(truth[:, idxs], b_te[:, idxs], average="macro", zero_division=0) * 100.0
                    mpr = precision_score(truth[:, idxs], b_te[:, idxs], average="macro", zero_division=0) * 100.0
                    mrc = recall_score(truth[:, idxs], b_te[:, idxs], average="macro", zero_division=0) * 100.0
                    fold_bucket_stats[mkey][bname].append((aps.mean() * 100.0, mf1, mpr, mrc, len(idxs)))

            model_oof_p[mkey] = oof_p
            model_oof_b[mkey] = oof_b

            for bname in ("Head (tr>=30)", "Medium (10-29)", "Tail (1-9)", "Tail (incl. 0)"):
                arr = np.array(fold_bucket_stats[mkey][bname])
                lt_summary.append(dict(
                    partition=part, model=mkey, label=mlabel, bucket=bname,
                    avg_classes=round(arr[:, 4].mean(), 1),
                    mAP=round(arr[:, 0].mean(), 2), mAP_sd=round(arr[:, 0].std(ddof=1), 2),
                    macro_F1=round(arr[:, 1].mean(), 2),
                    precision=round(arr[:, 2].mean(), 2),
                    recall=round(arr[:, 3].mean(), 2),
                ))

        # Per-class pooled OOF AP (using all 502 OOF test predictions for each of the 32 classes)
        for c_idx in range(32):
            cnt = int(tot_counts[c_idx])
            grp = "Head" if cnt > 50 else ("Medium" if cnt >= 16 else "Tail")
            row = dict(
                partition=part, class_idx=c_idx, term_en=labels_meta[c_idx]["termEn"],
                category=labels_meta[c_idx]["category"], total_502=cnt, group=grp,
            )
            for mkey, _ in models_list:
                if cnt > 0 and cnt < 502:
                    ap_c = average_precision_score(y_all[:, c_idx], model_oof_p[mkey][:, c_idx]) * 100.0
                else:
                    ap_c = np.nan
                row[f"AP_{mkey}"] = round(float(ap_c), 2)
            row["delta_val_minus_ridge"] = round(row["AP_val_global_alpha"] - row["AP_multiview"], 2)
            row["delta_fused_minus_thma"] = round(row["AP_mix_full"] - row["AP_full"], 2)
            per_class_rows.append(row)

    write_csv(OUT_DIR / "exp3_longtail_summary.csv", lt_summary)
    write_csv(OUT_DIR / "exp3_per_class_ap.csv", per_class_rows)
    write_csv(OUT_DIR / "exp3_zero_pos_analysis.csv", zero_pos_rows)
    return lt_summary, per_class_rows


def run_exp5_bootstrap(part_folds, oof_extra, n_boot=10000):
    """Exp 5: 10,000-replicate object-group paired Bootstrap + Holm-Bonferroni correction."""
    keep = json.load(open(SUPP / "keep.json"))
    cache = torch.load(ROOT / "data/cache/yunjin_bimm_siglip_cache.pt", weights_only=False, map_location="cpu")

    # Reconstruct exact 379 title+medium groups used in grouped CV
    def norm_str(t):
        return re.sub(r"[\W_]+", " ", (t or "").casefold()).strip()

    group_map = defaultdict(list)
    for idx_502, orig_idx in enumerate(keep):
        s = cache["samples"][orig_idx]
        gkey = norm_str(s.get("title", "")) + " || " + norm_str(s.get("medium", ""))
        group_map[gkey].append(idx_502)
    groups = list(group_map.values())
    n_groups = len(groups)
    print(f"[Exp 5 Bootstrap] Reconstructed {n_groups} object groups across 502 images.")

    comparisons = [
        ("mix_full",         "full",         "Fused (α=0.50) vs THMA-Net"),
        ("mix_full",         "multiview",    "Fused (α=0.50) vs Multi-view Ridge"),
        ("mix_full",         "global_ridge", "Fused (α=0.50) vs Global Ridge"),
        ("mix_full",         "coop",         "Fused (α=0.50) vs CoOp-style"),
        ("mix_full",         "linear",       "Fused (α=0.50) vs Linear Probe"),
        ("val_global_alpha", "multiview",    "Fused (Val-α*) vs Multi-view Ridge"),
        ("val_global_alpha", "full",         "Fused (Val-α*) vs THMA-Net"),
        ("val_global_alpha", "coop",         "Fused (Val-α*) vs CoOp-style"),
        ("val_global_alpha", "linear",       "Fused (Val-α*) vs Linear Probe"),
        ("multiview",        "global_ridge", "Multi-view Ridge vs Global Ridge"),
    ]

    boot_rows = []
    rng = np.random.default_rng(2026)

    for part, folds in part_folds.items():
        oof_cont_extra, oof_bin_extra = oof_extra[part]
        y_all = folds[0]["y"].astype(bool)

        # Gather OOF continuous & binary predictions for all compared models
        needed = sorted({m for a, b, _ in comparisons for m in (a, b)})
        oof_p = {}
        oof_b = {}
        for m in needed:
            if m == "val_global_alpha":
                oof_p[m] = oof_cont_extra["val_global_alpha"]
                oof_b[m] = oof_bin_extra["val_global_alpha"]
            else:
                P_oof = np.zeros((502, 32), dtype=np.float64)
                B_oof = np.zeros((502, 32), dtype=bool)
                for f in folds:
                    te = f["te"]; v = f["v"]
                    P = f["scores"][m]
                    res = fit_threshold_and_eval(P[:v], P[v:], f["y"][f["va"]], f["y"][te])
                    P_oof[te] = P[v:]
                    B_oof[te] = res["test_bin"]
                oof_p[m] = P_oof
                oof_b[m] = B_oof

        # Pre-generate group bootstrap sample indices (n_boot x n_groups) -> flat sample index lists
        # For speed on mAP over 10,000 replicates, vectorize using fast group-weight AP or exact sample resampling
        # Note: computing exact average_precision_score for 10,000 replicates on 502x32 takes ~10-15s!
        part_raw = []
        # Pre-draw group indices once per partition so all paired comparisons share exact replicates
        boot_indices = []
        for _ in range(n_boot):
            g_draw = rng.integers(0, n_groups, size=n_groups)
            idx_list = [idx for gi in g_draw for idx in groups[gi]]
            boot_indices.append(np.array(idx_list, dtype=np.int32))

        def fast_oof_metrics(P_arr, B_arr, idx):
            yt = y_all[idx]
            yp = P_arr[idx]
            yb = B_arr[idx]
            # Vectorized fast AP across valid classes:
            # Sort descending along axis 0
            order = np.argsort(-yp, axis=0, kind="mergesort")
            yt_sorted = np.take_along_axis(yt, order, axis=0)
            pos_counts = yt_sorted.sum(axis=0)
            valid = (pos_counts > 0) & (pos_counts < len(idx))
            tp_cum = np.cumsum(yt_sorted[:, valid], axis=0)
            ranks = np.arange(1, len(idx) + 1)[:, None]
            prec = tp_cum / ranks
            ap_valid = (prec * yt_sorted[:, valid]).sum(axis=0) / pos_counts[valid]
            mAP = float(ap_valid.mean() * 100.0)
            exact = float((yb == yt).all(axis=1).mean() * 100.0)
            tp = (yb & yt).sum()
            micro = float(2.0 * tp / max(yb.sum() + yt.sum(), 1) * 100.0)
            return mAP, exact, micro

        # Evaluate every model on all 10,000 shared bootstrap replicates ONCE!
        full_idx = np.arange(502, dtype=np.int32)
        point_est = {m: fast_oof_metrics(oof_p[m], oof_b[m], full_idx) for m in needed}
        boot_mat = {m: np.empty((n_boot, 3), dtype=np.float64) for m in needed}
        for b_i, idx in enumerate(boot_indices):
            for m in needed:
                boot_mat[m][b_i] = fast_oof_metrics(oof_p[m], oof_b[m], idx)

        for ma, mb, desc in comparisons:
            for m_i, mname in enumerate(("mAP", "EM", "Micro-F1")):
                diff_obs = point_est[ma][m_i] - point_est[mb][m_i]
                diffs = boot_mat[ma][:, m_i] - boot_mat[mb][:, m_i]
                ci_lo, ci_hi = np.percentile(diffs, [2.5, 97.5])
                p_pos = (np.sum(diffs <= 0.0) + 1) / (n_boot + 1)
                p_neg = (np.sum(diffs >= 0.0) + 1) / (n_boot + 1)
                p_two = float(min(1.0, 2.0 * min(p_pos, p_neg)))
                sd_d = float(diffs.std(ddof=1))
                eff_d = diff_obs / sd_d if sd_d > 1e-9 else 0.0
                part_raw.append(dict(
                    partition=part, comparison=desc, model_a=ma, model_b=mb, metric=mname,
                    val_a=round(point_est[ma][m_i], 2), val_b=round(point_est[mb][m_i], 2),
                    delta=round(diff_obs, 2), ci95_lo=round(float(ci_lo), 2), ci95_hi=round(float(ci_hi), 2),
                    p_raw=round(p_two, 5), z_effect=round(eff_d, 2),
                ))

        # Apply Holm-Bonferroni correction within each (partition, metric) family of 10 comparisons
        for mname in ("mAP", "EM", "Micro-F1"):
            fam = [r for r in part_raw if r["metric"] == mname]
            order = np.argsort([r["p_raw"] for r in fam])
            m_tot = len(fam)
            running_max = 0.0
            for rank, idx in enumerate(order):
                adj = min(1.0, fam[idx]["p_raw"] * (m_tot - rank))
                running_max = max(running_max, adj)
                fam[idx]["p_holm"] = round(running_max, 5)
                fam[idx]["sig_05"] = "Yes" if running_max < 0.05 else "No"

        boot_rows.extend(part_raw)

    write_csv(OUT_DIR / "exp5_bootstrap_significance.csv", boot_rows)
    return boot_rows


def run_exp9b_completion():
    """Exp 9b: Add standalone Multi-view Ridge alongside THMA-Net and Fused in 385-record completion."""
    sys.path.insert(0, str(SUPP))
    import bridge as br

    counts_502 = {k: sum(k in br.support(br.s[j]) for j in range(len(br.s))) for k in range(len(br.vocab))}
    order = sorted(range(len(br.vocab)), key=lambda k: -counts_502[k])
    common_set, specific_set = set(order[:3]), set(order[3:])

    rows = []
    for mode_key, mode_label in [
        ("full",      "THMA-Net (pre-fusion)"),
        ("multiview", "Multi-view Ridge"),
        ("mix_full",  "Fused (α=0.50)"),
    ]:
        tot_all, tot_com, tot_spec = defaultdict(list), defaultdict(list), defaultdict(list)
        for fold in range(5):
            stem = br.d / "out" / "group" / f"same_full_G{fold}_0"
            o = json.load(open(str(stem) + ".json"))
            all_f = np.load(br.d / "recognition" / f"all_G{fold}.npz")
            v_len = len(o["val"])
            pred = all_f[mode_key][v_len:][:, br.ix]
            te_idx = o["test"]
            train_counts = np.array([
                sum(br.a["active_labels"][col]["id"] in br.s[j]["active_term_ids"] for j in o["train"])
                for col in br.ix
            ])
            for loc, pos in enumerate(te_idx):
                item = br.s[pos]
                ref = br.support(item)
                if len(ref) < 2:
                    continue
                donor = [n for n, j in enumerate(te_idx) if n != loc and br.s[j]["source"] == item["source"]]
                i_all, i_com, i_spec = defaultdict(list), defaultdict(list), defaultdict(list)
                for x in ref:
                    rem = set(ref) - {x}
                    def rec(v, tset):
                        if not tset:
                            return None
                        top = [int(k) for k in np.argsort(-v, kind="stable") if k != x][:2]
                        return len(set(top) & tset) / len(tset)
                    for arm, v in [("image", pred[loc]), ("freq", train_counts)]:
                        i_all[arm].append(rec(v, rem))
                        if rem & common_set:
                            i_com[arm].append(rec(v, rem & common_set))
                        if rem & specific_set:
                            i_spec[arm].append(rec(v, rem & specific_set))
                    i_all["shuffle"].append(np.mean([rec(pred[j], rem) for j in donor]))
                    if rem & common_set:
                        i_com["shuffle"].append(np.mean([rec(pred[j], rem & common_set) for j in donor]))
                    if rem & specific_set:
                        i_spec["shuffle"].append(np.mean([rec(pred[j], rem & specific_set) for j in donor]))
                for arm in ("image", "freq", "shuffle"):
                    tot_all[arm].append(np.mean(i_all[arm]))
                    if i_com[arm]:
                        tot_com[arm].append(np.mean(i_com[arm]))
                    if i_spec[arm]:
                        tot_spec[arm].append(np.mean(i_spec[arm]))
        rows.append(dict(
            predictor=mode_label,
            all_recall=round(np.mean(tot_all["image"]) * 100.0, 2),
            common_recall=round(np.mean(tot_com["image"]) * 100.0, 2),
            specific_recall=round(np.mean(tot_spec["image"]) * 100.0, 2),
            shuffle_all=round(np.mean(tot_all["shuffle"]) * 100.0, 2),
            shuffle_specific=round(np.mean(tot_spec["shuffle"]) * 100.0, 2),
            freq_all=round(np.mean(tot_all["freq"]) * 100.0, 2),
            freq_specific=round(np.mean(tot_spec["freq"]) * 100.0, 2),
        ))

    write_csv(OUT_DIR / "exp9b_completion_full.csv", rows)
    return rows


def main():
    part_folds = {"A": load_partition("A"), "B": load_partition("B")}

    print("=== Running Exp 1: Adaptive Fusion ===")
    exp1_rows, oof_extra = run_exp1_adaptive_fusion(part_folds)
    for r in exp1_rows:
        print(f"  Part {r['partition']} | {r['method']:18s} | mAP={r['mAP']:5.2f}±{r['mAP_sd']:4.2f} | "
              f"EM={r['exact']:5.2f}±{r['exact_sd']:4.2f} | MicF1={r['micro']:5.2f}±{r['micro_sd']:4.2f} | "
              f"MacF1={r['macro']:5.2f} | sel={r['selected']}")

    print("\n=== Running Exp 3: Long-Tailed Recognition ===")
    lt_rows, _ = run_exp3_longtail(part_folds, oof_extra)
    for r in lt_rows:
        if r["bucket"] in ("Head (tr>=30)", "Medium (10-29)", "Tail (1-9)"):
            print(f"  Part {r['partition']} | {r['bucket']:15s} | {r['label']:18s} | mAP={r['mAP']:5.2f} | MacF1={r['macro_F1']:5.2f}")

    print("\n=== Running Exp 5: 10,000-Replicate Grouped Paired Bootstrap ===")
    boot_rows = run_exp5_bootstrap(part_folds, oof_extra, n_boot=10000)
    for r in boot_rows:
        if r["metric"] == "mAP":
            print(f"  Part {r['partition']} | {r['comparison']:36s} | ΔmAP={r['delta']:+5.2f} "
                  f"[{r['ci95_lo']:+5.2f}, {r['ci95_hi']:+5.2f}] | p={r['p_raw']:.4f} | p_holm={r['p_holm']:.4f} ({r['sig_05']})")

    print("\n=== Running Exp 9b: 385-Record Completion incl. Multi-view Ridge ===")
    c_rows = run_exp9b_completion()
    for r in c_rows:
        print(" ", r)


if __name__ == "__main__":
    main()
