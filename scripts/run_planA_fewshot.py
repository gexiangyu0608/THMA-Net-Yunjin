#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Plan A Experiment (Item 1): Grouped Few-Shot Learning Curve on Yunjin-BiMM
  - Training fractions: 10%, 20%, 40%, 60%, 80%, 100% of each fold's training object groups
  - Fixed validation and test folds (Partition A, 5 grouped folds, 379 title+medium groups)
  - 5 random seeds per fraction (strictly group-level subsampling; zero object leakage)
  - Models: Zero-shot SigLIP-2, Linear Probe, CoOp-style, Global Ridge, Multi-view Ridge,
            THMA-Net, THMA-Net w/o Graph, and Val-selected Fusion (THMA-Net + MV Ridge)
  - Reports mAP, Micro-F1, Macro-F1, Exact Match (mean +/- SD across seeds & folds)
  - Separately evaluates classes with 0 training positives at each data fraction

Outputs written to `paper/revised/source_data/`:
  - exp_fewshot_summary.csv
  - exp_fewshot_zero_pos.csv
"""

import csv
import json
import os
import re
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for k in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"

import numpy as np
import torch
from PIL import Image
from scipy.linalg import solve
from sklearn.metrics import average_precision_score, f1_score

ROOT = Path(__file__).resolve().parents[3]
SUPP = ROOT / "supplement"
OUT_DIR = ROOT / "paper" / "revised" / "source_data"
OUT_DIR.mkdir(parents=True, exist_ok=True)

ALPHA_GRID = [0.0, 0.1, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
FRACTIONS = [0.10, 0.20, 0.40, 0.60, 0.80, 1.00]
SEEDS = [0, 1, 2, 3, 4]


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def val_map(scores, y_val):
    truth = y_val.astype(bool)
    mask = (truth.sum(0) > 0) & (truth.sum(0) < len(y_val))
    return float(average_precision_score(truth[:, mask], scores[:, mask], average=None).mean() * 100.0)


def fit_thresh_and_eval(val_p, test_p, y_val, y_test, zero_pos_cols):
    ref = y_val.astype(bool)
    truth = y_test.astype(bool)
    th = np.unique(np.quantile(val_p, np.linspace(0.0, 1.0, 501)))
    pred = val_p[None, :, :] >= th[:, None, None]
    exact = (pred == ref).all(axis=2).sum(1)
    f1 = 2 * (pred & ref).sum((1, 2)) / np.maximum(pred.sum((1, 2)) + ref.sum(), 1)
    tau = float(th[int(np.argmax(exact + 0.5 * f1))])
    tb = test_p >= tau

    mask = (truth.sum(0) > 0) & (truth.sum(0) < len(y_test))
    ap_all = average_precision_score(truth[:, mask], test_p[:, mask], average=None)

    z_valid = [c for c in zero_pos_cols if mask[c]]
    if z_valid:
        z_ap = float(np.mean(average_precision_score(truth[:, z_valid], test_p[:, z_valid], average=None)) * 100.0)
    else:
        z_ap = np.nan

    return dict(
        mAP=float(ap_all.mean() * 100.0),
        exact=float((tb == truth).all(1).mean() * 100.0),
        micro=float(f1_score(truth, tb, average="micro", zero_division=0) * 100.0),
        macro=float(f1_score(truth[:, mask], tb[:, mask], average="macro", zero_division=0) * 100.0),
        zero_pos_ap=z_ap,
        n_zero_pos_test_eligible=len(z_valid),
    )


def make_kernel(x, tr, standard=False):
    x = x.astype(np.float64) - x[tr].astype(np.float64).mean(0)
    if standard:
        x = x / np.maximum(x[tr].std(0), 1e-5)
    x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)
    return x @ x[tr].T


def _worker_run_fold(fold_idx):
    """Run all fractions & seeds for one Partition A fold inside an isolated worker process."""
    torch.set_num_threads(1)
    sys.path.insert(0, str(SUPP / "src"))
    import run_paa_experiments as exp

    keep = json.load(open(SUPP / "keep.json"))
    ann = json.load(open(ROOT / "data/yunjin_bimm/annotations.json"))["samples"]
    base = torch.load(ROOT / "data/cache/yunjin_bimm_siglip_cache.pt", map_location="cpu", weights_only=False)
    same_emb = torch.load(SUPP / "out" / "same.pt", map_location="cpu", weights_only=False)
    X_raw = torch.load(SUPP / "out" / "raw.pt", map_location="cpu", weights_only=False)[keep]

    C_502 = dict(base)
    C_502.update(same_emb)
    for k in ("global_vis", "grid_vis", "spectral_vis", "labels"):
        C_502[k] = base[k][keep]
    C_502["samples"] = [base["samples"][i] for i in keep]

    items = [ann[i] for i in keep]
    groups = [re.sub(r"\W+", " ", (x["title"] + " " + x["medium"]).casefold()).strip() for x in items]
    Y_np = C_502["labels"].numpy().astype(float)
    gv_np = C_502["global_vis"].float().numpy()
    gr_np = C_502["grid_vis"].float().numpy()
    sp_np = X_raw.numpy()

    color_list = []
    for s in C_502["samples"]:
        with Image.open(ROOT / "data/yunjin_bimm/images" / (s["sample_id"] + ".jpg")) as im:
            ar = np.array(im.convert("RGB").resize((128, 128)).convert("HSV")).reshape(-1, 3)
        color_list.append(np.sqrt(np.histogramdd(ar, bins=(12, 4, 4), range=[(0, 256)] * 3)[0].ravel() / len(ar)))
    col_np = np.stack(color_list, axis=0)

    ker = np.load(SUPP / "recognition" / f"kernel_G{fold_idx}.npz")
    tr_full, va, te = ker["tr"], ker["va"], ker["te"]
    vt = np.concatenate([va, te])
    v = len(va)
    y_va, y_te = Y_np[va], Y_np[te]

    # Map training samples by object group
    tr_gmap = defaultdict(list)
    for idx in tr_full:
        tr_gmap[groups[int(idx)]].append(int(idx))
    tr_gkeys = sorted(tr_gmap.keys())

    # Zero-shot SigLIP-2 (same for all fractions/seeds on this fold)
    def run_neural(name, C_fold, tr_list, seed):
        preds = []
        orig = exp.compute_multilabel_metrics
        def rec(p, y, *args, **kw):
            if len(p) == len(va) + len(te):
                preds.append(p.copy())
            return orig(p, y, *args, **kw)
        exp.compute_multilabel_metrics = rec
        try:
            args = (C_fold, tr_list, va.tolist(), vt.tolist(), "cpu")
            if name == "zero":
                exp.eval_zero_shot(C_fold, vt.tolist(), "cpu")
            elif name == "linear":
                exp.run_linear_probe(*args, seed=seed)
            elif name == "coop":
                exp.run_thma(*args, use_freq=False, use_hgat=False, use_cooccur=False, use_mhn=False, seed=seed)
            elif name == "noGraph":
                exp.run_thma(*args, use_freq=True, use_hgat=False, use_cooccur=False, use_mhn=True, seed=seed)
            elif name == "full":
                exp.run_thma(*args, use_freq=True, use_hgat=True, use_cooccur=True, use_mhn=True, seed=seed)
        finally:
            exp.compute_multilabel_metrics = orig
        return preds[0]

    C_zero = dict(C_502)
    C_zero["spectral_vis"] = (X_raw - X_raw[tr_full].mean(0)) / X_raw[tr_full].std(0).clamp_min(1e-5)
    p_zero = run_neural("zero", C_zero, tr_full.tolist(), 42)

    records = []
    for frac in FRACTIONS:
        seed_list = [0] if frac == 1.0 else SEEDS
        for sd in seed_list:
            if frac == 1.0:
                tr_sub = tr_full.copy()
                run_seed = 42 + 100 * fold_idx
            else:
                rng = np.random.default_rng(1000 * fold_idx + int(frac * 100) * 17 + sd)
                n_g = max(2, int(round(len(tr_gkeys) * frac)))
                chosen_g = rng.choice(len(tr_gkeys), size=n_g, replace=False)
                tr_sub = np.array(sorted([i for gi in chosen_g for i in tr_gmap[tr_gkeys[gi]]]), dtype=int)
                run_seed = 42 + 100 * fold_idx + sd

            y_tr = Y_np[tr_sub]
            counts = y_tr.sum(0)
            zero_pos_cols = [c for c in range(32) if counts[c] == 0]
            wt = np.sqrt(np.maximum(len(tr_sub) - counts, 1.0) / np.maximum(counts, 1.0)).clip(1.0, 5.0)
            mu = y_tr.mean(0)

            # Kernels on tr_sub
            G = make_kernel(gv_np, tr_sub)
            M = make_kernel(gr_np.mean(1), tr_sub)
            T = make_kernel(gr_np.std(1), tr_sub)
            H = make_kernel(sp_np, tr_sub, standard=True)
            Ch = make_kernel(col_np, tr_sub)
            K = 0.30 * G + 0.20 * M + 0.15 * T + 0.10 * H + 0.10 * Ch + 0.15 * (G * G)

            A_g = solve(G[tr_sub] + 0.3 * np.eye(len(tr_sub)), y_tr - mu, assume_a="pos")
            r_glob = mu + G[vt] @ A_g
            A_mv = solve(K[tr_sub] + 0.3 * np.eye(len(tr_sub)), y_tr - mu, assume_a="pos")
            r_mv = mu + K[vt] @ A_mv

            # Fold-standardized spectral features strictly from tr_sub
            C_sub = dict(C_502)
            C_sub["spectral_vis"] = (X_raw - X_raw[tr_sub].mean(0)) / X_raw[tr_sub].std(0).clamp_min(1e-5)

            p_lin = run_neural("linear", C_sub, tr_sub.tolist(), run_seed)
            p_coop = run_neural("coop", C_sub, tr_sub.tolist(), run_seed)
            p_nog = run_neural("noGraph", C_sub, tr_sub.tolist(), run_seed)
            p_thma = run_neural("full", C_sub, tr_sub.tolist(), run_seed)
            q_thma = p_thma / (p_thma + wt * (1.0 - p_thma) + 1e-12)

            # Leak-free Val-selected alpha*
            best_a, best_vm = 0.5, -1.0
            for a in ALPHA_GRID:
                vm = val_map((1.0 - a) * r_mv[:v] + a * q_thma[:v], y_va)
                if vm > best_vm:
                    best_vm, best_a = vm, a
            u_val = (1.0 - best_a) * r_mv + best_a * q_thma

            preds_map = {
                "Zero-shot SigLIP-2": p_zero,
                "Linear Probe": p_lin,
                "CoOp-style": p_coop,
                "Global Ridge": r_glob,
                "Multi-view Ridge": r_mv,
                "THMA-Net w/o Graph": p_nog,
                "THMA-Net": p_thma,
                "Fused (Val-alpha*)": u_val,
            }
            for mname, P in preds_map.items():
                ev = fit_thresh_and_eval(P[:v], P[v:], y_va, y_te, zero_pos_cols)
                records.append(dict(
                    fold=fold_idx, fraction=frac, seed=sd, n_train=int(len(tr_sub)),
                    n_zero_pos_total=len(zero_pos_cols),
                    val_alpha=best_a if mname == "Fused (Val-alpha*)" else np.nan,
                    method=mname, **ev
                ))
    print(f"  [Few-Shot] Fold {fold_idx} completed ({len(records)} eval rows).", flush=True)
    return records


def main():
    t0 = time.time()
    print("=== [Item 1] Grouped Few-Shot Learning Curve on Yunjin-BiMM (Part A, 5 folds x 5 seeds) ===", flush=True)
    all_recs = []
    with ProcessPoolExecutor(max_workers=5) as ex:
        for recs in ex.map(_worker_run_fold, range(5)):
            all_recs.extend(recs)

    # Aggregate: for each (fraction, method), compute per-seed 5-fold mean first, then mean & SD across seeds
    # (and for frac=1.0, SD across 5 folds, plus fold-level SD reported clearly)
    methods = [
        "Zero-shot SigLIP-2", "Linear Probe", "CoOp-style",
        "Global Ridge", "Multi-view Ridge", "THMA-Net w/o Graph",
        "THMA-Net", "Fused (Val-alpha*)"
    ]
    summary_rows = []
    zero_rows = []
    for frac in FRACTIONS:
        sub_f = [r for r in all_recs if r["fraction"] == frac]
        avg_ntr = float(np.mean([r["n_train"] for r in sub_f if r["method"] == "THMA-Net"]))
        avg_z_tot = float(np.mean([r["n_zero_pos_total"] for r in sub_f if r["method"] == "THMA-Net"]))
        avg_z_el = float(np.mean([r["n_zero_pos_test_eligible"] for r in sub_f if r["method"] == "THMA-Net"]))

        for m in methods:
            rows_m = [r for r in sub_f if r["method"] == m]
            # Seed-level 5-fold means (gives seed SD for frac < 1.0)
            seeds_present = sorted({r["seed"] for r in rows_m})
            seed_means = {k: [] for k in ("mAP", "exact", "micro", "macro")}
            for sd in seeds_present:
                rs = [r for r in rows_m if r["seed"] == sd]
                for k in seed_means:
                    seed_means[k].append(float(np.mean([r[k] for r in rs])))
            # Fold-level SD (mean over seeds per fold, then SD over 5 folds)
            fold_means_map = [float(np.mean([r["mAP"] for r in rows_m if r["fold"] == fi])) for fi in range(5)]

            row = dict(
                fraction_pct=int(round(frac * 100)),
                avg_n_train=round(avg_ntr, 1),
                method=m,
                mAP=round(float(np.mean(seed_means["mAP"])), 2),
                mAP_seed_sd=round(float(np.std(seed_means["mAP"], ddof=1)), 2) if len(seeds_present) > 1 else 0.0,
                mAP_fold_sd=round(float(np.std(fold_means_map, ddof=1)), 2),
                exact=round(float(np.mean(seed_means["exact"])), 2),
                exact_seed_sd=round(float(np.std(seed_means["exact"], ddof=1)), 2) if len(seeds_present) > 1 else 0.0,
                micro=round(float(np.mean(seed_means["micro"])), 2),
                micro_seed_sd=round(float(np.std(seed_means["micro"], ddof=1)), 2) if len(seeds_present) > 1 else 0.0,
                macro=round(float(np.mean(seed_means["macro"])), 2),
                macro_seed_sd=round(float(np.std(seed_means["macro"], ddof=1)), 2) if len(seeds_present) > 1 else 0.0,
            )
            summary_rows.append(row)

            z_vals = [r["zero_pos_ap"] for r in rows_m if not np.isnan(r["zero_pos_ap"])]
            zero_rows.append(dict(
                fraction_pct=int(round(frac * 100)),
                avg_n_train=round(avg_ntr, 1),
                avg_zero_pos_train=round(avg_z_tot, 2),
                avg_zero_pos_test_eligible=round(avg_z_el, 2),
                method=m,
                zero_pos_mAP=round(float(np.mean(z_vals)), 2) if z_vals else np.nan,
                zero_pos_mAP_sd=round(float(np.std(z_vals, ddof=1)), 2) if len(z_vals) > 1 else 0.0,
            ))

    write_csv(OUT_DIR / "exp_fewshot_summary.csv", summary_rows)
    write_csv(OUT_DIR / "exp_fewshot_zero_pos.csv", zero_rows)

    print("\n--- Few-Shot mAP Summary (%) ---")
    for frac in FRACTIONS:
        fp = int(round(frac * 100))
        sub = [r for r in summary_rows if r["fraction_pct"] == fp]
        line = f"  {fp:3d}% (n={sub[0]['avg_n_train']:5.1f}) | " + " | ".join(f"{r['method'][:10]}={r['mAP']:5.2f}" for r in sub)
        print(line)
    print("\n--- Zero-Positive-in-Train Classes mAP (%) ---")
    for frac in (0.10, 0.20, 0.40):
        fp = int(round(frac * 100))
        sub = [r for r in zero_rows if r["fraction_pct"] == fp]
        print(f"  {fp:3d}% (zero-pos elig={sub[0]['avg_zero_pos_test_eligible']:.2f}) | "
              + " | ".join(f"{r['method'][:10]}={r['zero_pos_mAP']:5.2f}" for r in sub))
    print(f"\nFew-shot experiment completed in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
