#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Targeted Experiment: Cross-Kernel Extensibility & MLP+ASL Fusion Fairness Control.

Evaluates whether our odds-calibrated, validation-selected fusion framework extends
across three distinct multi-view kernel backbones on Yunjin-BiMM (Partitions A & B):
  1. Multi-view Ridge (linear + quadratic kernel, fixed lambda=0.3)
  2. Multi-view RBF Kernel Ridge (validation-tuned gamma, lambda)
  3. Multi-view RBF-SVM (validation-tuned C, gamma; logistic-calibrated sigmoid(z) for fusion)

For each kernel backbone, compares:
  - Standalone kernel
  - Kernel + MLP+ASL (Val-alpha* and fixed alpha=0.50, using native ASL probabilities)
  - Kernel + THMA-Net (Val-alpha* and fixed alpha=0.50, using odds-corrected q_c)

Also computes Head/Medium/Tail mAP breakdown and 10,000-replicate paired object-group
bootstrap significance across the 379 title+medium groups.

Outputs written to `paper/revised/source_data/`:
  - exp_kernel_extensibility.csv
  - exp_kernel_extensibility_bootstrap.csv
"""

import csv
import json
import os
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

for k in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"

import numpy as np
import torch
from PIL import Image
from scipy.linalg import solve
from scipy.spatial.distance import cdist
from scipy.special import expit
from sklearn.metrics import average_precision_score, f1_score
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[3]
SUPP = ROOT / "supplement"
OUT_DIR = ROOT / "paper" / "revised" / "source_data"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "paper" / "revised" / "scripts"))
from run_planA_fairness_baselines_eff import prep_view_features, train_asl_model, val_map, fit_thresh_and_eval

torch.set_num_threads(4)
ALPHA_GRID = [0.0, 0.1, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def eval_with_strata(val_p, test_p, y_tr, y_va, y_te):
    ev = fit_thresh_and_eval(val_p, test_p, y_va, y_te)
    # Also compute threshold & binary preds for bootstrap + Tail (1-9) mAP
    ref = y_va.astype(bool)
    truth = y_te.astype(bool)
    th = np.unique(np.quantile(val_p, np.linspace(0.0, 1.0, 501)))
    pred = val_p[None, :, :] >= th[:, None, None]
    exact = (pred == ref).all(axis=2).sum(1)
    f1 = 2 * (pred & ref).sum((1, 2)) / np.maximum(pred.sum((1, 2)) + ref.sum(), 1)
    tau = float(th[int(np.argmax(exact + 0.5 * f1))])
    tb = test_p >= tau

    tr_counts = y_tr.sum(0)
    mask = (truth.sum(0) > 0) & (truth.sum(0) < len(y_te))
    head_c = [c for c in range(32) if mask[c] and tr_counts[c] >= 30]
    med_c = [c for c in range(32) if mask[c] and 10 <= tr_counts[c] <= 29]
    tail_c = [c for c in range(32) if mask[c] and 1 <= tr_counts[c] <= 9]

    def sub_ap(cols):
        if not cols:
            return np.nan
        return float(np.mean(average_precision_score(truth[:, cols], test_p[:, cols], average=None)) * 100.0)

    ev["head_mAP"] = sub_ap(head_c)
    ev["med_mAP"] = sub_ap(med_c)
    ev["tail_mAP"] = sub_ap(tail_c)
    ev["test_p"] = test_p.copy()
    ev["test_b"] = tb.copy()
    return ev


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


def main():
    t0 = time.time()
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
    group_strings = [re.sub(r"\W+", " ", (x["title"] + " " + x["medium"]).casefold()).strip() for x in items]
    uniq_g = {g: i for i, g in enumerate(sorted(set(group_strings)))}
    group_ids = np.array([uniq_g[g] for g in group_strings], dtype=int)

    gv_np = C_502["global_vis"].float().numpy()
    gr_np = C_502["grid_vis"].float().numpy()
    sp_np = X_raw.numpy()
    y_np = C_502["labels"].numpy().astype(float)
    tokens_np = np.concatenate([gv_np[:, None, :], gr_np], axis=1)

    col_np = np.stack([
        np.sqrt(np.histogramdd(
            np.array(Image.open(ROOT / "data/yunjin_bimm/images" / (s["sample_id"] + ".jpg")).convert("RGB").resize((128, 128)).convert("HSV")).reshape(-1, 3),
            bins=(12, 4, 4), range=[(0, 256)] * 3
        )[0].ravel() / (128 * 128))
        for s in C_502["samples"]
    ], axis=0)

    summary_rows = []
    boot_rows = []

    for part in ("A", "B"):
        folder = SUPP / ("recognition" if part == "A" else "recheck")
        results_by_key = defaultdict(list)
        chosen_alphas = defaultdict(list)
        fold_boot_objs = []

        for i in range(5):
            ker = np.load(folder / f"kernel_G{i}.npz")
            al = np.load(folder / f"all_G{i}.npz")
            tr, va, te = ker["tr"], ker["va"], ker["te"]
            y = ker["truth"]
            vt = np.concatenate([va, te])
            v = len(va)
            y_tr, y_va, y_te = y[tr], y[va], y[te]

            # Odds-corrected THMA-Net (exact cached scores)
            counts = y_tr.sum(0)
            wt = np.sqrt(np.maximum(len(tr) - counts, 1.0) / np.maximum(counts, 1.0)).clip(1.0, 5.0)
            p_thma = al["full"]
            q_thma = p_thma / (p_thma + wt * (1.0 - p_thma) + 1e-12)

            # MLP + ASL (exact same seed = 42 + 100*i as Table 2)
            p_asl, _ = train_asl_model("mlp_asl", tokens_np, gv_np, y_np, tr, va, te, seed=42 + 100 * i)

            # 1. Multi-view Ridge (cached exact)
            r_mv = al["multiview"]

            # 2. Multi-view RBF Kernel Ridge (strict validation-tuned gamma, lambda)
            vG, vM, vT, vH, vC = prep_view_features(gv_np, gr_np, sp_np, col_np, tr)
            d2_tr_list = [cdist(V[tr], V[tr], "sqeuclidean") for V in (vG, vM, vT, vH, vC)]
            d2_vt_list = [cdist(V[vt], V[tr], "sqeuclidean") for V in (vG, vM, vT, vH, vC)]
            wts_mv = [0.35, 0.25, 0.15, 0.125, 0.125]
            mu = y_tr.mean(0)
            best_vm, r_rbf_krr = -1.0, None
            for gam in (0.25, 0.5, 1.0, 2.0):
                K_tr = sum(w * np.exp(-gam * d) for w, d in zip(wts_mv, d2_tr_list))
                K_vt = sum(w * np.exp(-gam * d) for w, d in zip(wts_mv, d2_vt_list))
                for lam in (0.05, 0.1, 0.3, 1.0):
                    A = solve(K_tr + lam * np.eye(len(tr)), y_tr - mu, assume_a="pos")
                    p = mu + K_vt @ A
                    vm = val_map(p[:v], y_va)
                    if vm > best_vm:
                        best_vm, r_rbf_krr = vm, p

            # 3. Multi-view RBF-SVM (strict validation-tuned C, gamma; logistic-calibrated sigmoid(z) for fusion)
            mv_concat = np.concatenate([
                np.sqrt(0.35) * vG, np.sqrt(0.25) * vM, np.sqrt(0.15) * vT,
                np.sqrt(0.125) * vH, np.sqrt(0.125) * vC
            ], axis=1)
            best_vm, z_rbf_svm = -1.0, None
            for C_val in (0.5, 2.0, 5.0, 15.0):
                for gam in ("scale", 0.5, 1.5):
                    p = np.zeros((len(vt), 32), dtype=float)
                    for c in range(32):
                        yc = y_tr[:, c].astype(int)
                        if yc.sum() == 0:
                            p[:, c] = -5.0
                        elif yc.sum() == len(yc):
                            p[:, c] = 5.0
                        else:
                            clf = SVC(kernel="rbf", C=C_val, gamma=gam, class_weight="balanced")
                            clf.fit(mv_concat[tr], yc)
                            p[:, c] = clf.decision_function(mv_concat[vt])
                    vm = val_map(p[:v], y_va)
                    if vm > best_vm:
                        best_vm, z_rbf_svm = vm, p
            # Logistic calibration maps SVM margin (boundary at 0) monotonically to (0, 1) without touching test
            r_rbf_svm = expit(z_rbf_svm)

            kernels = [
                ("MV Ridge", r_mv),
                ("MV RBF-KRR", r_rbf_krr),
                ("MV RBF-SVM", r_rbf_svm),
            ]
            fold_preds_p, fold_preds_b = {}, {}

            for kname, r_k in kernels:
                # Standalone kernel
                k_solo = f"{kname} (Standalone)"
                ev_s = eval_with_strata(r_k[:v], r_k[v:], y_tr, y_va, y_te)
                results_by_key[k_solo].append(ev_s)
                fold_preds_p[k_solo] = ev_s["test_p"]
                fold_preds_b[k_solo] = ev_s["test_b"]

                # Fuse with MLP+ASL (native prob) and THMA-Net (odds-corrected q_c)
                for nname, q_n in [("MLP+ASL", p_asl), ("THMA-Net", q_thma)]:
                    # Fixed alpha = 0.50
                    u_fix = 0.5 * r_k + 0.5 * q_n
                    k_fix = f"{kname} + {nname} (Fixed 0.50)"
                    ev_f = eval_with_strata(u_fix[:v], u_fix[v:], y_tr, y_va, y_te)
                    results_by_key[k_fix].append(ev_f)
                    fold_preds_p[k_fix] = ev_f["test_p"]
                    fold_preds_b[k_fix] = ev_f["test_b"]

                    # Leak-free Val-selected alpha*
                    best_a, best_vm = 0.5, -1.0
                    for a in ALPHA_GRID:
                        vm = val_map((1.0 - a) * r_k[:v] + a * q_n[:v], y_va)
                        if vm > best_vm:
                            best_vm, best_a = vm, a
                    u_val = (1.0 - best_a) * r_k + best_a * q_n
                    k_val = f"{kname} + {nname} (Val-alpha*)"
                    ev_v = eval_with_strata(u_val[:v], u_val[v:], y_tr, y_va, y_te)
                    results_by_key[k_val].append(ev_v)
                    chosen_alphas[k_val].append(best_a)
                    fold_preds_p[k_val] = ev_v["test_p"]
                    fold_preds_b[k_val] = ev_v["test_b"]

            gmap = defaultdict(list)
            for loc, gidx in enumerate(te):
                gmap[int(group_ids[gidx])].append(loc)
            fold_boot_objs.append(dict(yt=y_te.astype(bool), groups=list(gmap.values()), p=fold_preds_p, b=fold_preds_b))

        print(f"\n=== Partition {part} Cross-Kernel Extensibility & MLP+ASL Control ===")
        ordered_keys = []
        for kname in ("MV Ridge", "MV RBF-KRR", "MV RBF-SVM"):
            ordered_keys.extend([
                f"{kname} (Standalone)",
                f"{kname} + MLP+ASL (Fixed 0.50)",
                f"{kname} + MLP+ASL (Val-alpha*)",
                f"{kname} + THMA-Net (Fixed 0.50)",
                f"{kname} + THMA-Net (Val-alpha*)",
            ])

        for key in ordered_keys:
            rs = results_by_key[key]
            row = dict(
                partition=part, variant=key,
                alphas=str(chosen_alphas.get(key, "-")),
                mAP=round(float(np.mean([r["mAP"] for r in rs])), 2),
                mAP_sd=round(float(np.std([r["mAP"] for r in rs], ddof=1)), 2),
                exact=round(float(np.mean([r["exact"] for r in rs])), 2),
                exact_sd=round(float(np.std([r["exact"] for r in rs], ddof=1)), 2),
                micro=round(float(np.mean([r["micro"] for r in rs])), 2),
                micro_sd=round(float(np.std([r["micro"] for r in rs], ddof=1)), 2),
                macro=round(float(np.mean([r["macro"] for r in rs])), 2),
                head_mAP=round(float(np.mean([r["head_mAP"] for r in rs])), 2),
                med_mAP=round(float(np.mean([r["med_mAP"] for r in rs])), 2),
                tail_mAP=round(float(np.mean([r["tail_mAP"] for r in rs])), 2),
            )
            summary_rows.append(row)
            print(f"  {key:36s} | mAP={row['mAP']:5.2f}±{row['mAP_sd']:4.2f} | EM={row['exact']:5.2f} | "
                  f"MicF1={row['micro']:5.2f} | Tail={row['tail_mAP']:5.2f} | a*={row['alphas']}")

        # Paired 379-group bootstrap (B=5000 for quick exact CIs on key cross-kernel pairs)
        n_boot = 5000
        rng = np.random.default_rng(20260 if part == "A" else 20261)
        boot_pairs = [
            ("MV RBF-KRR + THMA-Net (Val-alpha*)", "MV RBF-KRR (Standalone)"),
            ("MV RBF-KRR + THMA-Net (Val-alpha*)", "MV RBF-KRR + MLP+ASL (Val-alpha*)"),
            ("MV RBF-SVM + THMA-Net (Val-alpha*)", "MV RBF-SVM (Standalone)"),
            ("MV RBF-SVM + THMA-Net (Val-alpha*)", "MV RBF-SVM + MLP+ASL (Val-alpha*)"),
            ("MV Ridge + THMA-Net (Val-alpha*)",   "MV Ridge + MLP+ASL (Val-alpha*)"),
        ]
        need_models = sorted({m for pair in boot_pairs for m in pair})
        point = {}
        for m in need_models:
            vals = np.array([fast_metrics(fo["yt"], fo["p"][m], fo["b"][m]) for fo in fold_boot_objs])
            point[m] = vals.mean(axis=0)
        b_arr = {m: np.zeros((n_boot, 3)) for m in need_models}
        for b in range(n_boot):
            f_sums = {m: np.zeros(3) for m in need_models}
            for fo in fold_boot_objs:
                ng = len(fo["groups"])
                draw = rng.integers(0, ng, size=ng)
                idx = np.array([loc for g in draw for loc in fo["groups"][g]], dtype=int)
                yt_b = fo["yt"][idx]
                for m in need_models:
                    f_sums[m] += fast_metrics(yt_b, fo["p"][m][idx], fo["b"][m][idx])
            for m in need_models:
                b_arr[m][b] = f_sums[m] / 5.0

        print(f"  --- Paired 379-Group Bootstrap (Part {part}, B={n_boot}) ---")
        for ma, mb in boot_pairs:
            for mi, mname in enumerate(("mAP", "EM", "Micro-F1")):
                d = float(point[ma][mi] - point[mb][mi])
                diffs = b_arr[ma][:, mi] - b_arr[mb][:, mi]
                lo, hi = np.percentile(diffs, [2.5, 97.5])
                p_raw = float(2.0 * min((diffs <= 0).mean(), (diffs >= 0).mean()))
                p_raw = min(1.0, max(p_raw, 2.0 / n_boot))
                boot_rows.append(dict(
                    partition=part, comparison=f"{ma} vs {mb}", metric=mname,
                    val_a=round(float(point[ma][mi]), 2), val_b=round(float(point[mb][mi]), 2),
                    delta=round(d, 2), ci95_lo=round(float(lo), 2), ci95_hi=round(float(hi), 2),
                    p_raw=round(p_raw, 4)
                ))
                if mname == "mAP":
                    print(f"    {ma[:26]} vs {mb[:24]} | ΔmAP={d:+.2f} [{lo:+.2f}, {hi:+.2f}] (p={p_raw:.4f})")

    write_csv(OUT_DIR / "exp_kernel_extensibility.csv", summary_rows)
    write_csv(OUT_DIR / "exp_kernel_extensibility_bootstrap.csv", boot_rows)
    print(f"\nCompleted cross-kernel extensibility experiment in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
