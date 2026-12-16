#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Experiment 4: Cross-Museum Generalization (AIC 314 <-> CMA 188) on the 502-image cleaned corpus.

Protocol:
  1. Cross-museum leakage audit: checks exact title+medium string overlap and SigLIP-2 global
     visual cosine similarity (>0.95 and >0.98) between AIC (314) and CMA (188).
  2. Bidirectional transfer:
     - AIC -> CMA: 5 grouped 80/20 train/val splits inside AIC (314); tested on all 188 CMA images.
     - CMA -> AIC: 5 grouped 80/20 train/val splits inside CMA (188); tested on all 314 AIC images.
  3. Evaluates Zero-shot SigLIP-2, Linear Probe, CoOp-style, Global Ridge, Multi-view Ridge,
     THMA-Net, Fused (alpha=0.50), and Fused (Val-selected alpha*) on all 29 shared active labels
     (plus separate reporting of the 3 AIC-only attributes absent from CMA training).

Outputs written to `paper/revised/source_data/`:
  - exp4_cross_museum_audit.json
  - exp4_cross_museum_summary.csv
  - exp4_cross_museum_missing_labels.csv
"""

import csv
import json
import os
import re
import sys
import time
from pathlib import Path

for k in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"

import numpy as np
import torch
from PIL import Image
from scipy.linalg import solve
from sklearn.metrics import average_precision_score, f1_score
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[3]
SUPP = ROOT / "supplement"
OUT_DIR = ROOT / "paper" / "revised" / "source_data"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(SUPP / "src"))
import run_paa_experiments as exp

torch.set_num_threads(2)


def make_kernel(x, tr, standard=False):
    x = x.astype(np.float64) - x[tr].astype(np.float64).mean(0)
    if standard:
        x = x / np.maximum(x[tr].std(0), 1e-5)
    x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)
    return x @ x[tr].T


def fit_thresh_and_eval(val_p, test_p, y_val, y_test, eval_cols):
    ref = y_val.astype(bool)
    truth = y_test.astype(bool)
    th = np.unique(np.quantile(val_p, np.linspace(0.0, 1.0, 501)))
    pred = val_p[None, :, :] >= th[:, None, None]
    exact = (pred == ref).all(axis=2).sum(1)
    f1 = 2 * (pred & ref).sum((1, 2)) / np.maximum(pred.sum((1, 2)) + ref.sum(), 1)
    tau = float(th[int(np.argmax(exact + 0.5 * f1))])
    tb = test_p >= tau

    # Shared-label evaluation (all eval_cols that have both pos & neg in target test set)
    valid = [c for c in eval_cols if 0 < truth[:, c].sum() < len(truth)]
    aps = average_precision_score(truth[:, valid], test_p[:, valid], average=None)
    return dict(
        mAP=float(aps.mean() * 100.0),
        exact=float((tb[:, valid] == truth[:, valid]).all(1).mean() * 100.0),
        exact_all32=float((tb == truth).all(1).mean() * 100.0),
        micro=float(f1_score(truth[:, valid], tb[:, valid], average="micro", zero_division=0) * 100.0),
        macro=float(f1_score(truth[:, valid], tb[:, valid], average="macro", zero_division=0) * 100.0),
    )


def val_map(scores, y_val):
    truth = y_val.astype(bool)
    mask = (truth.sum(0) > 0) & (truth.sum(0) < len(y_val))
    return float(average_precision_score(truth[:, mask], scores[:, mask], average=None).mean() * 100.0)


def main():
    t_start = time.time()
    keep = json.load(open(SUPP / "keep.json"))
    ann = json.load(open(ROOT / "data/yunjin_bimm/annotations.json"))["samples"]
    base = torch.load(ROOT / "data/cache/yunjin_bimm_siglip_cache.pt", map_location="cpu", weights_only=False)
    same_emb = torch.load(SUPP / "out" / "same.pt", map_location="cpu", weights_only=False)
    X_raw = torch.load(SUPP / "out" / "raw.pt", map_location="cpu", weights_only=False)[keep]

    # Slice base cache strictly to the 502 cleaned indices
    C_502 = dict(base)
    C_502.update(same_emb)
    for k in ("global_vis", "grid_vis", "spectral_vis", "labels"):
        C_502[k] = base[k][keep]
    C_502["samples"] = [base["samples"][i] for i in keep]

    items = [ann[i] for i in keep]
    sources = [x["source"] for x in items]
    groups = [re.sub(r"\W+", " ", (x["title"] + " " + x["medium"]).casefold()).strip() for x in items]
    Y_np = C_502["labels"].numpy().astype(float)
    gv_np = C_502["global_vis"].float().numpy()
    gr_np = C_502["grid_vis"].float().numpy()
    sp_np = X_raw.numpy()

    # HSV histograms for all 502 images
    color_list = []
    for s in C_502["samples"]:
        with Image.open(ROOT / "data/yunjin_bimm/images" / (s["sample_id"] + ".jpg")) as im:
            ar = np.array(im.convert("RGB").resize((128, 128)).convert("HSV")).reshape(-1, 3)
        color_list.append(np.sqrt(np.histogramdd(ar, bins=(12, 4, 4), range=[(0, 256)] * 3)[0].ravel() / len(ar)))
    color_np = np.stack(color_list, axis=0)

    aic_idx = np.array([i for i, s in enumerate(sources) if s == "AIC"], dtype=int)
    cma_idx = np.array([i for i, s in enumerate(sources) if s == "CMA"], dtype=int)

    # 1. Cross-museum leakage & visual similarity audit
    aic_groups = {groups[i] for i in aic_idx}
    cma_groups = {groups[i] for i in cma_idx}
    shared_group_strings = sorted(aic_groups & cma_groups)

    gv_norm = gv_np / np.maximum(np.linalg.norm(gv_np, axis=1, keepdims=True), 1e-8)
    cross_sim = gv_norm[aic_idx] @ gv_norm[cma_idx].T
    max_sim = float(cross_sim.max())
    pairs_gt_95 = int((cross_sim > 0.95).sum())
    pairs_gt_98 = int((cross_sim > 0.98).sum())

    aic_pos = Y_np[aic_idx].sum(0)
    cma_pos = Y_np[cma_idx].sum(0)
    shared_cols = [c for c in range(32) if aic_pos[c] > 0 and cma_pos[c] > 0]
    aic_only_cols = [c for c in range(32) if aic_pos[c] > 0 and cma_pos[c] == 0]
    cma_only_cols = [c for c in range(32) if aic_pos[c] == 0 and cma_pos[c] > 0]

    audit = dict(
        aic_count=int(len(aic_idx)), cma_count=int(len(cma_idx)),
        shared_title_medium_groups=len(shared_group_strings),
        shared_group_examples=shared_group_strings[:5],
        max_cross_museum_cosine_sim=round(max_sim, 4),
        cross_pairs_sim_gt_095=pairs_gt_95,
        cross_pairs_sim_gt_098=pairs_gt_98,
        shared_labels_count=len(shared_cols),
        aic_only_labels=[C_502["active_labels"][c]["termEn"] for c in aic_only_cols],
        cma_only_labels=[C_502["active_labels"][c]["termEn"] for c in cma_only_cols],
    )
    (OUT_DIR / "exp4_cross_museum_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print("[Exp 4 Audit]", json.dumps(audit, indent=2))

    # 2. Bidirectional Transfer (5 internal grouped splits on source museum -> full target museum test)
    alpha_grid = [0.0, 0.1, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    summary_rows = []
    missing_rows = []

    def run_neural_model(name, C_fold, tr, va, te, seed):
        preds = []
        orig = exp.compute_multilabel_metrics
        def rec(p, y, *args, **kw):
            if len(p) == len(va) + len(te):
                preds.append(p.copy())
            return orig(p, y, *args, **kw)
        exp.compute_multilabel_metrics = rec
        try:
            args = (C_fold, tr, va, va + te, "cpu")
            if name == "zero":
                exp.eval_zero_shot(C_fold, va + te, "cpu")
            elif name == "linear":
                exp.run_linear_probe(*args, seed=seed)
            elif name == "coop":
                exp.run_thma(*args, use_freq=False, use_hgat=False, use_cooccur=False, use_mhn=False, seed=seed)
            elif name == "full":
                exp.run_thma(*args, use_freq=True, use_hgat=True, use_cooccur=True, use_mhn=True, seed=seed)
        finally:
            exp.compute_multilabel_metrics = orig
        return preds[0]

    for direction, src_arr, tgt_arr in [
        ("AIC -> CMA", aic_idx, cma_idx),
        ("CMA -> AIC", cma_idx, aic_idx),
    ]:
        print(f"\n=== Running Cross-Museum Direction: {direction} (src={len(src_arr)}, tgt={len(tgt_arr)}) ===")
        src_groups = [groups[i] for i in src_arr]
        gkf = GroupKFold(n_splits=5)
        model_names = [
            "Zero-shot SigLIP-2", "Linear Probe", "CoOp-style",
            "Global Ridge", "Multi-view Ridge", "THMA-Net",
            "Fused (α=0.50)", "Fused (Val-α*)",
        ]
        res_bucket = {m: [] for m in model_names}
        missing_bucket = {m: [] for m in model_names}
        val_alphas = []

        for split_i, (tr_loc, va_loc) in enumerate(gkf.split(src_arr, groups=src_groups)):
            tr = src_arr[tr_loc].tolist()
            va = src_arr[va_loc].tolist()
            te = tgt_arr.tolist()
            v = len(va)
            seed = 42 + 100 * split_i

            C_fold = dict(C_502)
            C_fold["spectral_vis"] = (X_raw - X_raw[tr].mean(0)) / X_raw[tr].std(0).clamp_min(1e-5)

            # Neural predictions on [va + te]
            p_zero = run_neural_model("zero", C_fold, tr, va, te, seed)
            p_lin = run_neural_model("linear", C_fold, tr, va, te, seed)
            p_coop = run_neural_model("coop", C_fold, tr, va, te, seed)
            p_full = run_neural_model("full", C_fold, tr, va, te, seed)

            # Odds weight correction strictly from train counts
            tr_counts = Y_np[tr].sum(0)
            wt = np.sqrt(np.maximum(len(tr) - tr_counts, 1.0) / np.maximum(tr_counts, 1.0)).clip(1.0, 5.0)
            q_full = p_full / (p_full + wt * (1.0 - p_full) + 1e-12)

            # Multi-view & Global Ridge strictly from train split
            G = make_kernel(gv_np, tr)
            M = make_kernel(gr_np.mean(1), tr)
            T = make_kernel(gr_np.std(1), tr)
            H = make_kernel(sp_np, tr, standard=True)
            Ch = make_kernel(color_np, tr)
            K = 0.30 * G + 0.20 * M + 0.15 * T + 0.10 * H + 0.10 * Ch + 0.15 * (G ** 2)
            mu = Y_np[tr].mean(0)
            eval_idx = va + te
            r_glob = G[eval_idx] @ solve(G[tr] + 0.3 * np.eye(len(tr)), Y_np[tr] - mu, assume_a="pos") + mu
            r_mv = K[eval_idx] @ solve(K[tr] + 0.3 * np.eye(len(tr)), Y_np[tr] - mu, assume_a="pos") + mu

            # Val-selected alpha* strictly on source validation fold
            best_a, best_vm = 0.5, -1.0
            for a in alpha_grid:
                vm = val_map((1.0 - a) * r_mv[:v] + a * q_full[:v], Y_np[va])
                if vm > best_vm:
                    best_vm, best_a = vm, a
            val_alphas.append(best_a)

            u_50 = 0.5 * (r_mv + q_full)
            u_val = (1.0 - best_a) * r_mv + best_a * q_full

            preds_map = {
                "Zero-shot SigLIP-2": p_zero,
                "Linear Probe": p_lin,
                "CoOp-style": p_coop,
                "Global Ridge": r_glob,
                "Multi-view Ridge": r_mv,
                "THMA-Net": p_full,
                "Fused (α=0.50)": u_50,
                "Fused (Val-α*)": u_val,
            }
            for m, P in preds_map.items():
                res_bucket[m].append(fit_thresh_and_eval(P[:v], P[v:], Y_np[va], Y_np[te], shared_cols))
                if direction == "CMA -> AIC" and aic_only_cols:
                    # Zero-shot transfer AP on the 3 AIC-only classes absent from CMA training
                    truth_te = Y_np[te].astype(bool)
                    aps_miss = average_precision_score(truth_te[:, aic_only_cols], P[v:, aic_only_cols], average=None)
                    missing_bucket[m].append(float(aps_miss.mean() * 100.0))

        for m in model_names:
            rr = res_bucket[m]
            summary_rows.append(dict(
                direction=direction, model=m, shared_labels=len(shared_cols),
                mAP=round(np.mean([x["mAP"] for x in rr]), 2),
                mAP_sd=round(np.std([x["mAP"] for x in rr], ddof=1), 2),
                exact=round(np.mean([x["exact"] for x in rr]), 2),
                exact_sd=round(np.std([x["exact"] for x in rr], ddof=1), 2),
                micro=round(np.mean([x["micro"] for x in rr]), 2),
                micro_sd=round(np.std([x["micro"] for x in rr], ddof=1), 2),
                macro=round(np.mean([x["macro"] for x in rr]), 2),
                macro_sd=round(np.std([x["macro"] for x in rr], ddof=1), 2),
                val_alphas=str(val_alphas) if m == "Fused (Val-α*)" else "-",
            ))
            if direction == "CMA -> AIC" and missing_bucket[m]:
                missing_rows.append(dict(
                    direction=direction, model=m, missing_labels_count=len(aic_only_cols),
                    zero_shot_mAP=round(float(np.mean(missing_bucket[m])), 2),
                    zero_shot_mAP_sd=round(float(np.std(missing_bucket[m], ddof=1)), 2),
                ))

    with open(OUT_DIR / "exp4_cross_museum_summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)
    if missing_rows:
        with open(OUT_DIR / "exp4_cross_museum_missing_labels.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(missing_rows[0].keys()))
            w.writeheader()
            w.writerows(missing_rows)

    print(f"\n=== Cross-Museum Summary (done in {time.time()-t_start:.1f}s) ===")
    for r in summary_rows:
        print(f"  {r['direction']} | {r['model']:20s} | mAP={r['mAP']:5.2f}±{r['mAP_sd']:4.2f} | "
              f"EM={r['exact']:5.2f} | MicF1={r['micro']:5.2f} | MacF1={r['macro']:5.2f}")
    print("\n=== CMA -> AIC: 3 Missing-in-Train (AIC-Only) Labels Zero-Shot mAP ===")
    for r in missing_rows:
        print(f"  {r['model']:20s} | mAP={r['zero_shot_mAP']:5.2f}±{r['zero_shot_mAP_sd']:4.2f}")


if __name__ == "__main__":
    main()
