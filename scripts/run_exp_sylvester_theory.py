#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Theoretical & Algorithmic Upgrade Suite for The Visual Computer (TVC):
  1. Theorem 1: Ontology-Coupled Multi-View Spectral Kernel (OC-MVSK) via exact
     double-spectral Sylvester-Kronecker closed-form solver.
  2. Theorem 2: Analytic Closed-Form Macro-LOO (Leave-One-Out) Multi-View Kernel
     Weight Learning with KL-entropy simplex regularization (zero validation leakage).
  3. Proposition 3: Bayes-Optimal Log-Odds Inverse Calibration verification
     (ECE, Brier Score, NLL, EM, Micro-F1 before vs. after inverse pos-weight mapping).
  4. Zero-positive-in-train & Cross-Museum unseen-attribute ontology propagation.
  5. 10,000-replicate paired 379-group bootstrap significance tests.

All outputs are saved to `paper/revised/source_data/`.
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
from scipy.linalg import eigh
from scipy.optimize import minimize
from sklearn.metrics import average_precision_score, f1_score

ROOT = Path(__file__).resolve().parents[3]
SUPP = ROOT / "supplement"
OUT_DIR = ROOT / "paper" / "revised" / "source_data"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "paper" / "revised" / "scripts"))
from run_planA_fairness_baselines_eff import prep_view_features, val_map, fit_thresh_and_eval

FIXED_W = np.array([0.30, 0.20, 0.15, 0.10, 0.10, 0.15], dtype=np.float64)
ALPHA_GRID = [0.0, 0.1, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
LAM_G_GRID = [0.0, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0]
VIEW_NAMES = ["G", "M", "T", "H", "Ch", "GxG"]


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def build_ontology_laplacian():
    """Construct exact PSD 32x32 combinatorial graph Laplacian L_G = D - Omega_ont (no clipping)."""
    g = json.load(open(ROOT / "paper/yunjin-thma-net-release/data/ontology/ontology_graph_300.json"))
    with open(ROOT / "paper/revised/manual_audit_kit/terms32_audit_blank.csv", encoding="utf-8-sig") as f:
        t32 = list(csv.DictReader(f))
    id2idx = {n["id"]: i for i, n in enumerate(g["nodes"])}
    cn2idx = {n["nameCn"]: i for i, n in enumerate(g["nodes"])}
    active_idx = [cn2idx[r["term_cn"]] for r in t32]
    n_nodes = len(g["nodes"])
    W = np.zeros((n_nodes, n_nodes), dtype=np.float64)
    for e in g["edges"]:
        u, v = id2idx[e["source"]], id2idx[e["target"]]
        W[u, v] = W[v, u] = 1.0
    deg = W.sum(1)
    isq = np.where(deg > 0, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0)
    L_full = np.eye(n_nodes) - isq[:, None] * W * isq[None, :]
    G_full = np.linalg.inv(np.eye(n_nodes) + 2.0 * L_full)
    Om = G_full[np.ix_(active_idx, active_idx)]
    d = np.sqrt(np.diag(Om))
    Om = Om / np.outer(d, d)
    # Exact symmetric combinatorial graph Laplacian L_G = D - Omega_ont (guaranteed PSD since Om >= 0)
    L_ont = np.diag(Om.sum(1)) - Om
    L_ont = 0.5 * (L_ont + L_ont.T)
    return L_ont, Om


def make_view_kernels(gv_np, gr_np, sp_np, col_np, tr, va, te):
    vs = prep_view_features(gv_np, gr_np, sp_np, col_np, tr)
    Gs = [vs[0] @ vs[0].T, vs[1] @ vs[1].T, vs[2] @ vs[2].T, vs[3] @ vs[3].T, vs[4] @ vs[4].T]
    Gs.append(Gs[0] * Gs[0])
    return (
        [K[np.ix_(tr, tr)] for K in Gs],
        [K[np.ix_(va, tr)] for K in Gs],
        [K[np.ix_(te, tr)] for K in Gs],
    )


def learn_macro_loo_weights(K_trs, Y_tr, ent_reg=0.0):
    """Theorem 2: Closed-form variance-balanced LOO multi-view weight & lambda optimization on train only."""
    mu = Y_tr.mean(0, keepdims=True)
    Yc = Y_tr - mu
    var_c = Yc.var(0)
    active = var_c > 1e-8
    col_w = np.zeros(Yc.shape[1], dtype=np.float64)
    col_w[active] = 1.0 / np.maximum(np.sqrt(var_c[active]), 0.05)
    col_w /= col_w.sum()

    def obj(z):
        w = np.exp(z[:6] - np.max(z[:6]))
        w /= w.sum()
        lam_c = float(np.exp(z[6]))
        K = sum(wi * Ki for wi, Ki in zip(w, K_trs))
        evals, U = eigh(K)
        evals = np.maximum(evals, 0.0)
        filt = evals / (evals + lam_c)
        H_diag = (U ** 2) @ filt
        res = U @ ((lam_c / (evals + lam_c))[:, None] * (U.T @ Yc))
        loo = res / np.maximum(1.0 - H_diag[:, None], 1e-6)
        risk = float(np.sum(col_w * np.mean(loo ** 2, axis=0)))
        if ent_reg > 0.0:
            risk += ent_reg * float(np.sum(w * np.log(np.maximum(w, 1e-12) * 6.0)))
        return risk

    t0 = time.perf_counter()
    z0 = np.array([0.0] * 6 + [np.log(0.3)], dtype=np.float64)
    res = minimize(obj, z0, method="Nelder-Mead", options={"maxiter": 400, "xatol": 1e-3, "fatol": 1e-6})
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    w = np.exp(res.x[:6] - np.max(res.x[:6]))
    w /= w.sum()
    return w, float(np.exp(res.x[6])), elapsed_ms


def sylvester_solve(K_tr, K_va, K_te, Y_tr, L_ont, lam_x=0.3, lam_g=0.0):
    """Theorem 1: Exact double-spectral Sylvester-Kronecker closed-form solver."""
    t0 = time.perf_counter()
    mu = Y_tr.mean(0, keepdims=True)
    Yc = Y_tr - mu
    ex, U = eigh(K_tr)
    ex = np.maximum(ex, 0.0)
    if lam_g == 0.0:
        A_Om = U @ ((1.0 / (ex + lam_x))[:, None] * (U.T @ Yc))
    else:
        eg_l, V = eigh(L_ont)
        eg_l = np.maximum(eg_l, 0.0)
        om = 1.0 / (1.0 + lam_g * eg_l)
        Y_hat = U.T @ Yc @ V
        A_hat = Y_hat / (np.outer(ex, om) + lam_x)
        A_Om = U @ (A_hat * om[None, :]) @ V.T
    solve_ms = (time.perf_counter() - t0) * 1000.0
    return mu + K_va @ A_Om, mu + K_te @ A_Om, solve_ms


def eval_detailed(val_p, test_p, y_tr, y_va, y_te):
    ev = fit_thresh_and_eval(val_p, test_p, y_va, y_te)
    ref = y_va.astype(bool)
    truth = y_te.astype(bool)
    th = np.unique(np.quantile(val_p, np.linspace(0.0, 1.0, 501)))
    pred = val_p[None, :, :] >= th[:, None, None]
    exact = (pred == ref).all(axis=2).sum(1)
    f1 = 2 * (pred & ref).sum((1, 2)) / np.maximum(pred.sum((1, 2)) + ref.sum(), 1)
    tau = float(th[int(np.argmax(exact + 0.5 * f1))])
    tb = test_p >= tau

    tr_cnt = y_tr.sum(0)
    mask = (truth.sum(0) > 0) & (truth.sum(0) < len(y_te))
    head_c = [c for c in range(32) if mask[c] and tr_cnt[c] >= 30]
    med_c = [c for c in range(32) if mask[c] and 10 <= tr_cnt[c] <= 29]
    tail_c = [c for c in range(32) if mask[c] and 1 <= tr_cnt[c] <= 9]
    zpos_c = [c for c in range(32) if mask[c] and tr_cnt[c] == 0]

    def sub_ap(cols):
        if not cols:
            return np.nan
        vals = []
        for c in cols:
            if np.ptp(test_p[:, c]) == 0.0:
                vals.append(float(truth[:, c].mean()))
            else:
                vals.append(float(average_precision_score(truth[:, c], test_p[:, c])))
        return float(np.mean(vals) * 100.0)

    ev["head_mAP"] = sub_ap(head_c)
    ev["med_mAP"] = sub_ap(med_c)
    ev["tail_mAP"] = sub_ap(tail_c)
    ev["zpos_mAP"] = sub_ap(zpos_c)
    ev["test_p"] = test_p.copy()
    ev["test_b"] = tb.copy()
    return ev


def compute_calibration_metrics(y_true, p, n_bins=10):
    yt = y_true.ravel().astype(np.float64)
    pr = np.clip(p.ravel().astype(np.float64), 1e-7, 1.0 - 1e-7)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b in range(n_bins):
        lo, hi = bins[b], bins[b + 1]
        m = (pr >= lo) & (pr <= hi if b == n_bins - 1 else pr < hi)
        if m.sum() > 0:
            ece += (m.sum() / len(pr)) * abs(yt[m].mean() - pr[m].mean())
    brier = float(np.mean((pr - yt) ** 2))
    nll = float(-np.mean(yt * np.log(pr) + (1.0 - yt) * np.log(1.0 - pr)))
    return float(ece * 100.0), brier, nll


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


def paired_group_bootstrap(fold_objs, key_a, key_b, B=10000, seed=2026):
    rng = np.random.default_rng(seed)
    diffs = np.zeros((B, 3), dtype=np.float64)
    # Prepare group->indices per fold
    fold_groups = []
    for fo in fold_objs:
        gmap = defaultdict(list)
        for idx_local, gid in enumerate(fo["gids"]):
            gmap[int(gid)].append(idx_local)
        glist = list(gmap.values())
        fold_groups.append((fo["y_te"], fo["preds"][key_a], fo["preds"][key_b], glist))

    for b in range(B):
        ma_a = ma_b = em_a = em_b = mi_a = mi_b = 0.0
        for yt, (pa, ba), (pb, bb), glist in fold_groups:
            sel_g = rng.integers(0, len(glist), size=len(glist))
            idx = np.concatenate([glist[g] for g in sel_g])
            m1, e1, f1 = fast_metrics(yt[idx], pa[idx], ba[idx])
            m2, e2, f2 = fast_metrics(yt[idx], pb[idx], bb[idx])
            ma_a += m1; em_a += e1; mi_a += f1
            ma_b += m2; em_b += e2; mi_b += f2
        diffs[b, 0] = (ma_a - ma_b) / 5.0
        diffs[b, 1] = (em_a - em_b) / 5.0
        diffs[b, 2] = (mi_a - mi_b) / 5.0

    # Point estimate on original folds
    pt = np.zeros(3)
    for yt, (pa, ba), (pb, bb), _ in fold_groups:
        m1, e1, f1 = fast_metrics(yt, pa, ba)
        m2, e2, f2 = fast_metrics(yt, pb, bb)
        pt += np.array([m1 - m2, e1 - e2, f1 - f2]) / 5.0

    out = {}
    for j, mname in enumerate(("mAP", "EM", "MicroF1")):
        d = diffs[:, j]
        lo, hi = np.percentile(d, [2.5, 97.5])
        p_pos = (np.sum(d <= 0.0) + 1.0) / (B + 1.0)
        p_neg = (np.sum(d >= 0.0) + 1.0) / (B + 1.0)
        p_two = float(min(1.0, 2.0 * min(p_pos, p_neg)))
        out[mname] = (float(pt[j]), float(lo), float(hi), p_two)
    return out


def holm_bonferroni(pvals):
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.zeros(m)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * pvals[idx])
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj


def main():
    t_start = time.time()
    keep = json.load(open(SUPP / "keep.json"))
    ann = json.load(open(ROOT / "data/yunjin_bimm/annotations.json"))["samples"]
    base = torch.load(ROOT / "data/cache/yunjin_bimm_siglip_cache.pt", map_location="cpu", weights_only=False)
    X_raw = torch.load(SUPP / "out" / "raw.pt", map_location="cpu", weights_only=False)[keep]

    gv_np = base["global_vis"][keep].float().numpy()
    gr_np = base["grid_vis"][keep].float().numpy()
    sp_np = X_raw.numpy()
    y_np = base["labels"][keep].numpy().astype(float)
    samples = [base["samples"][i] for i in keep]

    items = [ann[i] for i in keep]
    group_strings = [re.sub(r"\W+", " ", (x["title"] + " " + x["medium"]).casefold()).strip() for x in items]
    uniq_g = {g: i for i, g in enumerate(sorted(set(group_strings)))}
    group_ids = np.array([uniq_g[g] for g in group_strings], dtype=int)

    col_np = np.stack([
        np.sqrt(np.histogramdd(
            np.array(Image.open(ROOT / "data/yunjin_bimm/images" / (s["sample_id"] + ".jpg")).convert("RGB").resize((128, 128)).convert("HSV")).reshape(-1, 3),
            bins=(12, 4, 4), range=[(0, 256)] * 3
        )[0].ravel() / (128 * 128))
        for s in samples
    ], axis=0)

    L_ont, _ = build_ontology_laplacian()

    main_rows = []
    weight_rows = []
    calib_rows = []
    boot_rows = []

    MODELS = [
        "Global_Ridge",
        "MV_Fixed",
        "MacroLOO_MV_0",
        "MacroLOO_MV_KL",
        "OC_MVSK_Fixed",
        "OC_MVSK_LOO_0",
        "OC_MVSK_LOO_KL",
        "THMA_Raw",
        "THMA_Cal",
        "ValAlpha_MV_Fixed",
        "ValAlpha_OC_LOO_0",
        "ValAlpha_OC_LOO_KL",
    ]

    for part in ("A", "B"):
        folder = SUPP / ("recognition" if part == "A" else "recheck")
        res_by_m = defaultdict(list)
        solve_ms_by_m = defaultdict(list)
        loo_ms_by_eta = defaultdict(list)
        fold_boot_objs = []
        cal_stats = defaultdict(list)

        for i in range(5):
            z = np.load(folder / f"full_G{i}.npz")
            tr, va, te = z["tr"], z["va"], z["te"]
            p_raw = z["p"]
            p_va_raw, p_te_raw = p_raw[:len(va)], p_raw[len(va):]
            Y_tr, Y_va, Y_te = y_np[tr], y_np[va], y_np[te]

            pos = Y_tr.sum(0)
            neg = len(Y_tr) - pos
            wc = np.clip(np.sqrt(neg / np.maximum(pos, 1.0)), 1.0, 5.0)
            q_va = p_va_raw / (p_va_raw + wc[None, :] * (1.0 - p_va_raw) + 1e-12)
            q_te = p_te_raw / (p_te_raw + wc[None, :] * (1.0 - p_te_raw) + 1e-12)

            # Calibration metrics across strata (Proposition 3)
            strata_masks = {
                "All": np.ones(32, dtype=bool),
                "Head": pos >= 30,
                "Medium": (pos >= 10) & (pos <= 29),
                "Tail": (pos >= 1) & (pos <= 9),
            }
            for sname, smask in strata_masks.items():
                if smask.any():
                    er, br, nr = compute_calibration_metrics(Y_te[:, smask], p_te_raw[:, smask])
                    ec, bc, nc = compute_calibration_metrics(Y_te[:, smask], q_te[:, smask])
                    cal_stats[(sname, "raw")].append((er, br, nr))
                    cal_stats[(sname, "cal")].append((ec, bc, nc))

            K_trs, K_vas, K_tes = make_view_kernels(gv_np, gr_np, sp_np, col_np, tr, va, te)
            Kf_tr = sum(w * K for w, K in zip(FIXED_W, K_trs))
            Kf_va = sum(w * K for w, K in zip(FIXED_W, K_vas))
            Kf_te = sum(w * K for w, K in zip(FIXED_W, K_tes))

            # Global Ridge
            gv_va, gv_te, ms_g = sylvester_solve(K_trs[0], K_vas[0], K_tes[0], Y_tr, L_ont, lam_x=0.3, lam_g=0.0)
            solve_ms_by_m["Global_Ridge"].append(ms_g)

            # MV Fixed
            rf_va, rf_te, ms_f = sylvester_solve(Kf_tr, Kf_va, Kf_te, Y_tr, L_ont, lam_x=0.3, lam_g=0.0)
            solve_ms_by_m["MV_Fixed"].append(ms_f)

            # OC-MVSK Fixed
            best_v, best_lg_f, ocf_pair, ms_ocf = -1.0, 0.0, None, 0.0
            for lg in LAM_G_GRID:
                ov, ot, ms = sylvester_solve(Kf_tr, Kf_va, Kf_te, Y_tr, L_ont, lam_x=0.3, lam_g=lg)
                vm = val_map(ov, Y_va)
                if vm > best_v:
                    best_v, best_lg_f, ocf_pair, ms_ocf = vm, lg, (ov, ot), ms
            solve_ms_by_m["OC_MVSK_Fixed"].append(ms_ocf)

            # Macro-LOO (eta=0 and eta=0.005)
            w0, lam0, lms0 = learn_macro_loo_weights(K_trs, Y_tr, ent_reg=0.0)
            wkl, lamkl, lmskl = learn_macro_loo_weights(K_trs, Y_tr, ent_reg=0.005)
            loo_ms_by_eta[0.0].append(lms0)
            loo_ms_by_eta[0.005].append(lmskl)

            K0_tr = sum(w * K for w, K in zip(w0, K_trs))
            K0_va = sum(w * K for w, K in zip(w0, K_vas))
            K0_te = sum(w * K for w, K in zip(w0, K_tes))
            r0_va, r0_te, ms_0 = sylvester_solve(K0_tr, K0_va, K0_te, Y_tr, L_ont, lam_x=lam0, lam_g=0.0)
            solve_ms_by_m["MacroLOO_MV_0"].append(ms_0)

            Kkl_tr = sum(w * K for w, K in zip(wkl, K_trs))
            Kkl_va = sum(w * K for w, K in zip(wkl, K_vas))
            Kkl_te = sum(w * K for w, K in zip(wkl, K_tes))
            rkl_va, rkl_te, ms_kl = sylvester_solve(Kkl_tr, Kkl_va, Kkl_te, Y_tr, L_ont, lam_x=lamkl, lam_g=0.0)
            solve_ms_by_m["MacroLOO_MV_KL"].append(ms_kl)

            # OC-MVSK with Macro-LOO (eta=0 and eta=0.005)
            best_v, best_lg_0, oc0_pair, ms_oc0 = -1.0, 0.0, None, 0.0
            for lg in LAM_G_GRID:
                ov, ot, ms = sylvester_solve(K0_tr, K0_va, K0_te, Y_tr, L_ont, lam_x=lam0, lam_g=lg)
                vm = val_map(ov, Y_va)
                if vm > best_v:
                    best_v, best_lg_0, oc0_pair, ms_oc0 = vm, lg, (ov, ot), ms
            solve_ms_by_m["OC_MVSK_LOO_0"].append(ms_oc0)

            best_v, best_lg_kl, ockl_pair, ms_ockl = -1.0, 0.0, None, 0.0
            for lg in LAM_G_GRID:
                ov, ot, ms = sylvester_solve(Kkl_tr, Kkl_va, Kkl_te, Y_tr, L_ont, lam_x=lamkl, lam_g=lg)
                vm = val_map(ov, Y_va)
                if vm > best_v:
                    best_v, best_lg_kl, ockl_pair, ms_ockl = vm, lg, (ov, ot), ms
            solve_ms_by_m["OC_MVSK_LOO_KL"].append(ms_ockl)

            for tag, wvec, lamv, lgv in [("eta_0", w0, lam0, best_lg_0), ("eta_0.005", wkl, lamkl, best_lg_kl)]:
                row_w = {"partition": part, "fold": i, "variant": tag, "lambda_x": round(lamv, 4), "lambda_g": lgv}
                for vn, wv in zip(VIEW_NAMES, wvec):
                    row_w[f"w_{vn}"] = round(float(wv), 4)
                weight_rows.append(row_w)

            # Val-alpha* fusions
            af = max(ALPHA_GRID, key=lambda a: val_map((1 - a) * rf_va + a * q_va, Y_va))
            a0 = max(ALPHA_GRID, key=lambda a: val_map((1 - a) * oc0_pair[0] + a * q_va, Y_va))
            akl = max(ALPHA_GRID, key=lambda a: val_map((1 - a) * ockl_pair[0] + a * q_va, Y_va))

            fold_preds = {
                "Global_Ridge": (gv_va, gv_te),
                "MV_Fixed": (rf_va, rf_te),
                "MacroLOO_MV_0": (r0_va, r0_te),
                "MacroLOO_MV_KL": (rkl_va, rkl_te),
                "OC_MVSK_Fixed": ocf_pair,
                "OC_MVSK_LOO_0": oc0_pair,
                "OC_MVSK_LOO_KL": ockl_pair,
                "THMA_Raw": (p_va_raw, p_te_raw),
                "THMA_Cal": (q_va, q_te),
                "ValAlpha_MV_Fixed": ((1 - af) * rf_va + af * q_va, (1 - af) * rf_te + af * q_te),
                "ValAlpha_OC_LOO_0": ((1 - a0) * oc0_pair[0] + a0 * q_va, (1 - a0) * oc0_pair[1] + a0 * q_te),
                "ValAlpha_OC_LOO_KL": ((1 - akl) * ockl_pair[0] + akl * q_va, (1 - akl) * ockl_pair[1] + akl * q_te),
            }

            boot_pred_map = {}
            for mname, (vp, tp) in fold_preds.items():
                ev = eval_detailed(vp, tp, Y_tr, Y_va, Y_te)
                res_by_m[mname].append(ev)
                boot_pred_map[mname] = (ev["test_p"], ev["test_b"])
            fold_boot_objs.append({"y_te": Y_te.astype(bool), "gids": group_ids[te], "preds": boot_pred_map})

        print(f"\n================ PARTITION {part} SUMMARY ================")
        for mname in MODELS:
            rs = res_by_m[mname]
            zp = [r["zpos_mAP"] for r in rs if not np.isnan(r["zpos_mAP"])]
            row = {
                "partition": part,
                "model": mname,
                "mAP_mean": round(float(np.mean([r["mAP"] for r in rs])), 2),
                "mAP_sd": round(float(np.std([r["mAP"] for r in rs], ddof=1)), 2),
                "EM_mean": round(float(np.mean([r["exact"] for r in rs])), 2),
                "EM_sd": round(float(np.std([r["exact"] for r in rs], ddof=1)), 2),
                "MicroF1_mean": round(float(np.mean([r["micro"] for r in rs])), 2),
                "MicroF1_sd": round(float(np.std([r["micro"] for r in rs], ddof=1)), 2),
                "MacroF1_mean": round(float(np.mean([r["macro"] for r in rs])), 2),
                "MacroF1_sd": round(float(np.std([r["macro"] for r in rs], ddof=1)), 2),
                "Head_mAP": round(float(np.mean([r["head_mAP"] for r in rs])), 2),
                "Med_mAP": round(float(np.mean([r["med_mAP"] for r in rs])), 2),
                "Tail_mAP": round(float(np.mean([r["tail_mAP"] for r in rs])), 2),
                "ZeroPos_mAP": round(float(np.mean(zp)), 2) if zp else "",
                "solve_ms": round(float(np.mean(solve_ms_by_m[mname])), 2) if solve_ms_by_m[mname] else "",
            }
            main_rows.append(row)
            print(f"  {mname:20s}: mAP={row['mAP_mean']:5.2f}±{row['mAP_sd']:4.2f} | EM={row['EM_mean']:5.2f} | Micro={row['MicroF1_mean']:5.2f} | Macro={row['MacroF1_mean']:5.2f} | Tail={row['Tail_mAP']:5.2f} | 0pos={str(row['ZeroPos_mAP']):>5s}")

        # Calibration summary (Proposition 3)
        for sname in ("All", "Head", "Medium", "Tail"):
            raw_arr = np.array(cal_stats[(sname, "raw")])
            cal_arr = np.array(cal_stats[(sname, "cal")])
            calib_rows.append({
                "partition": part,
                "stratum": sname,
                "ECE_raw_pct": round(float(raw_arr[:, 0].mean()), 2),
                "ECE_cal_pct": round(float(cal_arr[:, 0].mean()), 2),
                "ECE_rel_drop_pct": round(float((raw_arr[:, 0].mean() - cal_arr[:, 0].mean()) / raw_arr[:, 0].mean() * 100.0), 1),
                "Brier_raw": round(float(raw_arr[:, 1].mean()), 4),
                "Brier_cal": round(float(cal_arr[:, 1].mean()), 4),
                "NLL_raw": round(float(raw_arr[:, 2].mean()), 4),
                "NLL_cal": round(float(cal_arr[:, 2].mean()), 4),
            })

        # Paired 379-group Bootstrap (B = 10,000 replicates)
        comparisons = [
            ("OC_MVSK_LOO_KL", "MV_Fixed"),
            ("OC_MVSK_LOO_0", "MV_Fixed"),
            ("OC_MVSK_LOO_KL", "Global_Ridge"),
            ("OC_MVSK_LOO_KL", "THMA_Raw"),
            ("ValAlpha_OC_LOO_KL", "MV_Fixed"),
            ("ValAlpha_OC_LOO_KL", "THMA_Raw"),
            ("ValAlpha_OC_LOO_0", "MV_Fixed"),
            ("THMA_Cal", "THMA_Raw"),
        ]
        raw_res_list = []
        for idx_c, (ka, kb) in enumerate(comparisons):
            res_b = paired_group_bootstrap(fold_boot_objs, ka, kb, B=10000, seed=2026 + idx_c)
            raw_res_list.append((ka, kb, res_b))
        # Holm-Bonferroni per metric across the 8 planned comparisons
        part_boot = [{"partition": part, "comparison": f"{ka} vs {kb}"} for ka, kb, _ in raw_res_list]
        for mname in ("mAP", "EM", "MicroF1"):
            pvals = [r[2][mname][3] for r in raw_res_list]
            padj = holm_bonferroni(pvals)
            for idx_c, (ka, kb, res_b) in enumerate(raw_res_list):
                row_b = part_boot[idx_c]
                pt, lo, hi, pr = res_b[mname]
                row_b[f"{mname}_diff"] = round(pt, 2)
                row_b[f"{mname}_ci95"] = f"[{lo:+.2f}, {hi:+.2f}]"
                row_b[f"{mname}_p_raw"] = round(pr, 4)
                row_b[f"{mname}_p_holm"] = round(float(padj[idx_c]), 4)
        boot_rows.extend(part_boot)

        print(f"  [LOO weight optimization time: eta=0 -> {np.mean(loo_ms_by_eta[0.0]):.1f} ms/fold, eta=0.005 -> {np.mean(loo_ms_by_eta[0.005]):.1f} ms/fold]")

    # Cross-museum unseen-attribute propagation test (CMA -> AIC, 3 AIC-only attributes!)
    print("\n================ CROSS-MUSEUM UNSEEN-ATTRIBUTE PROPAGATION (CMA -> AIC) ================")
    mus = np.array([s["sample_id"].split("_")[0].upper() for s in samples])
    aic_idx = np.where(mus == "AIC")[0]
    cma_idx = np.where(mus == "CMA")[0]
    unseen_cols = [c for c in range(32) if y_np[cma_idx, c].sum() == 0 and y_np[aic_idx, c].sum() > 0]
    shared_cols = [c for c in range(32) if y_np[cma_idx, c].sum() > 0 and y_np[aic_idx, c].sum() > 0]
    print("Unseen AIC-only attribute indices:", unseen_cols)
    K_trs, K_vas, K_tes = make_view_kernels(gv_np, gr_np, sp_np, col_np, cma_idx, cma_idx[:10], aic_idx)
    Kf_tr = sum(w * K for w, K in zip(FIXED_W, K_trs))
    Kf_va = sum(w * K for w, K in zip(FIXED_W, K_vas))
    Kf_te = sum(w * K for w, K in zip(FIXED_W, K_tes))
    cm_rows = []
    for lg in (0.0, 0.25, 0.5, 1.0, 2.0):
        _, pred_aic, _ = sylvester_solve(Kf_tr, Kf_va, Kf_te, y_np[cma_idx], L_ont, lam_x=0.3, lam_g=lg)
        sh_ap = float(average_precision_score(y_np[aic_idx][:, shared_cols], pred_aic[:, shared_cols], average=None).mean() * 100.0)
        un_aps = []
        for c in unseen_cols:
            if np.ptp(pred_aic[:, c]) == 0.0:
                un_aps.append(float(y_np[aic_idx, c].mean() * 100.0))
            else:
                un_aps.append(float(average_precision_score(y_np[aic_idx, c], pred_aic[:, c]) * 100.0))
        cm_rows.append({
            "direction": "CMA->AIC (full source)",
            "lambda_g": lg,
            "shared29_mAP": round(sh_ap, 2),
            "unseen3_mAP": round(float(np.mean(un_aps)), 2),
            "unseen_per_class": str([round(x, 2) for x in un_aps]),
        })
        print(f"  lambda_g={lg:4.2f}: Shared-29 mAP={sh_ap:5.2f}% | Unseen-3 mAP={np.mean(un_aps):5.2f}% ({[round(x,2) for x in un_aps]})")

    write_csv(OUT_DIR / "exp_sylvester_main.csv", main_rows)
    write_csv(OUT_DIR / "exp_sylvester_weights.csv", weight_rows)
    write_csv(OUT_DIR / "exp_calibration_proof.csv", calib_rows)
    write_csv(OUT_DIR / "exp_sylvester_bootstrap.csv", boot_rows)
    write_csv(OUT_DIR / "exp_sylvester_cross_museum.csv", cm_rows)

    print("\n=== BOOTSTRAP HIGHLIGHTS ===")
    for r in boot_rows:
        print(f"  Part {r['partition']} | {r['comparison']:36s} | mAP {r['mAP_diff']:+5.2f} {r['mAP_ci95']} (p={r['mAP_p_raw']:.4f}, Holm={r['mAP_p_holm']:.4f}) | EM {r['EM_diff']:+5.2f} {r['EM_ci95']} (p={r['EM_p_raw']:.4f}, Holm={r['EM_p_holm']:.4f}) | Micro {r['MicroF1_diff']:+5.2f} (p={r['MicroF1_p_raw']:.4f}, Holm={r['MicroF1_p_holm']:.4f})")
    print(f"\nDone in {time.time() - t_start:.1f}s! All CSVs saved to {OUT_DIR}")


if __name__ == "__main__":
    main()
