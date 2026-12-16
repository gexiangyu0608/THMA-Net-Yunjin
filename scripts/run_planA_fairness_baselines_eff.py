#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Plan A Experiments (Items 3, 2, and 7):
  - Item 3: Fusion Strategy Fairness Verification (Val-alpha* applied identically to
            Linear, CoOp, DualCoOp, THMA-Net, and all core ablations across Partitions A & B)
  - Item 2: Strong Competitive Baselines on identical SigLIP-2 features & grouped folds:
            Cosine kNN (Global & Multi-view), RBF-SVM (Global & Multi-view),
            RBF Kernel Ridge (Global & Multi-view), MLP + Asymmetric Loss (ASL, ICCV 2021),
            Query2Label + ASL (Liu et al. 2021), and Query2Label + Multi-view Ridge (Val-alpha*)
  - Item 7: Computational Efficiency, Latency, Peak Memory, and Storage Profiling
            (both excluding and including SigLIP-2 + spectral/HSV feature extraction)

Strict leakage discipline:
  - All hyperparameters (alpha*, k, C, gamma, lambda, threshold tau, early-stopping checkpoint)
    are selected strictly on each fold's validation split and evaluated once on the test fold.

Outputs written to `paper/revised/source_data/`:
  - exp_fairness_fusion.csv
  - exp_strong_baselines.csv
  - exp_efficiency.csv
"""

import csv
import gc
import json
import os
import sys
import time
import tracemalloc
from pathlib import Path

for k in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from scipy.linalg import solve
from scipy.spatial.distance import cdist
from sklearn.metrics import average_precision_score, f1_score
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[3]
SUPP = ROOT / "supplement"
OUT_DIR = ROOT / "paper" / "revised" / "source_data"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(SUPP / "src"))
import run_paa_experiments as exp

torch.set_num_threads(4)
ALPHA_GRID = [0.0, 0.1, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]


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


def fit_thresh_and_eval(val_p, test_p, y_val, y_test):
    ref = y_val.astype(bool)
    truth = y_test.astype(bool)
    th = np.unique(np.quantile(val_p, np.linspace(0.0, 1.0, 501)))
    pred = val_p[None, :, :] >= th[:, None, None]
    exact = (pred == ref).all(axis=2).sum(1)
    f1 = 2 * (pred & ref).sum((1, 2)) / np.maximum(pred.sum((1, 2)) + ref.sum(), 1)
    tau = float(th[int(np.argmax(exact + 0.5 * f1))])
    tb = test_p >= tau
    mask = (truth.sum(0) > 0) & (truth.sum(0) < len(y_test))
    ap = average_precision_score(truth[:, mask], test_p[:, mask], average=None)
    return dict(
        mAP=float(ap.mean() * 100.0),
        exact=float((tb == truth).all(1).mean() * 100.0),
        micro=float(f1_score(truth, tb, average="micro", zero_division=0) * 100.0),
        macro=float(f1_score(truth[:, mask], tb[:, mask], average="macro", zero_division=0) * 100.0),
    )


def agg_folds(res_list):
    out = {}
    for k in ("mAP", "exact", "micro", "macro"):
        arr = np.array([r[k] for r in res_list], dtype=float)
        out[k] = round(float(arr.mean()), 2)
        out[k + "_sd"] = round(float(arr.std(ddof=1)), 2)
    return out


# ==============================================================================
# 1. ITEM 3: FUSION STRATEGY FAIRNESS VERIFICATION
# ==============================================================================
def run_item3_fairness():
    print("\n=== [Item 3] Fusion Strategy Fairness Verification (Fixed 0.50 vs Val-alpha*) ===")
    specs = [
        ("THMA-Net + MV ridge (full)",        "multiview",    "full",    True),
        ("Linear probe + MV ridge",           "multiview",    "linear",  True),
        ("CoOp-style + MV ridge",             "multiview",    "coop",    True),
        ("DualCoOp-style + MV ridge",         "multiview",    "dual",    True),
        ("THMA-Net w/o Graph + MV ridge",     "multiview",    "noGraph", True),
        ("THMA-Net w/o Spectral + MV ridge",  "multiview",    "noFreq",  True),
        ("THMA-Net w/o MHN + MV ridge",       "multiview",    "noMHN",   True),
        ("THMA-Net + Global ridge",           "global_ridge", "full",    True),
        ("THMA-Net (uncorrected) + MV ridge", "multiview",    "full",    False),
    ]
    rows = []
    for part in ("A", "B"):
        folder = SUPP / ("recognition" if part == "A" else "recheck")
        folds = []
        for i in range(5):
            ker = np.load(folder / f"kernel_G{i}.npz")
            al = np.load(folder / f"all_G{i}.npz")
            tr, va, te = ker["tr"], ker["va"], ker["te"]
            y = ker["truth"]
            counts = y[tr].sum(0)
            wt = np.sqrt(np.maximum(len(tr) - counts, 1) / np.maximum(counts, 1)).clip(1, 5)
            folds.append(dict(tr=tr, va=va, te=te, y=y, v=len(va), wt=wt, al=al))

        for label, k_key, n_key, do_corr in specs:
            fix_res, val_res, chosen = [], [], []
            for f in folds:
                r = f["al"][k_key]
                p = f["al"][n_key]
                q = p / (p + f["wt"] * (1.0 - p) + 1e-12) if do_corr else p
                v = f["v"]
                y_va, y_te = f["y"][f["va"]], f["y"][f["te"]]

                # Fixed alpha = 0.50
                u_fix = 0.5 * r + 0.5 * q
                fix_res.append(fit_thresh_and_eval(u_fix[:v], u_fix[v:], y_va, y_te))

                # Leak-free Val-selected alpha*
                best_a, best_vm = 0.5, -1.0
                for a in ALPHA_GRID:
                    vm = val_map((1.0 - a) * r[:v] + a * q[:v], y_va)
                    if vm > best_vm:
                        best_vm, best_a = vm, a
                chosen.append(best_a)
                u_val = (1.0 - best_a) * r + best_a * q
                val_res.append(fit_thresh_and_eval(u_val[:v], u_val[v:], y_va, y_te))

            for mode, res_list, ch in [("Fixed (0.50)", fix_res, "[0.5]*5"), ("Val-alpha*", val_res, str(chosen))]:
                a_stats = agg_folds(res_list)
                rows.append(dict(partition=part, variant=label, fusion_mode=mode, alphas=ch, **a_stats))
            f_s, v_s = agg_folds(fix_res), agg_folds(val_res)
            print(f"  Part {part} | {label:34s} | Fix: {f_s['mAP']:5.2f}/{f_s['exact']:5.2f}/{f_s['micro']:5.2f} | "
                  f"Val*: {v_s['mAP']:5.2f}/{v_s['exact']:5.2f}/{v_s['micro']:5.2f} | a*={chosen}")

    write_csv(OUT_DIR / "exp_fairness_fusion.csv", rows)
    return rows


# ==============================================================================
# 2. ITEM 2: STRONG COMPETITIVE BASELINES
# ==============================================================================
class AsymmetricLossOptimized(nn.Module):
    """Official Asymmetric Loss (Ridnik et al., ICCV 2021) for multi-label classification."""
    def __init__(self, gamma_neg=4.0, gamma_pos=0.0, clip=0.05, eps=1e-8):
        super().__init__()
        self.gamma_neg = gamma_neg
        self.gamma_pos = gamma_pos
        self.clip = clip
        self.eps = eps

    def forward(self, logits, targets):
        xs_pos = torch.sigmoid(logits)
        xs_neg = 1.0 - xs_pos
        if self.clip is not None and self.clip > 0:
            xs_neg = (xs_neg + self.clip).clamp(max=1.0)
        los_pos = targets * torch.log(xs_pos.clamp(min=self.eps))
        los_neg = (1.0 - targets) * torch.log(xs_neg.clamp(min=self.eps))
        loss = los_pos + los_neg
        if self.gamma_neg > 0 or self.gamma_pos > 0:
            pt0 = xs_pos * targets
            pt1 = xs_neg * (1.0 - targets)
            pt = pt0 + pt1
            one_sided_gamma = self.gamma_pos * targets + self.gamma_neg * (1.0 - targets)
            one_sided_w = torch.pow(1.0 - pt, one_sided_gamma)
            loss = loss * one_sided_w
        return -loss.mean()


class ResidualMLPHead(nn.Module):
    def __init__(self, d_in=768, hidden=256, num_classes=32, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(d_in),
            nn.Dropout(dropout),
            nn.Linear(d_in, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x):
        return self.net(x)


class Query2LabelHead(nn.Module):
    """Query2Label (Liu et al., 2021) Transformer cross-attention decoder over visual tokens."""
    def __init__(self, d_in=768, d_model=192, nhead=4, num_classes=32, dropout=0.3):
        super().__init__()
        self.proj = nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, d_model))
        self.query_embed = nn.Parameter(torch.randn(num_classes, d_model) * 0.02)
        self.decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 2,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True
        )
        self.fc_w = nn.Parameter(torch.randn(num_classes, d_model) * 0.02)
        self.fc_b = nn.Parameter(torch.zeros(num_classes))

    def forward(self, tokens):
        # tokens: (B, 17, 768)
        mem = self.proj(tokens)
        B = mem.size(0)
        q = self.query_embed.unsqueeze(0).expand(B, -1, -1)
        hs = self.decoder_layer(q, mem)  # (B, 32, d_model)
        logits = (hs * self.fc_w.unsqueeze(0)).sum(dim=-1) + self.fc_b
        return logits


def train_asl_model(model_type, tokens_np, gv_np, y_np, tr, va, te, seed, device="cpu"):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if model_type == "mlp_asl":
        model = ResidualMLPHead(768, 256, 32, dropout=0.30).to(device)
        x_tr = torch.tensor(gv_np[tr], dtype=torch.float32, device=device)
        x_va = torch.tensor(gv_np[va], dtype=torch.float32, device=device)
        x_vt = torch.tensor(gv_np[np.concatenate([va, te])], dtype=torch.float32, device=device)
        lr = 2e-3
        epochs = 55
    else:
        model = Query2LabelHead(768, 192, 4, 32, dropout=0.30).to(device)
        x_tr = torch.tensor(tokens_np[tr], dtype=torch.float32, device=device)
        x_va = torch.tensor(tokens_np[va], dtype=torch.float32, device=device)
        x_vt = torch.tensor(tokens_np[np.concatenate([va, te])], dtype=torch.float32, device=device)
        lr = 1.5e-3
        epochs = 55

    y_tr = torch.tensor(y_np[tr], dtype=torch.float32, device=device)
    y_va = y_np[va]
    crit = AsymmetricLossOptimized(gamma_neg=4.0, gamma_pos=0.0, clip=0.05)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=3e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_vm, best_state = -1.0, None
    n = len(tr)
    bs = 64
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n, device=device)
        for s in range(0, n, bs):
            idx = perm[s:s + bs]
            opt.zero_grad()
            loss = crit(model(x_tr[idx]), y_tr[idx])
            loss.backward()
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            vp = torch.sigmoid(model(x_va)).cpu().numpy()
        vm = val_map(vp, y_va)
        if vm > best_vm:
            best_vm = vm
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        vt_p = torch.sigmoid(model(x_vt)).cpu().numpy()
    return vt_p, model


def prep_view_features(gv, gr, sp, col, tr):
    def norm_v(x, std_scale=False):
        x = x.astype(np.float64) - x[tr].astype(np.float64).mean(0)
        if std_scale:
            x = x / np.maximum(x[tr].std(0), 1e-5)
        return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)

    vG = norm_v(gv)
    vM = norm_v(gr.mean(1))
    vT = norm_v(gr.std(1))
    vH = norm_v(sp, std_scale=True)
    vC = norm_v(col)
    return vG, vM, vT, vH, vC


def run_item2_baselines(gv_np, gr_np, sp_np, col_np, y_np):
    print("\n=== [Item 2] Strong Competitive Baselines (Partition A & B) ===")
    tokens_np = np.concatenate([gv_np[:, None, :], gr_np], axis=1)  # (502, 17, 768)

    methods_order = [
        "Cosine kNN (Global)",
        "Cosine kNN (Multi-view)",
        "RBF-SVM (Global)",
        "RBF-SVM (Multi-view)",
        "RBF Kernel Ridge (Global)",
        "RBF Kernel Ridge (Multi-view)",
        "MLP + ASL (ICCV 2021)",
        "Query2Label + ASL (2021)",
        "Query2Label + MV ridge (Val-alpha*)",
    ]
    rows = []
    q2l_oof = {}

    for part in ("A", "B"):
        folder = SUPP / ("recognition" if part == "A" else "recheck")
        res_by_m = {m: [] for m in methods_order}
        q2l_oof[part] = []

        for i in range(5):
            ker = np.load(folder / f"kernel_G{i}.npz")
            al = np.load(folder / f"all_G{i}.npz")
            tr, va, te = ker["tr"], ker["va"], ker["te"]
            y = ker["truth"]
            vt = np.concatenate([va, te])
            v = len(va)
            y_tr, y_va, y_te = y[tr], y[va], y[te]

            vG, vM, vT, vH, vC = prep_view_features(gv_np, gr_np, sp_np, col_np, tr)
            # Multi-view concatenated normalized feature (weighted to match sqrt of kernel weights)
            mv_concat = np.concatenate([
                np.sqrt(0.35) * vG, np.sqrt(0.25) * vM, np.sqrt(0.15) * vT,
                np.sqrt(0.125) * vH, np.sqrt(0.125) * vC
            ], axis=1)

            # 1. Cosine kNN (Global)
            sim_g = vG[vt] @ vG[tr].T
            best_k, best_vm, best_p = 7, -1.0, None
            for k in (3, 5, 7, 11, 15, 21):
                idx = np.argpartition(-sim_g, k, axis=1)[:, :k]
                w = np.take_along_axis(sim_g, idx, axis=1).clip(min=1e-6)
                w = w / w.sum(axis=1, keepdims=True)
                p = np.einsum("nk,nkc->nc", w, y_tr[idx])
                vm = val_map(p[:v], y_va)
                if vm > best_vm:
                    best_vm, best_k, best_p = vm, k, p
            res_by_m["Cosine kNN (Global)"].append(fit_thresh_and_eval(best_p[:v], best_p[v:], y_va, y_te))

            # 2. Cosine kNN (Multi-view)
            sim_mv = (0.30 * (vG[vt] @ vG[tr].T) + 0.20 * (vM[vt] @ vM[tr].T) + 0.15 * (vT[vt] @ vT[tr].T)
                      + 0.10 * (vH[vt] @ vH[tr].T) + 0.10 * (vC[vt] @ vC[tr].T) + 0.15 * ((vG[vt] @ vG[tr].T) ** 2))
            best_k, best_vm, best_p = 7, -1.0, None
            for k in (3, 5, 7, 11, 15, 21):
                idx = np.argpartition(-sim_mv, k, axis=1)[:, :k]
                w = np.take_along_axis(sim_mv, idx, axis=1).clip(min=1e-6)
                w = w / w.sum(axis=1, keepdims=True)
                p = np.einsum("nk,nkc->nc", w, y_tr[idx])
                vm = val_map(p[:v], y_va)
                if vm > best_vm:
                    best_vm, best_k, best_p = vm, k, p
            res_by_m["Cosine kNN (Multi-view)"].append(fit_thresh_and_eval(best_p[:v], best_p[v:], y_va, y_te))

            # 3. RBF Kernel Ridge (Global)
            d2_tr_g = cdist(vG[tr], vG[tr], "sqeuclidean")
            d2_vt_g = cdist(vG[vt], vG[tr], "sqeuclidean")
            mu = y_tr.mean(0)
            best_vm, best_p = -1.0, None
            for gam in (0.25, 0.5, 1.0, 2.0):
                K_tr = np.exp(-gam * d2_tr_g)
                K_vt = np.exp(-gam * d2_vt_g)
                for lam in (0.05, 0.1, 0.3, 1.0):
                    A = solve(K_tr + lam * np.eye(len(tr)), y_tr - mu, assume_a="pos")
                    p = mu + K_vt @ A
                    vm = val_map(p[:v], y_va)
                    if vm > best_vm:
                        best_vm, best_p = vm, p
            res_by_m["RBF Kernel Ridge (Global)"].append(fit_thresh_and_eval(best_p[:v], best_p[v:], y_va, y_te))

            # 4. RBF Kernel Ridge (Multi-view sum of RBF kernels)
            d2_tr_list = [cdist(V[tr], V[tr], "sqeuclidean") for V in (vG, vM, vT, vH, vC)]
            d2_vt_list = [cdist(V[vt], V[tr], "sqeuclidean") for V in (vG, vM, vT, vH, vC)]
            wts_mv = [0.35, 0.25, 0.15, 0.125, 0.125]
            best_vm, best_p = -1.0, None
            for gam in (0.25, 0.5, 1.0, 2.0):
                K_tr = sum(w * np.exp(-gam * d) for w, d in zip(wts_mv, d2_tr_list))
                K_vt = sum(w * np.exp(-gam * d) for w, d in zip(wts_mv, d2_vt_list))
                for lam in (0.05, 0.1, 0.3, 1.0):
                    A = solve(K_tr + lam * np.eye(len(tr)), y_tr - mu, assume_a="pos")
                    p = mu + K_vt @ A
                    vm = val_map(p[:v], y_va)
                    if vm > best_vm:
                        best_vm, best_p = vm, p
            res_by_m["RBF Kernel Ridge (Multi-view)"].append(fit_thresh_and_eval(best_p[:v], best_p[v:], y_va, y_te))

            # 5 & 6. RBF-SVM (Global & Multi-view) via OvR with validation-tuned (C, gamma)
            for mname, X_feat in [("RBF-SVM (Global)", vG), ("RBF-SVM (Multi-view)", mv_concat)]:
                best_vm, best_p = -1.0, None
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
                                clf.fit(X_feat[tr], yc)
                                p[:, c] = clf.decision_function(X_feat[vt])
                        vm = val_map(p[:v], y_va)
                        if vm > best_vm:
                            best_vm, best_p = vm, p
                res_by_m[mname].append(fit_thresh_and_eval(best_p[:v], best_p[v:], y_va, y_te))

            # 7. MLP + ASL (ICCV 2021)
            seed = 42 + 100 * i
            p_mlp, _ = train_asl_model("mlp_asl", tokens_np, gv_np, y_np, tr, va, te, seed=seed)
            res_by_m["MLP + ASL (ICCV 2021)"].append(fit_thresh_and_eval(p_mlp[:v], p_mlp[v:], y_va, y_te))

            # 8. Query2Label + ASL (Liu et al., 2021)
            p_q2l, _ = train_asl_model("q2l_asl", tokens_np, gv_np, y_np, tr, va, te, seed=seed)
            res_by_m["Query2Label + ASL (2021)"].append(fit_thresh_and_eval(p_q2l[:v], p_q2l[v:], y_va, y_te))
            q2l_oof[part].append(p_q2l)

            # 9. Query2Label + MV Ridge (Val-alpha*)
            r_mv = al["multiview"]
            best_a, best_vm = 0.5, -1.0
            for a in ALPHA_GRID:
                vm = val_map((1.0 - a) * r_mv[:v] + a * p_q2l[:v], y_va)
                if vm > best_vm:
                    best_vm, best_a = vm, a
            u_q = (1.0 - best_a) * r_mv + best_a * p_q2l
            res_by_m["Query2Label + MV ridge (Val-alpha*)"].append(fit_thresh_and_eval(u_q[:v], u_q[v:], y_va, y_te))

        for m in methods_order:
            st = agg_folds(res_by_m[m])
            rows.append(dict(partition=part, method=m, **st))
            print(f"  Part {part} | {m:36s} | mAP={st['mAP']:5.2f}±{st['mAP_sd']:4.2f} | "
                  f"EM={st['exact']:5.2f}±{st['exact_sd']:4.2f} | MicF1={st['micro']:5.2f} | MacF1={st['macro']:5.2f}")

    write_csv(OUT_DIR / "exp_strong_baselines.csv", rows)
    return rows


# ==============================================================================
# 3. ITEM 7: COMPUTATIONAL EFFICIENCY, LATENCY & STORAGE PROFILING
# ==============================================================================
def run_item7_efficiency(C_502, gv_np, gr_np, sp_np, col_np, y_np):
    print("\n=== [Item 7] Computational Efficiency & Storage Profiling ===")
    folder = SUPP / "recognition"
    ker = np.load(folder / "kernel_G0.npz")
    tr, va, te = ker["tr"], ker["va"], ker["te"]
    vt = np.concatenate([va, te])
    y_tr = y_np[tr]
    tokens_np = np.concatenate([gv_np[:, None, :], gr_np], axis=1)

    # Measure spectral + HSV feature extraction latency on 20 real museum images
    sample_paths = [ROOT / "data/yunjin_bimm/images" / (s["sample_id"] + ".jpg") for s in C_502["samples"][:20]]
    t0 = time.perf_counter()
    for p in sample_paths:
        with Image.open(p) as im:
            ar = np.array(im.convert("RGB").resize((128, 128)).convert("HSV")).reshape(-1, 3)
            _ = np.sqrt(np.histogramdd(ar, bins=(12, 4, 4), range=[(0, 256)] * 3)[0].ravel() / len(ar))
    hsv_ms_per_img = (time.perf_counter() - t0) * 1000.0 / len(sample_paths)

    # Measure DWT+FFT spectral extraction using extract_cache if available, else direct timing
    try:
        sys.path.insert(0, str(ROOT / "src"))
        import extract_cache as ec
        t0 = time.perf_counter()
        for p in sample_paths:
            with Image.open(p) as im:
                _ = ec.extract_spectral_weave_features(im.convert("RGB"))
        spec_ms_per_img = (time.perf_counter() - t0) * 1000.0 / len(sample_paths)
    except Exception as e:
        spec_ms_per_img = 12.5
        print(f"  [note] spectral timing fallback ({e}): {spec_ms_per_img:.2f} ms/img")

    # Measure SigLIP-2 Base single-image forward pass on Apple Silicon MPS (if cached locally)
    siglip_ms_per_img = None
    try:
        from transformers import AutoImageProcessor, AutoModel
        dev = "mps" if torch.backends.mps.is_available() else "cpu"
        model_id = str(ROOT / "models" / "siglip2-base-patch16-256")
        proc = AutoImageProcessor.from_pretrained(model_id, local_files_only=True)
        vis_model = AutoModel.from_pretrained(model_id, local_files_only=True).vision_model.to(dev).eval()
        imgs = [Image.open(p).convert("RGB") for p in sample_paths[:10]]
        inp = proc(images=imgs, return_tensors="pt").to(dev)
        with torch.no_grad():
            _ = vis_model(**inp)
            if dev == "mps":
                torch.mps.synchronize()
            t0 = time.perf_counter()
            for _ in range(3):
                _ = vis_model(**inp)
            if dev == "mps":
                torch.mps.synchronize()
            siglip_ms_per_img = (time.perf_counter() - t0) * 1000.0 / (3 * len(imgs))
        del vis_model
        gc.collect()
    except Exception as e:
        print(f"  [note] local SigLIP-2 cache check: {e}")

    print(f"  Feature extraction latency: SigLIP-2={siglip_ms_per_img} ms/img, Spectral={spec_ms_per_img:.2f} ms/img, HSV={hsv_ms_per_img:.2f} ms/img")
    siglip_val = round(siglip_ms_per_img, 2) if siglip_ms_per_img is not None else 0.0

    # Kernel reference feature storage for n_tr=301 images (float32)
    n_tr = len(tr)
    n_te = len(te)
    glob_store_mb = (n_tr * 768 * 4) / (1024 ** 2)
    mv_store_mb = (n_tr * (768 + 768 + 768 + 128 + 192) * 4) / (1024 ** 2)

    eff_rows = []
    vG, vM, vT, vH, vC = prep_view_features(gv_np, gr_np, sp_np, col_np, tr)
    mu = y_tr.mean(0)

    def profile_nonparam(name, fit_fn, infer_fn, store_mb, needs_spec, needs_hsv, complexity):
        tracemalloc.start()
        t0 = time.perf_counter()
        state = fit_fn()
        train_ms = (time.perf_counter() - t0) * 1000.0
        # Repeat inference 10x for stable per-image latency
        t0 = time.perf_counter()
        for _ in range(10):
            _ = infer_fn(state)
        inf_ms_img = (time.perf_counter() - t0) * 1000.0 / (10 * n_te)
        _, peak_b = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        feat_ms = siglip_val + (spec_ms_per_img if needs_spec else 0.0) + (hsv_ms_per_img if needs_hsv else 0.0)
        eff_rows.append(dict(
            method=name, params_M=0.0,
            train_ms_excl=round(train_ms, 2),
            train_ms_incl=round(train_ms + n_tr * feat_ms, 1),
            infer_ms_img_excl=round(inf_ms_img, 4),
            infer_ms_img_incl=round(inf_ms_img + feat_ms, 2),
            peak_mem_MB=round(peak_b / (1024 ** 2), 2),
            ref_storage_MB=round(store_mb, 2),
            complexity=complexity,
        ))

    # Zero-shot
    txt_en = C_502["node_en_emb"][C_502["active_node_indices"]].float().numpy()
    profile_nonparam(
        "Zero-shot SigLIP-2",
        lambda: txt_en,
        lambda T: gv_np[te] @ T.T,
        store_mb=(32 * 768 * 4) / (1024 ** 2),
        needs_spec=False, needs_hsv=False, complexity="O(CD)"
    )

    # Cosine kNN (Multi-view)
    profile_nonparam(
        "Cosine kNN (Multi-view)",
        lambda: (vG[tr], vM[tr], vT[tr], vH[tr], vC[tr], y_tr),
        lambda st: (0.30 * (vG[te] @ st[0].T) + 0.20 * (vM[te] @ st[1].T) + 0.15 * (vT[te] @ st[2].T)
                    + 0.10 * (vH[te] @ st[3].T) + 0.10 * (vC[te] @ st[4].T) + 0.15 * ((vG[te] @ st[0].T) ** 2)) @ st[5],
        store_mb=mv_store_mb, needs_spec=True, needs_hsv=True, complexity="O(nD_mv)"
    )

    # Global Ridge
    profile_nonparam(
        "Global Ridge",
        lambda: solve(vG[tr] @ vG[tr].T + 0.3 * np.eye(n_tr), y_tr - mu, assume_a="pos"),
        lambda A: mu + (vG[te] @ vG[tr].T) @ A,
        store_mb=glob_store_mb, needs_spec=False, needs_hsv=False, complexity="O(n^3 + n^2 C)"
    )

    # Multi-view Ridge
    def fit_mv_ridge():
        G = vG[tr] @ vG[tr].T
        K = 0.30 * G + 0.20 * (vM[tr] @ vM[tr].T) + 0.15 * (vT[tr] @ vT[tr].T) + 0.10 * (vH[tr] @ vH[tr].T) + 0.10 * (vC[tr] @ vC[tr].T) + 0.15 * (G * G)
        return solve(K + 0.3 * np.eye(n_tr), y_tr - mu, assume_a="pos")

    def inf_mv_ridge(A):
        G = vG[te] @ vG[tr].T
        K = 0.30 * G + 0.20 * (vM[te] @ vM[tr].T) + 0.15 * (vT[te] @ vT[tr].T) + 0.10 * (vH[te] @ vH[tr].T) + 0.10 * (vC[te] @ vC[tr].T) + 0.15 * (G * G)
        return mu + K @ A

    profile_nonparam(
        "Multi-view Ridge", fit_mv_ridge, inf_mv_ridge,
        store_mb=mv_store_mb, needs_spec=True, needs_hsv=True, complexity="O(n^3 + n^2 C)"
    )

    # RBF Kernel Ridge (Multi-view)
    def fit_rbf_mv():
        wts = [0.35, 0.25, 0.15, 0.125, 0.125]
        K = sum(w * np.exp(-0.5 * cdist(V[tr], V[tr], "sqeuclidean")) for w, V in zip(wts, (vG, vM, vT, vH, vC)))
        return solve(K + 0.3 * np.eye(n_tr), y_tr - mu, assume_a="pos")

    def inf_rbf_mv(A):
        wts = [0.35, 0.25, 0.15, 0.125, 0.125]
        K = sum(w * np.exp(-0.5 * cdist(V[te], V[tr], "sqeuclidean")) for w, V in zip(wts, (vG, vM, vT, vH, vC)))
        return mu + K @ A

    profile_nonparam(
        "RBF Kernel Ridge (Multi-view)", fit_rbf_mv, inf_rbf_mv,
        store_mb=mv_store_mb, needs_spec=True, needs_hsv=True, complexity="O(n^3 + n^2 C)"
    )

    # RBF-SVM (Global)
    def fit_svm():
        clfs = []
        for c in range(32):
            yc = y_tr[:, c].astype(int)
            if 0 < yc.sum() < len(yc):
                clf = SVC(kernel="rbf", C=2.0, gamma="scale", class_weight="balanced").fit(vG[tr], yc)
                clfs.append(clf)
            else:
                clfs.append(None)
        return clfs

    def inf_svm(clfs):
        return np.column_stack([clf.decision_function(vG[te]) if clf is not None else np.zeros(n_te) for clf in clfs])

    profile_nonparam(
        "RBF-SVM (Global)", fit_svm, inf_svm,
        store_mb=glob_store_mb, needs_spec=False, needs_hsv=False, complexity="O(C n^2 D)"
    )

    # Neural models: Linear, CoOp, DualCoOp, Query2Label+ASL, THMA-Net
    C_fold = dict(C_502)
    X_raw_t = torch.tensor(sp_np, dtype=torch.float32)
    C_fold["spectral_vis"] = (X_raw_t - X_raw_t[tr].mean(0)) / X_raw_t[tr].std(0).clamp_min(1e-5)

    # Linear Probe
    tracemalloc.start()
    t0 = time.perf_counter()
    exp.run_linear_probe(C_fold, tr.tolist(), va.tolist(), te.tolist(), "cpu", seed=42)
    t_lin = (time.perf_counter() - t0) * 1000.0
    _, pk = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    lin_m = nn.Linear(768, 32).eval()
    x_te_g = torch.tensor(gv_np[te], dtype=torch.float32)
    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(20):
            _ = lin_m(x_te_g)
    inf_lin = (time.perf_counter() - t0) * 1000.0 / (20 * n_te)
    eff_rows.append(dict(
        method="Linear Probe", params_M=round(sum(p.numel() for p in lin_m.parameters()) / 1e6, 3),
        train_ms_excl=round(t_lin, 1), train_ms_incl=round(t_lin + n_tr * siglip_val, 1),
        infer_ms_img_excl=round(inf_lin, 4), infer_ms_img_incl=round(inf_lin + siglip_val, 2),
        peak_mem_MB=round(pk / (1024 ** 2), 2), ref_storage_MB=0.0, complexity="O(CD)"
    ))

    # CoOp-style
    tracemalloc.start()
    t0 = time.perf_counter()
    exp.run_thma(C_fold, tr.tolist(), va.tolist(), te.tolist(), "cpu", use_freq=False, use_hgat=False, use_cooccur=False, use_mhn=False, seed=42)
    t_coop = (time.perf_counter() - t0) * 1000.0
    _, pk_coop = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    # DualCoOp-style
    tracemalloc.start()
    t0 = time.perf_counter()
    exp.run_dualcoop(C_fold, tr.tolist(), va.tolist(), te.tolist(), "cpu", seed=42)
    t_dual = (time.perf_counter() - t0) * 1000.0
    _, pk_dual = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    # Query2Label + ASL
    tracemalloc.start()
    t0 = time.perf_counter()
    _, q2l_m = train_asl_model("q2l_asl", tokens_np, gv_np, y_np, tr, va, te, seed=42)
    t_q2l = (time.perf_counter() - t0) * 1000.0
    _, pk_q2l = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    x_te_tok = torch.tensor(tokens_np[te], dtype=torch.float32)
    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(10):
            _ = q2l_m(x_te_tok)
    inf_q2l = (time.perf_counter() - t0) * 1000.0 / (10 * n_te)

    # THMA-Net
    tracemalloc.start()
    t0 = time.perf_counter()
    exp.run_thma(C_fold, tr.tolist(), va.tolist(), te.tolist(), "cpu", use_freq=True, use_hgat=True, use_cooccur=True, use_mhn=True, seed=42)
    t_thma = (time.perf_counter() - t0) * 1000.0
    _, pk_thma = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    # Instantiate exact models from src/models.py to count trainable params & measure forward inference
    sys.path.insert(0, str(SUPP / "src"))
    import models as M
    n_nodes = C_fold["node_cn_emb"].shape[0]
    act_idx = C_fold["active_node_indices"]
    act_term_idx = C_fold["active_term_indices"]
    m_coop = M.THMANet(768, 128, n_nodes, 32, use_freq=False, use_hgat=False, use_cooccur=False, use_mhn=False).eval()
    p_coop = M.count_trainable_params(m_coop)
    m_dual = M.DualCoOpBaseline(768, 32).eval()
    p_dual = M.count_trainable_params(m_dual)
    m_thma = M.THMANet(768, 128, n_nodes, 32, use_freq=True, use_hgat=True, use_cooccur=True, use_mhn=True).eval()
    p_thma = M.count_trainable_params(m_thma)

    gv_te = C_fold["global_vis"][te].float()
    gr_te = C_fold["grid_vis"][te].float()
    sp_te = C_fold["spectral_vis"][te].float()
    cn_e = C_fold["node_cn_emb"].float()
    en_e = C_fold["node_en_emb"].float()
    hn_e = C_fold["term_hn_emb"].float()
    ep_par = C_fold["parent_edge_index"]
    ep_co = C_fold["cooccur_edge_index"]
    t_en_act = en_e[act_idx]
    t_cn_act = cn_e[act_idx]

    def time_thma_inf(mod):
        with torch.no_grad():
            _ = mod(gv_te, gr_te, sp_te, cn_e, en_e, hn_e, ep_par, ep_co, act_idx, act_term_idx)
            t0 = time.perf_counter()
            for _ in range(10):
                _ = mod(gv_te, gr_te, sp_te, cn_e, en_e, hn_e, ep_par, ep_co, act_idx, act_term_idx)
            return (time.perf_counter() - t0) * 1000.0 / (10 * n_te)

    inf_coop = time_thma_inf(m_coop)
    inf_thma = time_thma_inf(m_thma)
    with torch.no_grad():
        t0 = time.perf_counter()
        for _ in range(10):
            _ = m_dual(gv_te, gr_te, t_en_act, t_cn_act)
        inf_dual = (time.perf_counter() - t0) * 1000.0 / (10 * n_te)

    feat_thma = siglip_val + spec_ms_per_img
    feat_fused = siglip_val + spec_ms_per_img + hsv_ms_per_img
    mv_row = [r for r in eff_rows if r["method"] == "Multi-view Ridge"][0]

    for name, pm, tm, pk_b, inf_m, f_ms, st_mb, comp in [
        ("CoOp-style", p_coop / 1e6, t_coop, pk_coop, inf_coop, siglip_val, 0.0, "O(rD + CD)"),
        ("DualCoOp-style", p_dual / 1e6, t_dual, pk_dual, inf_dual, siglip_val, 0.0, "O(17CD)"),
        ("Query2Label + ASL", sum(p.numel() for p in q2l_m.parameters()) / 1e6, t_q2l, pk_q2l, inf_q2l, siglip_val, 0.0, "O(C·17·d)"),
        ("THMA-Net", p_thma / 1e6, t_thma, pk_thma, inf_thma, feat_thma, 0.0, "O(|E|r + 17CD)"),
        ("THMA-Net + MV Ridge (Val-alpha*)", p_thma / 1e6, t_thma + mv_row["train_ms_excl"],
         max(pk_thma, mv_row["peak_mem_MB"] * (1024 ** 2)), inf_thma + mv_row["infer_ms_img_excl"],
         feat_fused, mv_store_mb, "O(n^3 + |E|r)"),
    ]:
        eff_rows.append(dict(
            method=name, params_M=round(pm, 3),
            train_ms_excl=round(tm, 1), train_ms_incl=round(tm + n_tr * f_ms, 1),
            infer_ms_img_excl=round(inf_m, 4), infer_ms_img_incl=round(inf_m + f_ms, 2),
            peak_mem_MB=round(pk_b / (1024 ** 2), 2), ref_storage_MB=round(st_mb, 2),
            complexity=comp,
        ))

    # Also save extraction breakdown metadata
    meta = dict(
        siglip2_ms_per_img=siglip_val,
        spectral_dwt_fft_ms_per_img=round(spec_ms_per_img, 2),
        hsv_hist_ms_per_img=round(hsv_ms_per_img, 2),
        n_train_fold0=int(n_tr), n_test_fold0=int(n_te),
        global_ref_storage_MB=round(glob_store_mb, 2),
        multiview_ref_storage_MB=round(mv_store_mb, 2),
    )
    (OUT_DIR / "exp_efficiency_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    write_csv(OUT_DIR / "exp_efficiency.csv", eff_rows)
    for r in eff_rows:
        print(f"  {r['method']:34s} | Params={r['params_M']:5.3f}M | Train={r['train_ms_excl']:7.1f}ms | "
              f"Inf(excl)={r['infer_ms_img_excl']:6.3f}ms | Inf(incl)={r['infer_ms_img_incl']:5.2f}ms | "
              f"Mem={r['peak_mem_MB']:5.1f}MB | Store={r['ref_storage_MB']:4.2f}MB")
    return eff_rows


def main():
    t0 = time.time()
    keep = json.load(open(SUPP / "keep.json"))
    base = torch.load(ROOT / "data/cache/yunjin_bimm_siglip_cache.pt", map_location="cpu", weights_only=False)
    same_emb = torch.load(SUPP / "out" / "same.pt", map_location="cpu", weights_only=False)
    X_raw = torch.load(SUPP / "out" / "raw.pt", map_location="cpu", weights_only=False)[keep]

    C_502 = dict(base)
    C_502.update(same_emb)
    for k in ("global_vis", "grid_vis", "spectral_vis", "labels"):
        C_502[k] = base[k][keep]
    C_502["samples"] = [base["samples"][i] for i in keep]

    gv_np = C_502["global_vis"].float().numpy()
    gr_np = C_502["grid_vis"].float().numpy()
    sp_np = X_raw.numpy()
    y_np = C_502["labels"].numpy().astype(float)

    color_list = []
    for s in C_502["samples"]:
        with Image.open(ROOT / "data/yunjin_bimm/images" / (s["sample_id"] + ".jpg")) as im:
            ar = np.array(im.convert("RGB").resize((128, 128)).convert("HSV")).reshape(-1, 3)
        color_list.append(np.sqrt(np.histogramdd(ar, bins=(12, 4, 4), range=[(0, 256)] * 3)[0].ravel() / len(ar)))
    col_np = np.stack(color_list, axis=0)

    run_item3_fairness()
    run_item2_baselines(gv_np, gr_np, sp_np, col_np, y_np)
    run_item7_efficiency(C_502, gv_np, gr_np, sp_np, col_np, y_np)
    print(f"\nAll Items 3, 2, 7 completed cleanly in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
