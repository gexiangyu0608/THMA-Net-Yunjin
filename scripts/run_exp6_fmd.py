#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Experiment 6: Complete Public Benchmark Verification on MIT Flickr Material Database (FMD)
(1,000 images, 10 surface material classes: fabric, foliage, glass, leather, metal, paper,
plastic, stone, water, wood).

Evaluates the core multi-view kernel ridge and fusion framework alongside all visual baselines
under IDENTICAL frozen SigLIP-2 Base features, splits, and seeds as `src/run_fmd_generalization.py`:
  - Protocol A: 16-shot few-shot recognition (5 stratified seeds: 160 train / 40 val / 800 test)
  - Protocol B: 5-fold stratified cross-validation (700 train / 100 val / 200 test)

Models compared:
  1. Zero-shot SigLIP-2
  2. Linear Probe (Vision-Only)
  3. Tip-Adapter (Training-Free)
  4. CoOp-Style Adapter
  5. Region-Adapter w/o FS-DGA
  6. FS-DGA (Region + 2D-DWT/FFT Freq)
  7. Global Ridge (G, lambda=0.3)
  8. Multi-view Ridge (6-term kernel K, lambda=0.3)
  9. FS-DGA + Multi-view Ridge (Fixed alpha=0.50)
 10. FS-DGA + Multi-view Ridge (Validation-selected alpha*)

Reports Top-1 Accuracy, Macro-F1, Fabric Accuracy, Metal Accuracy (Mean +/- sample SD),
parameter count, training time, and inference time.
"""

import csv
import json
import math
import os
import sys
import time
from pathlib import Path

for k in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from scipy.linalg import solve
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from run_fmd_generalization import FMDFreqSpatialModel
from models import count_trainable_params

FMD_IMG_DIR = ROOT / "data" / "fmd" / "image"
FMD_CACHE = ROOT / "data" / "cache" / "fmd_siglip2_cache.pt"
OUT_DIR = ROOT / "paper" / "revised" / "source_data"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def extract_fmd_hsv_histograms(classes):
    """Extract 12x4x4 square-root HSV histograms (128x128) matching `supplement/kernels.py`."""
    hists = []
    for c in classes:
        imgs = sorted([p for p in (FMD_IMG_DIR / c).iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
        for p in imgs:
            with Image.open(p) as im:
                ar = np.array(im.convert("RGB").resize((128, 128)).convert("HSV")).reshape(-1, 3)
            h = np.sqrt(np.histogramdd(ar, bins=(12, 4, 4), range=[(0, 256)] * 3)[0].ravel() / len(ar))
            hists.append(h)
    return np.stack(hists, axis=0)


def make_kernel(x, tr, standard=False):
    x = x.astype(np.float64) - x[tr].astype(np.float64).mean(0)
    if standard:
        x = x / np.maximum(x[tr].std(0), 1e-5)
    x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)
    return x @ x[tr].T


def ridge_predict(K, y_oh, tr, va, te, lam=0.3):
    mu = y_oh[tr].mean(0)
    t0 = time.perf_counter()
    A = solve(K[tr] + lam * np.eye(len(tr)), y_oh[tr] - mu, assume_a="pos")
    tr_sec = time.perf_counter() - t0
    t1 = time.perf_counter()
    va_pred = K[va] @ A + mu
    te_pred = K[te] @ A + mu
    inf_sec = time.perf_counter() - t1
    return va_pred, te_pred, tr_sec, inf_sec


def eval_protocol(cache, color_all, splits_list, device, protocol_name, epochs=60):
    gv_all = cache["global_vis"].float()
    gr_all = cache["grid_vis"].float()
    sp_raw = cache["spectral_vis"].float()
    y_all = cache["labels"]
    y_np = y_all.numpy()
    num_classes = len(cache["classes"])
    y_oh = np.eye(num_classes, dtype=np.float64)[y_np]
    te_emb = cache["text_emb"].float().to(device)
    classes = cache["classes"]
    fab_idx = classes.index("fabric")
    met_idx = classes.index("metal")

    gv_np = gv_all.numpy()
    gr_np = gr_all.numpy()
    sp_np = sp_raw.numpy()

    alpha_grid = [0.0, 0.1, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

    method_order = [
        "Zero-shot SigLIP-2",
        "Linear Probe (Vision-Only)",
        "Tip-Adapter (Training-Free)",
        "CoOp-Style Adapter",
        "Region-Adapter w/o FS-DGA",
        "FS-DGA (Region + Freq)",
        "Global Ridge",
        "Multi-view Ridge",
        "FS-DGA + Multi-view Ridge (α=0.50)",
        "FS-DGA + Multi-view Ridge (Val-α*)",
    ]
    stats = {m: dict(acc=[], mf1=[], fab=[], met=[], tr_ms=[], inf_ms=[], params=0.0, alphas=[]) for m in method_order}

    def record(m, preds_np, y_te_np, tr_s, inf_s, params_m=0.0, alpha_sel=None):
        acc = float((preds_np == y_te_np).mean() * 100.0)
        mf1 = float(f1_score(y_te_np, preds_np, average="macro", zero_division=0) * 100.0)
        fab = float((preds_np[y_te_np == fab_idx] == fab_idx).mean() * 100.0)
        met = float((preds_np[y_te_np == met_idx] == met_idx).mean() * 100.0)
        stats[m]["acc"].append(acc)
        stats[m]["mf1"].append(mf1)
        stats[m]["fab"].append(fab)
        stats[m]["met"].append(met)
        stats[m]["tr_ms"].append(tr_s * 1000.0)
        stats[m]["inf_ms"].append(inf_s * 1000.0)
        stats[m]["params"] = params_m
        if alpha_sel is not None:
            stats[m]["alphas"].append(alpha_sel)

    for s_idx, (tr, va, te) in enumerate(splits_list):
        tr_arr, va_arr, te_arr = np.array(tr), np.array(va), np.array(te)
        y_va_np, y_te_np = y_np[va_arr], y_np[te_arr]

        # Spectral standardization strictly from train split
        sp_mean = sp_raw[tr].mean(0, keepdim=True)
        sp_std = sp_raw[tr].std(0, keepdim=True).clamp(min=1e-5)
        sp_norm = (sp_raw - sp_mean) / sp_std

        gv_tr, gr_tr, sp_tr, y_tr = gv_all[tr].to(device), gr_all[tr].to(device), sp_norm[tr].to(device), y_all[tr].to(device)
        gv_va, gr_va, sp_va, y_va = gv_all[va].to(device), gr_all[va].to(device), sp_norm[va].to(device), y_all[va].to(device)
        gv_te, gr_te, sp_te, y_te = gv_all[te].to(device), gr_all[te].to(device), sp_norm[te].to(device), y_all[te].to(device)

        # 1. Zero-shot
        t0 = time.perf_counter()
        with torch.no_grad():
            zs_preds = (gv_te @ te_emb.t()).argmax(-1).cpu().numpy()
        record("Zero-shot SigLIP-2", zs_preds, y_te_np, 0.0, time.perf_counter() - t0, 0.0)

        # 2. Tip-Adapter
        t0 = time.perf_counter()
        with torch.no_grad():
            aff = torch.exp(-5.5 * (1.0 - (gv_te @ gv_tr.t())))
            y_oh_t = F.one_hot(y_tr, num_classes).float()
            tip_preds = (18.0 * (gv_te @ te_emb.t()) + 1.5 * (aff @ y_oh_t)).argmax(-1).cpu().numpy()
        record("Tip-Adapter (Training-Free)", tip_preds, y_te_np, 0.0, time.perf_counter() - t0, 0.0)

        # 3. Linear Probe
        torch.manual_seed(42 + s_idx)
        head = nn.Linear(768, num_classes).to(device)
        p_lp = round(count_trainable_params(head) / 1e6, 3)
        opt = torch.optim.AdamW(head.parameters(), lr=5e-3, weight_decay=1e-3)
        best_va, best_st = -1.0, None
        t0 = time.perf_counter()
        for _ in range(epochs):
            head.train()
            perm = torch.randperm(len(tr), device=device)
            for s in range(0, len(tr), 64):
                idx = perm[s : s + 64]
                opt.zero_grad()
                F.cross_entropy(head(gv_tr[idx]), y_tr[idx]).backward()
                opt.step()
            head.eval()
            with torch.no_grad():
                va_acc = float((head(gv_va).argmax(-1) == y_va).float().mean().item())
                if va_acc >= best_va:
                    best_va, best_st = va_acc, {k: v.cpu().clone() for k, v in head.state_dict().items()}
        tr_lp = time.perf_counter() - t0
        head.load_state_dict(best_st)
        t1 = time.perf_counter()
        with torch.no_grad():
            lp_preds = head(gv_te).argmax(-1).cpu().numpy()
        record("Linear Probe (Vision-Only)", lp_preds, y_te_np, tr_lp, time.perf_counter() - t1, p_lp)

        # 4-6. Learned adapters (CoOp-Style, Region-Only, FS-DGA)
        fsdga_va_prob, fsdga_te_prob, tr_fs, inf_fs, p_fs = None, None, 0.0, 0.0, 0.0
        for mname, uf, ur in [
            ("CoOp-Style Adapter",        False, False),
            ("Region-Adapter w/o FS-DGA", False, True),
            ("FS-DGA (Region + Freq)",    True,  True),
        ]:
            torch.manual_seed(42 + s_idx)
            m = FMDFreqSpatialModel(num_classes=num_classes, use_freq=uf, use_region=ur).to(device)
            p_m = round(count_trainable_params(m) / 1e6, 3)
            opt = torch.optim.AdamW(m.parameters(), lr=2e-3, weight_decay=2e-3)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
            best_va, best_st = -1.0, None
            t0 = time.perf_counter()
            for _ in range(epochs):
                m.train()
                perm = torch.randperm(len(tr), device=device)
                for s in range(0, len(tr), 64):
                    idx = perm[s : s + 64]
                    opt.zero_grad()
                    F.cross_entropy(m(gv_tr[idx], gr_tr[idx], sp_tr[idx], te_emb), y_tr[idx], label_smoothing=0.05).backward()
                    opt.step()
                sched.step()
                m.eval()
                with torch.no_grad():
                    va_acc = float((m(gv_va, gr_va, sp_va, te_emb).argmax(-1) == y_va).float().mean().item())
                    if va_acc >= best_va:
                        best_va, best_st = va_acc, {k: v.cpu().clone() for k, v in m.state_dict().items()}
            tr_s = time.perf_counter() - t0
            m.load_state_dict(best_st)
            m.eval()
            t1 = time.perf_counter()
            with torch.no_grad():
                va_logits = m(gv_va, gr_va, sp_va, te_emb)
                te_logits = m(gv_te, gr_te, sp_te, te_emb)
                te_preds = te_logits.argmax(-1).cpu().numpy()
            inf_s = time.perf_counter() - t1
            record(mname, te_preds, y_te_np, tr_s, inf_s, p_m)
            if uf and ur:
                fsdga_va_prob = F.softmax(va_logits, dim=-1).cpu().numpy()
                fsdga_te_prob = F.softmax(te_logits, dim=-1).cpu().numpy()
                tr_fs, inf_fs, p_fs = tr_s, inf_s, p_m

        # 7. Global Ridge (G, lambda=0.3)
        t_k0 = time.perf_counter()
        G = make_kernel(gv_np, tr_arr)
        t_g = time.perf_counter() - t_k0
        va_gr, te_gr, tr_gr, inf_gr = ridge_predict(G, y_oh, tr_arr, va_arr, te_arr, lam=0.3)
        record("Global Ridge", te_gr.argmax(-1), y_te_np, t_g + tr_gr, inf_gr, 0.0)

        # 8. Multi-view Ridge (exact Eq. 1 weights: 0.30G + 0.20M + 0.15T + 0.10H + 0.10Ch + 0.15G^2)
        t_k1 = time.perf_counter()
        M = make_kernel(gr_np.mean(1), tr_arr)
        T = make_kernel(gr_np.std(1), tr_arr)
        H = make_kernel(sp_np, tr_arr, standard=True)
        C = make_kernel(color_all, tr_arr)
        K = 0.30 * G + 0.20 * M + 0.15 * T + 0.10 * H + 0.10 * C + 0.15 * (G ** 2)
        t_mv = time.perf_counter() - t_k1 + t_g
        va_mv, te_mv, tr_mv, inf_mv = ridge_predict(K, y_oh, tr_arr, va_arr, te_arr, lam=0.3)
        record("Multi-view Ridge", te_mv.argmax(-1), y_te_np, t_mv + tr_mv, inf_mv, 0.0)

        # 9. FS-DGA + Multi-view Ridge (Fixed alpha=0.50)
        te_f50 = 0.5 * (te_mv + fsdga_te_prob)
        record("FS-DGA + Multi-view Ridge (α=0.50)", te_f50.argmax(-1), y_te_np,
               tr_fs + t_mv + tr_mv, inf_fs + inf_mv, p_fs, 0.50)

        # 10. FS-DGA + Multi-view Ridge (Val-selected alpha* maximizing val Top-1 Acc, tie-break val Macro-F1)
        best_a, best_score = 0.5, (-1.0, -1.0)
        for a in alpha_grid:
            va_u = (1.0 - a) * va_mv + a * fsdga_va_prob
            vp = va_u.argmax(-1)
            sc = (float((vp == y_va_np).mean()), float(f1_score(y_va_np, vp, average="macro", zero_division=0)))
            if sc > best_score:
                best_score, best_a = sc, a
        te_fval = (1.0 - best_a) * te_mv + best_a * fsdga_te_prob
        record("FS-DGA + Multi-view Ridge (Val-α*)", te_fval.argmax(-1), y_te_np,
               tr_fs + t_mv + tr_mv, inf_fs + inf_mv, p_fs, best_a)

    rows = []
    for m in method_order:
        st = stats[m]
        rows.append(dict(
            protocol=protocol_name, method=m, params_M=st["params"],
            top1=round(float(np.mean(st["acc"])), 2),
            top1_sd=round(float(np.std(st["acc"], ddof=1)), 2),
            macro_f1=round(float(np.mean(st["mf1"])), 2),
            macro_f1_sd=round(float(np.std(st["mf1"], ddof=1)), 2),
            fabric=round(float(np.mean(st["fab"])), 2),
            metal=round(float(np.mean(st["met"])), 2),
            train_ms=round(float(np.mean(st["tr_ms"])), 1),
            infer_ms=round(float(np.mean(st["inf_ms"])), 2),
            alphas=str(st["alphas"]) if st["alphas"] else "-",
        ))
    return rows


def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"[Exp 6 FMD] Device={device}")
    cache = torch.load(FMD_CACHE, map_location="cpu", weights_only=False)
    y_np = cache["labels"].numpy()
    num_classes = len(cache["classes"])

    t0 = time.perf_counter()
    color_all = extract_fmd_hsv_histograms(cache["classes"])
    print(f"[Exp 6 FMD] Extracted 1,000 HSV histograms in {time.perf_counter() - t0:.2f}s")

    # Exact splits matching src/run_fmd_generalization.py
    fs_splits = []
    for sd in [42, 102, 202, 302, 402]:
        rng = np.random.RandomState(sd)
        tr, va, te = [], [], []
        for c in range(num_classes):
            idxs = np.where(y_np == c)[0]
            rng.shuffle(idxs)
            tr.extend(idxs[:16].tolist())
            va.extend(idxs[16:20].tolist())
            te.extend(idxs[20:].tolist())
        fs_splits.append((tr, va, te))

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_splits = []
    for fold_idx, (trva, te) in enumerate(skf.split(np.zeros(len(y_np)), y_np)):
        rng = np.random.RandomState(42 + fold_idx)
        tr, va = [], []
        for c in range(num_classes):
            c_idx = [i for i in trva if y_np[i] == c]
            rng.shuffle(c_idx)
            va.extend(c_idx[:10])
            tr.extend(c_idx[10:])
        cv_splits.append((tr, va, te.tolist()))

    rows_a = eval_protocol(cache, color_all, fs_splits, device, "16-shot (5 seeds)")
    rows_b = eval_protocol(cache, color_all, cv_splits, device, "5-fold CV (N=1000)")
    all_rows = rows_a + rows_b

    out_csv = OUT_DIR / "exp6_fmd_complete.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)

    for proto, rr in [("Protocol A: 16-shot (5 seeds)", rows_a), ("Protocol B: 5-fold CV", rows_b)]:
        print(f"\n=== {proto} ===")
        for r in rr:
            print(f"  {r['method']:36s} | P={r['params_M']:5.3f}M | Top1={r['top1']:5.2f}±{r['top1_sd']:4.2f} | "
                  f"MacF1={r['macro_f1']:5.2f} | Fab={r['fabric']:5.2f} | Met={r['metal']:5.2f} | "
                  f"tr={r['train_ms']:6.1f}ms | inf={r['infer_ms']:5.2f}ms")


if __name__ == "__main__":
    main()
