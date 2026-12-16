#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Full PAA-Grade Experimental Suite on Apple Silicon MPS:
  1. 5-Fold Stratified Cross-Validation across 10 models:
       - Zero-shot SigLIP-2
       - Linear Probe (Vision-Only)
       - Tip-Adapter-F (ECCV 2022)
       - CoOp-Style Adapter (IJCV 2022)
       - DualCoOp (NeurIPS 2022)
       - THMA w/o FS-DGA (No Freq)
       - THMA w/o TO-HGAT (No Graph)
       - THMA w/o Co-Occur Edges
       - THMA w/o MHN-Loss (No HardNeg)
       - THMA-Net (Full, Ours)
  2. Hyperparameter Sensitivity Analysis (lambda_mhn & bottleneck rank)
  3. 4 Publication-Grade 300-DPI Figures (PDF + PNG):
       - fig1_benchmark_ablation.pdf/.png
       - fig2_tsne_mistranslation.pdf/.png
       - fig3_sensitivity_and_categories.pdf/.png
       - fig4_qualitative_cases.pdf/.png
  4. Saves best Fold-0 THMA-Net checkpoint & test predictions for Exp 4 Translation Bridge.
"""

import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.manifold import TSNE
from sklearn.metrics import average_precision_score, f1_score

from models import (
    DualCoOpBaseline,
    LinearProbeBaseline,
    THMANet,
    TipAdapterBaseline,
    count_trainable_params,
)

PROJECT_DIR = Path(__file__).resolve().parent.parent
CACHE_PATH = PROJECT_DIR / "data" / "cache" / "yunjin_bimm_siglip_cache.pt"
ANN_PATH = PROJECT_DIR / "data" / "yunjin_bimm" / "annotations.json"
TERM_PATH = PROJECT_DIR / "data" / "terminology" / "yunjin_ml_ontology_300.json"
RESULTS_DIR = PROJECT_DIR / "results"
FIG_DIR = RESULTS_DIR / "figures"

# Clean flat Morandi academic palette
PALETTE = {
    "slate": "#7C8FA6",
    "sage": "#5A8F7B",
    "terracotta": "#C4624F",
    "ochre": "#D49B54",
    "plum": "#7E6B8F",
    "muted": "#A9B2BC",
    "dark": "#2D3142",
}


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_5fold_splits(samples, labels_np, k=5, seed=42):
    """Balanced K-fold assignment grouped by museum source + label-count stratification."""
    rng = np.random.RandomState(seed)
    folds = [[] for _ in range(k)]
    by_src = {}
    for i, s in enumerate(samples):
        by_src.setdefault(s["source"], []).append(i)
    for src, idxs in sorted(by_src.items()):
        # Sort by rarest positive label count so rare classes distribute evenly across folds
        rng.shuffle(idxs)
        idxs.sort(key=lambda idx: int(labels_np[idx].sum()), reverse=True)
        for pos, idx in enumerate(idxs):
            folds[pos % k].append(idx)
    return folds


def make_pos_weight(y_train: torch.Tensor, max_w: float = 5.0) -> torch.Tensor:
    pos = y_train.sum(dim=0).clamp(min=1.0)
    neg = (len(y_train) - pos).clamp(min=1.0)
    return torch.sqrt(neg / pos).clamp(min=1.0, max=max_w)


def compute_multilabel_metrics(probs: np.ndarray, targets: np.ndarray, active_labels, threshold: float = 0.5):
    C = targets.shape[1]
    aps, rare_aps = [], []
    per_cat = {}
    for c in range(C):
        if 0 < targets[:, c].sum() < len(targets):
            ap = average_precision_score(targets[:, c], probs[:, c])
            aps.append(ap)
            cat = active_labels[c]["category"]
            per_cat.setdefault(cat, []).append(ap)
            if active_labels[c]["count"] <= 35:
                rare_aps.append(ap)
    macro_map = float(np.mean(aps)) if aps else 0.0
    rare_map = float(np.mean(rare_aps)) if rare_aps else 0.0
    cat_map = {k: round(float(np.mean(v)) * 100.0, 2) for k, v in sorted(per_cat.items())}

    preds = (probs >= threshold).astype(np.int32)
    t_bin = (targets >= 0.5).astype(np.int32)
    cf1 = float(f1_score(t_bin, preds, average="macro", zero_division=0))
    of1 = float(f1_score(t_bin, preds, average="micro", zero_division=0))
    return {
        "mAP": round(macro_map * 100.0, 2),
        "Rare_mAP": round(rare_map * 100.0, 2),
        "CF1": round(cf1 * 100.0, 2),
        "OF1": round(of1 * 100.0, 2),
        "per_cat_mAP": cat_map,
    }


def compute_crosslingual_and_unseen_mcr(z_v, t_cn, t_en, hn_unseen, targets, active_labels):
    sim_en = z_v @ t_en.t()
    sim_cn = z_v @ t_cn.t()
    sim_unseen = z_v @ hn_unseen.t()

    y_np = targets.cpu().numpy()
    en_map = compute_multilabel_metrics(torch.sigmoid(16.0 * sim_en).cpu().numpy(), y_np, active_labels)["mAP"]
    cn_map = compute_multilabel_metrics(torch.sigmoid(16.0 * sim_cn).cpu().numpy(), y_np, active_labels)["mAP"]

    pos_mask = targets > 0.5
    if pos_mask.any():
        s_true = sim_en[pos_mask]
        s_mis = sim_unseen[pos_mask]
        unseen_mcr = float((s_mis >= s_true).float().mean().item()) * 100.0
        unseen_margin = float((s_true - s_mis).mean().item())
    else:
        unseen_mcr, unseen_margin = 0.0, 0.0

    return {
        "EN_mAP": en_map,
        "CN_mAP": cn_map,
        "Unseen_MCR_down": round(unseen_mcr, 2),
        "Unseen_Margin_up": round(unseen_margin, 4),
    }


@torch.no_grad()
def eval_zero_shot(cache, test_idx, device):
    gv = cache["global_vis"][test_idx].float().to(device)
    y = cache["labels"][test_idx].float().to(device)
    t_cn = cache["node_cn_emb"][cache["active_node_indices"]].float().to(device)
    t_en = cache["node_en_emb"][cache["active_node_indices"]].float().to(device)
    hn_unseen = cache["term_hn_emb"][cache["active_term_indices"], 2, :].float().to(device)

    logits = 16.0 * (gv @ F.normalize(0.5 * (t_cn + t_en), dim=-1).t()) - 1.5
    ml = compute_multilabel_metrics(torch.sigmoid(logits).cpu().numpy(), y.cpu().numpy(), cache["active_labels"])
    xl = compute_crosslingual_and_unseen_mcr(gv, t_cn, t_en, hn_unseen, y, cache["active_labels"])
    return {"trainable_params_M": 0.0, **ml, **xl}


def run_linear_probe(cache, train_idx, val_idx, test_idx, device, epochs=55, batch_size=64, seed=42):
    set_seed(seed)
    model = LinearProbeBaseline(cache["embed_dim"], cache["labels"].shape[1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)

    gv_tr, y_tr = cache["global_vis"][train_idx].float().to(device), cache["labels"][train_idx].float().to(device)
    pw = make_pos_weight(y_tr).to(device)
    gv_va, y_va = cache["global_vis"][val_idx].float().to(device), cache["labels"][val_idx].float().cpu().numpy()
    gv_te, y_te = cache["global_vis"][test_idx].float().to(device), cache["labels"][test_idx].float().cpu().numpy()

    best_map, best_state = -1.0, None
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(train_idx), device=device)
        for s in range(0, len(train_idx), batch_size):
            idx = perm[s : s + batch_size]
            opt.zero_grad()
            model(gv_tr[idx], y_tr[idx], pos_weight=pw)["loss"].backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vm = compute_multilabel_metrics(torch.sigmoid(model(gv_va)["logits"]).cpu().numpy(), y_va, cache["active_labels"])["mAP"]
            if vm > best_map:
                best_map, best_state = vm, {k: v.cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        p_te = torch.sigmoid(model(gv_te)["logits"]).cpu().numpy()
    ml = compute_multilabel_metrics(p_te, y_te, cache["active_labels"])
    return {"trainable_params_M": round(count_trainable_params(model) / 1e6, 3), **ml, "EN_mAP": None, "CN_mAP": None, "Unseen_MCR_down": None, "Unseen_Margin_up": None}


def run_tip_adapter(cache, train_idx, val_idx, test_idx, device, epochs=45, batch_size=64, seed=42):
    set_seed(seed)
    gv_tr, y_tr = cache["global_vis"][train_idx].float().to(device), cache["labels"][train_idx].float().to(device)
    pw = make_pos_weight(y_tr).to(device)
    gv_va, y_va = cache["global_vis"][val_idx].float().to(device), cache["labels"][val_idx].float().cpu().numpy()
    gv_te, y_te = cache["global_vis"][test_idx].float().to(device), cache["labels"][test_idx].float().to(device)
    t_en = cache["node_en_emb"][cache["active_node_indices"]].float().to(device)
    t_cn = cache["node_cn_emb"][cache["active_node_indices"]].float().to(device)
    hn_unseen = cache["term_hn_emb"][cache["active_term_indices"], 2, :].float().to(device)

    model = TipAdapterBaseline(gv_tr, y_tr).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    best_map, best_state = -1.0, None
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(train_idx), device=device)
        for s in range(0, len(train_idx), batch_size):
            idx = perm[s : s + batch_size]
            opt.zero_grad()
            model(gv_tr[idx], t_en, t_cn, y_tr[idx], pos_weight=pw)["loss"].backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vm = compute_multilabel_metrics(torch.sigmoid(model(gv_va, t_en, t_cn)["logits"]).cpu().numpy(), y_va, cache["active_labels"])["mAP"]
            if vm > best_map:
                best_map, best_state = vm, {k: v.cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        out = model(gv_te, t_en, t_cn)
        ml = compute_multilabel_metrics(torch.sigmoid(out["logits"]).cpu().numpy(), y_te.cpu().numpy(), cache["active_labels"])
        xl = compute_crosslingual_and_unseen_mcr(out["z_v"], t_cn, t_en, hn_unseen, y_te, cache["active_labels"])
    return {"trainable_params_M": round(count_trainable_params(model) / 1e6, 3), **ml, **xl}


def run_dualcoop(cache, train_idx, val_idx, test_idx, device, epochs=55, batch_size=64, seed=42):
    set_seed(seed)
    gv_tr, gr_tr, y_tr = cache["global_vis"][train_idx].float().to(device), cache["grid_vis"][train_idx].float().to(device), cache["labels"][train_idx].float().to(device)
    pw = make_pos_weight(y_tr).to(device)
    gv_va, gr_va, y_va = cache["global_vis"][val_idx].float().to(device), cache["grid_vis"][val_idx].float().to(device), cache["labels"][val_idx].float().cpu().numpy()
    gv_te, gr_te, y_te = cache["global_vis"][test_idx].float().to(device), cache["grid_vis"][test_idx].float().to(device), cache["labels"][test_idx].float().to(device)
    t_en = cache["node_en_emb"][cache["active_node_indices"]].float().to(device)
    t_cn = cache["node_cn_emb"][cache["active_node_indices"]].float().to(device)
    hn_unseen = cache["term_hn_emb"][cache["active_term_indices"], 2, :].float().to(device)

    model = DualCoOpBaseline(cache["embed_dim"], cache["labels"].shape[1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best_map, best_state = -1.0, None
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(train_idx), device=device)
        for s in range(0, len(train_idx), batch_size):
            idx = perm[s : s + batch_size]
            opt.zero_grad()
            model(gv_tr[idx], gr_tr[idx], t_en, t_cn, y_tr[idx], pos_weight=pw)["loss"].backward()
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            vm = compute_multilabel_metrics(torch.sigmoid(model(gv_va, gr_va, t_en, t_cn)["logits"]).cpu().numpy(), y_va, cache["active_labels"])["mAP"]
            if vm > best_map:
                best_map, best_state = vm, {k: v.cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        out = model(gv_te, gr_te, t_en, t_cn)
        ml = compute_multilabel_metrics(torch.sigmoid(out["logits"]).cpu().numpy(), y_te.cpu().numpy(), cache["active_labels"])
        xl = compute_crosslingual_and_unseen_mcr(out["z_v"], out["t_cn_act"], out["t_en_act"], hn_unseen, y_te, cache["active_labels"])
    return {"trainable_params_M": round(count_trainable_params(model) / 1e6, 3), **ml, **xl}


def run_thma(
    cache, train_idx, val_idx, test_idx, device,
    use_freq=True, use_hgat=True, use_cooccur=True, use_mhn=True,
    bottleneck=96, lambda_mhn=0.08, epochs=55, batch_size=64, lr=1.5e-3, seed=42,
    return_artifacts=False, allow_grad=False,
):
    set_seed(seed)
    model = THMANet(
        vis_dim=cache["embed_dim"],
        spec_dim=cache["spectral_vis"].shape[1],
        num_nodes=len(cache["node_ids"]),
        num_classes=cache["labels"].shape[1],
        bottleneck=bottleneck,
        num_heads=4,
        dropout=0.30,
        use_freq=use_freq,
        use_hgat=use_hgat,
        use_cooccur=use_cooccur,
        use_mhn=use_mhn,
    ).to(device)

    model.allow_grad = allow_grad
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=3e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    gv_tr, gr_tr, sp_tr, y_tr = (
        cache["global_vis"][train_idx].float().to(device),
        cache["grid_vis"][train_idx].float().to(device),
        cache["spectral_vis"][train_idx].float().to(device),
        cache["labels"][train_idx].float().to(device),
    )
    pw = make_pos_weight(y_tr).to(device)
    gv_va, gr_va, sp_va, y_va = (
        cache["global_vis"][val_idx].float().to(device),
        cache["grid_vis"][val_idx].float().to(device),
        cache["spectral_vis"][val_idx].float().to(device),
        cache["labels"][val_idx].float().cpu().numpy(),
    )
    gv_te, gr_te, sp_te, y_te = (
        cache["global_vis"][test_idx].float().to(device),
        cache["grid_vis"][test_idx].float().to(device),
        cache["spectral_vis"][test_idx].float().to(device),
        cache["labels"][test_idx].float().to(device),
    )

    node_cn = cache["node_cn_emb"].float().to(device)
    node_en = cache["node_en_emb"].float().to(device)
    term_hn = cache["term_hn_emb"].float().to(device)
    p_edges = cache["parent_edge_index"].to(device)
    c_edges = cache["cooccur_edge_index"].to(device)
    act_nodes = cache["active_node_indices"].to(device)
    act_terms = cache["active_term_indices"].to(device)

    best_map, best_state = -1.0, None
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(train_idx), device=device)
        for s in range(0, len(train_idx), batch_size):
            idx = perm[s : s + batch_size]
            opt.zero_grad()
            out = model(
                gv_tr[idx], gr_tr[idx], sp_tr[idx],
                node_cn, node_en, term_hn, p_edges, c_edges,
                act_nodes, act_terms, targets=y_tr[idx], pos_weight=pw, lambda_mhn=lambda_mhn,
            )
            out["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            va_out = model(gv_va, gr_va, sp_va, node_cn, node_en, term_hn, p_edges, c_edges, act_nodes, act_terms)
            vm = compute_multilabel_metrics(torch.sigmoid(va_out["logits"]).cpu().numpy(), y_va, cache["active_labels"])["mAP"]
            if vm > best_map:
                best_map, best_state = vm, {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        te_out = model(gv_te, gr_te, sp_te, node_cn, node_en, term_hn, p_edges, c_edges, act_nodes, act_terms)
        p_te = torch.sigmoid(te_out["logits"]).cpu().numpy()
        ml = compute_multilabel_metrics(p_te, y_te.cpu().numpy(), cache["active_labels"])
        hn_unseen = model.encode_text_only(term_hn[act_terms, 2, :])
        xl = compute_crosslingual_and_unseen_mcr(
            te_out["z_v"], te_out["t_cn_act"], te_out["t_en_act"], hn_unseen, y_te, cache["active_labels"]
        )
        # Also evaluate EN & CN recognition directly on their calibrated cross-modal heads
        xl["head_EN"] = compute_multilabel_metrics(torch.sigmoid(te_out["logits_en"]).cpu().numpy(), y_te.cpu().numpy(), cache["active_labels"])["mAP"]
        xl["head_CN"] = compute_multilabel_metrics(torch.sigmoid(te_out["logits_cn"]).cpu().numpy(), y_te.cpu().numpy(), cache["active_labels"])["mAP"]
        res = {"trainable_params_M": round(count_trainable_params(model) / 1e6, 3), **ml, **xl}
        if not return_artifacts:
            return res

        # Extract spatial attention weights for qualitative case study visualization
        attn_w = F.softmax(model.vis_adapter.spatial_attn(gr_te), dim=1).squeeze(-1).cpu().numpy()  # [N_te, 16]
        artifacts = {
            "z":te_out["z_v"].cpu().numpy(),
            "sym": model.encode_text_only(node_en[act_nodes]).cpu().numpy(),
            "probs": p_te,
            "attn_w": attn_w,
            "t_en_act": te_out["t_en_act"].cpu().numpy(),
            "t_cn_act": te_out["t_cn_act"].cpu().numpy(),
            "hn_unseen": hn_unseen.cpu().numpy(),
        }
        return res, artifacts


