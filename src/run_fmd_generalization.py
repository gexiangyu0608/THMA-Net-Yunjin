#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Public Benchmark Generalization Experiment:
MIT Flickr Material Database (FMD; Liu et al., CVPR 2010; Sharan et al., IJCV 2013)
10 fine-grained surface material categories x 100 images = 1,000 images
(fabric, foliage, glass, leather, metal, paper, plastic, stone, water, wood).

Evaluates whether THMA-Net's Frequency-Spatial Decoupled Gated Adapter (FS-DGA)
generalizes beyond Nanjing Yunjin to standard fine-grained material/texture recognition
under two standard low-resource protocols:
  1. 16-shot few-shot recognition (5 random splits, 160 train / 840 test per split)
  2. 5-fold stratified cross-validation (800 train / 200 test per fold)

Runs cleanly in ~40 seconds on Apple Silicon M5 Pro MPS using frozen SigLIP-2 Base
+ 128-D multi-scale 2D-DWT/FFT + specular material features!
"""

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.model_selection import StratifiedKFold
from tqdm import tqdm
from transformers import AutoModel, AutoProcessor

from extract_cache import encode_texts, extract_spectral_weave_features
from models import count_trainable_params

PROJECT_DIR = Path(__file__).resolve().parent.parent
FMD_DIR = PROJECT_DIR / "data" / "fmd" / "image"
CACHE_PATH = PROJECT_DIR / "data" / "cache" / "fmd_siglip2_cache.pt"
MODEL_DIR = PROJECT_DIR / "models" / "siglip2-base-patch16-256"
RESULTS_DIR = PROJECT_DIR / "results"


@torch.no_grad()
def build_fmd_cache(device, batch_size: int = 32):
    if CACHE_PATH.exists():
        print(f"[FMD Cache] Loading existing {CACHE_PATH}")
        return torch.load(CACHE_PATH, map_location="cpu", weights_only=False)

    assert FMD_DIR.exists(), f"Missing FMD image directory: {FMD_DIR}"
    classes = sorted([d.name for d in FMD_DIR.iterdir() if d.is_dir()])
    cls_to_idx = {c: i for i, c in enumerate(classes)}

    entries = []
    for c in classes:
        imgs = sorted([p for p in (FMD_DIR / c).iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
        for p in imgs:
            entries.append((p, cls_to_idx[c]))

    print(f"[FMD Cache] Extracting SigLIP-2 + 2D-DWT/FFT features for {len(entries)} images ({len(classes)} classes)...")
    processor = AutoProcessor.from_pretrained(str(MODEL_DIR))
    model = AutoModel.from_pretrained(str(MODEL_DIR), dtype=torch.float32).to(device)
    model.eval()

    g_list, grid_list, sp_list, y_list = [], [], [], []
    for start in tqdm(range(0, len(entries), batch_size), desc="FMD Cache"):
        chunk = entries[start : start + batch_size]
        imgs, ys = [], []
        for p, y in chunk:
            im = Image.open(p).convert("RGB")
            imgs.append(im)
            ys.append(y)
            sp_list.append(extract_spectral_weave_features(im))

        inputs = processor(images=imgs, return_tensors="pt")
        vis_out = model.vision_model(pixel_values=inputs["pixel_values"].to(device))
        seq = vis_out.last_hidden_state.float()
        pooled = F.normalize(vis_out.pooler_output.float(), dim=-1)
        B, N, D = seq.shape
        side = int(round(math.sqrt(N)))
        grid = seq.transpose(1, 2).reshape(B, D, side, side)
        grid = F.adaptive_avg_pool2d(grid, (4, 4)).flatten(2).transpose(1, 2)

        g_list.append(pooled.cpu().to(torch.float16))
        grid_list.append(grid.cpu().to(torch.float16))
        y_list.extend(ys)

    global_t = torch.cat(g_list, dim=0)
    grid_t = torch.cat(grid_list, dim=0)
    spec_t = torch.from_numpy(np.stack(sp_list, axis=0))

    text_prompts = [f"A close-up photograph of a {c} material surface texture." for c in classes]
    text_emb = encode_texts(model, processor, text_prompts, device)

    obj = {
        "classes": classes,
        "labels": torch.tensor(y_list, dtype=torch.long),
        "global_vis": global_t,
        "grid_vis": grid_t,
        "spectral_vis": spec_t,
        "text_emb": text_emb,
    }
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(obj, CACHE_PATH)
    return obj


class FMDFreqSpatialModel(nn.Module):
    """FS-DGA (from THMA-Net) applied to single-label fine-grained material recognition."""

    def __init__(self, vis_dim=768, spec_dim=128, num_classes=10, rank=96, use_freq=True, use_region=True, dropout=0.25):
        super().__init__()
        self.use_freq = use_freq
        self.use_region = use_region
        self.token_adapter = nn.Sequential(
            nn.LayerNorm(vis_dim), nn.Dropout(dropout), nn.Linear(vis_dim, rank), nn.GELU(), nn.Dropout(dropout), nn.Linear(rank, vis_dim)
        )
        self.res_scale_s = nn.Parameter(torch.tensor(0.25))
        self.text_res = nn.Parameter(torch.zeros(num_classes, vis_dim))
        self.text_scale = nn.Parameter(torch.tensor(0.30))
        self.logit_scale = nn.Parameter(torch.tensor(math.log(18.0)))
        self.region_temp = nn.Parameter(torch.tensor(8.0))

        if use_freq:
            self.freq_encoder = nn.Sequential(
                nn.LayerNorm(spec_dim), nn.Dropout(dropout), nn.Linear(spec_dim, rank), nn.GELU(),
                nn.Dropout(dropout), nn.Linear(rank, rank), nn.LayerNorm(rank)
            )
            self.freq_cls_head = nn.Linear(rank, num_classes)
            self.freq_logit_scale = nn.Parameter(torch.tensor(0.35))

    def forward(self, global_vis, grid_vis, spectral_vis, text_emb):
        t_proto = F.normalize(text_emb + self.text_scale * self.text_res, dim=-1)
        scale = self.logit_scale.exp().clamp(max=40.0)
        if self.use_region:
            raw = torch.cat([global_vis.unsqueeze(1), grid_vis], dim=1)
            tok = F.normalize(raw + self.res_scale_s * self.token_adapter(raw), dim=-1)
            sim = torch.einsum("bkd,cd->bkc", tok, t_proto)
            w = F.softmax(sim * self.region_temp.clamp(min=2.0, max=20.0), dim=1)
            logits = scale * (w * sim).sum(dim=1)
        else:
            z = F.normalize(global_vis + self.res_scale_s * self.token_adapter(global_vis), dim=-1)
            logits = scale * (z @ t_proto.t())

        if self.use_freq:
            logits = logits + self.freq_logit_scale * self.freq_cls_head(self.freq_encoder(spectral_vis))
        return logits


def eval_splits(cache, splits_list, device, num_classes=10, epochs=60):
    gv_all = cache["global_vis"].float()
    gr_all = cache["grid_vis"].float()
    sp_raw = cache["spectral_vis"].float()
    y_all = cache["labels"]
    te_emb = cache["text_emb"].float().to(device)
    classes = cache["classes"]

    methods = [
        ("Zero-shot SigLIP-2", "zs", False, False),
        ("Linear Probe (Vision-Only)", "lp", False, False),
        ("Tip-Adapter (ECCV'22)", "tip", False, False),
        ("CoOp-Style Adapter (No Region, No Freq)", "adapt", False, False),
        ("Region-Adapter w/o FS-DGA (No Freq)", "adapt", False, True),
        ("FS-DGA (Ours: Region + 2D-DWT/FFT Freq)", "adapt", True, True),
    ]

    out = []
    for name, kind, uf, ur in methods:
        accs, fab_accs, met_accs = [], [], []
        p_m = 0.0
        for s_idx, (tr, va, te) in enumerate(splits_list):
            # Fold-leak-free spectral standardization
            sp_mean = sp_raw[tr].mean(0, keepdim=True)
            sp_std = sp_raw[tr].std(0, keepdim=True).clamp(min=1e-5)
            sp_norm = (sp_raw - sp_mean) / sp_std

            gv_tr, gr_tr, sp_tr, y_tr = gv_all[tr].to(device), gr_all[tr].to(device), sp_norm[tr].to(device), y_all[tr].to(device)
            gv_va, gr_va, sp_va, y_va = gv_all[va].to(device), gr_all[va].to(device), sp_norm[va].to(device), y_all[va].to(device)
            gv_te, gr_te, sp_te, y_te = gv_all[te].to(device), gr_all[te].to(device), sp_norm[te].to(device), y_all[te].to(device)

            if kind == "zs":
                with torch.no_grad():
                    preds = (gv_te @ te_emb.t()).argmax(-1)
            elif kind == "tip":
                with torch.no_grad():
                    aff = torch.exp(-5.5 * (1.0 - (gv_te @ gv_tr.t())))
                    y_oh = F.one_hot(y_tr, num_classes).float()
                    logits = 18.0 * (gv_te @ te_emb.t()) + 1.5 * (aff @ y_oh)
                    preds = logits.argmax(-1)
            elif kind == "lp":
                torch.manual_seed(42 + s_idx)
                head = nn.Linear(768, num_classes).to(device)
                p_m = round(count_trainable_params(head) / 1e6, 3)
                opt = torch.optim.AdamW(head.parameters(), lr=5e-3, weight_decay=1e-3)
                best_va, best_st = -1.0, None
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
                head.load_state_dict(best_st)
                with torch.no_grad():
                    preds = head(gv_te).argmax(-1)
            else:
                torch.manual_seed(42 + s_idx)
                m = FMDFreqSpatialModel(num_classes=num_classes, use_freq=uf, use_region=ur).to(device)
                p_m = round(count_trainable_params(m) / 1e6, 3)
                opt = torch.optim.AdamW(m.parameters(), lr=2e-3, weight_decay=2e-3)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
                best_va, best_st = -1.0, None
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
                m.load_state_dict(best_st)
                m.eval()
                with torch.no_grad():
                    preds = m(gv_te, gr_te, sp_te, te_emb).argmax(-1)

            acc = float((preds == y_te).float().mean().item()) * 100.0
            accs.append(acc)
            fab_idx = classes.index("fabric")
            met_idx = classes.index("metal")
            fab_accs.append(float((preds[y_te == fab_idx] == fab_idx).float().mean().item()) * 100.0)
            met_accs.append(float((preds[y_te == met_idx] == met_idx).float().mean().item()) * 100.0)

        out.append({
            "name": name,
            "params_M": p_m,
            "Top1_Acc": round(float(np.mean(accs)), 2),
            "Top1_std": round(float(np.std(accs)), 2),
            "Fabric_Acc": round(float(np.mean(fab_accs)), 2),
            "Metal_Acc": round(float(np.mean(met_accs)), 2),
        })
    return out


def run_fmd_benchmark():
    t0 = time.time()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    cache = build_fmd_cache(device)
    y_np = cache["labels"].numpy()
    num_classes = len(cache["classes"])

    # Protocol 1: 16-shot few-shot across 5 stratified random seeds (160 train / 40 val / 800 test)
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

    # Protocol 2: Standard 5-fold Stratified Cross-Validation (700 train / 100 val / 200 test)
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

    print("[FMD] Running 16-shot (5-seed) generalization benchmark...")
    res_16shot = eval_splits(cache, fs_splits, device, num_classes=num_classes)
    print("[FMD] Running 5-fold CV generalization benchmark...")
    res_5fold = eval_splits(cache, cv_splits, device, num_classes=num_classes)

    payload = {
        "dataset": "MIT Flickr Material Database (FMD)",
        "num_images": int(len(y_np)),
        "num_classes": num_classes,
        "classes": cache["classes"],
        "elapsed_sec": round(time.time() - t0, 1),
        "protocol_16shot_5seeds": res_16shot,
        "protocol_5fold_cv": res_5fold,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "fmd_generalization.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    md = [
        "# Public Benchmark Generalization: MIT Flickr Material Database (FMD, 10 Material Classes, N=1,000)",
        "",
        "## Protocol A: 16-Shot Few-Shot Generalization (5 Random Seeds, 800 Test Images/Seed)",
        "",
        "| Method | Params (M) | Top-1 Acc (%) ↑ | Fabric Acc (%) ↑ | Metal Acc (%) ↑ |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for r in res_16shot:
        md.append(f"| {r['name']} | {r['params_M']:.3f} | {r['Top1_Acc']:.2f} ± {r['Top1_std']:.2f} | {r['Fabric_Acc']:.2f} | {r['Metal_Acc']:.2f} |")
    md += [
        "",
        "## Protocol B: 5-Fold Stratified Cross-Validation (N=1,000)",
        "",
        "| Method | Params (M) | Top-1 Acc (%) ↑ | Fabric Acc (%) ↑ | Metal Acc (%) ↑ |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for r in res_5fold:
        md.append(f"| {r['name']} | {r['params_M']:.3f} | {r['Top1_Acc']:.2f} ± {r['Top1_std']:.2f} | {r['Fabric_Acc']:.2f} | {r['Metal_Acc']:.2f} |")

    (RESULTS_DIR / "fmd_generalization.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n" + "\n".join(md))


if __name__ == "__main__":
    run_fmd_benchmark()
