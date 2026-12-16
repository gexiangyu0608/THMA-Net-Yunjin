#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Stage 1 (Run ONCE on M5 Pro MPS):
Pre-extract and cache frozen Multilingual SigLIP spatial patch tokens, 2D-DWT/FFT spectral
weave descriptors, and bilingual ontology + AI mistranslation hard-negative embeddings.

Disk footprint: ~40–80 MB for 1,500 images (loads into 48GB unified memory instantaneously).
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pywt
import torch
from PIL import Image
from tqdm import tqdm
from transformers import AutoModel, AutoProcessor

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data" / "yunjin_bimm"
TERM_PATH = PROJECT_DIR / "data" / "terminology" / "yunjin_ml_ontology_300.json"
GRAPH_PATH = PROJECT_DIR / "data" / "terminology" / "ontology_graph_300.json"
CACHE_DIR = PROJECT_DIR / "data" / "cache"


def extract_spectral_weave_features(pil_img: Image.Image) -> np.ndarray:
    """
    Extract 128-D multi-scale micro-weave & metallic-sheen spectral descriptor:
      - 3-level 2D Haar + db2 Discrete Wavelet Transform (LH, HL, HH subbands: mean, std, log-energy, L1/L2 ratio, anisotropy)
      - 2D FFT radial power spectrum (16 rings) + angular orientation histogram (16 directional bins)
      - HSV/Lab chromatic & specular highlight quantile statistics (captures gold sheen & tonal shading)
    """
    img = pil_img.convert("RGB").resize((256, 256), Image.Resampling.BICUBIC)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]

    feats = []

    # 1. Multi-scale 2D-DWT (Haar & db2, 3 levels -> 2 * 3 * 3 * 4 = 72 dims)
    for wavelet in ("haar", "db2"):
        coeffs = pywt.wavedec2(gray, wavelet=wavelet, level=3)
        for detail_tuple in coeffs[1:]:  # (cH, cV, cD) at scales 3, 2, 1
            for sub in detail_tuple:
                ab = np.abs(sub)
                mean_v = float(ab.mean())
                std_v = float(ab.std())
                energy = float(np.log1p(np.mean(sub ** 2) * 1e4))
                kurt = float(np.mean((sub - sub.mean()) ** 4) / ((sub.var() + 1e-8) ** 2))
                feats.extend([mean_v, std_v, energy, min(kurt, 50.0) / 50.0])

    # 2. 2D-FFT Radial & Angular power spectrum (16 + 16 = 32 dims)
    win = np.outer(np.hanning(256), np.hanning(256))
    fft2 = np.fft.fftshift(np.fft.fft2((gray - gray.mean()) * win))
    mag = np.log1p(np.abs(fft2))
    yy, xx = np.ogrid[-128:128, -128:128]
    rr = np.sqrt(xx * xx + yy * yy)
    theta = (np.arctan2(yy, xx) + math.pi) % math.pi  # [0, pi)

    r_bins = np.linspace(2.0, 128.0, 17)
    for i in range(16):
        mask = (rr >= r_bins[i]) & (rr < r_bins[i + 1])
        feats.append(float(mag[mask].mean()) if mask.any() else 0.0)

    a_bins = np.linspace(0.0, math.pi, 17)
    mid_ring = (rr >= 8.0) & (rr <= 112.0)
    for i in range(16):
        mask = mid_ring & (theta >= a_bins[i]) & (theta < a_bins[i + 1])
        feats.append(float(mag[mask].mean()) if mask.any() else 0.0)

    # 3. Chromatic & metallic specular statistics (24 dims -> total 128 dims)
    hsv = np.asarray(img.convert("HSV"), dtype=np.float32) / 255.0
    for c in range(3):
        ch = hsv[:, :, c]
        feats.extend([
            float(ch.mean()),
            float(ch.std()),
            float(np.percentile(ch, 10)),
            float(np.percentile(ch, 50)),
            float(np.percentile(ch, 90)),
            float(np.percentile(ch, 98)),  # specular gold highlight tail
        ])
    # RGB channel moments (6 dims)
    for c in range(3):
        ch = arr[:, :, c]
        feats.extend([float(ch.mean()), float(ch.std())])

    vec = np.asarray(feats, dtype=np.float32)
    assert vec.shape == (128,), f"Unexpected spectral feature dim: {vec.shape}"
    return np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)


@torch.no_grad()
def encode_texts(model, processor, texts, device, batch_size=64):
    embs = []
    for i in range(0, len(texts), batch_size):
        chunk = texts[i : i + batch_size]
        inputs = processor(text=chunk, padding="max_length", truncation=True, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}
        out = model.get_text_features(**inputs)
        if not isinstance(out, torch.Tensor):
            out = out.pooler_output
        out = torch.nn.functional.normalize(out.float(), dim=-1)
        embs.append(out.cpu())
    return torch.cat(embs, dim=0)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", type=str, default=str(PROJECT_DIR / "models" / "siglip2-base-patch16-256"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--grid-pool", type=int, default=4, help="Pool patch tokens into GxG spatial grid (default 4x4=16)")
    parser.add_argument("--limit", type=int, default=0, help="Optional limit for quick smoke test")
    args = parser.parse_args()

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"[Cache] Using device={device}, backbone={args.model_id}")

    t0 = time.time()
    processor = AutoProcessor.from_pretrained(args.model_id)
    model = AutoModel.from_pretrained(args.model_id, dtype=torch.float32).to(device)
    model.eval()

    # 1. Load annotations & extract image spatial + spectral features
    ann = json.loads((DATA_DIR / "annotations.json").read_text(encoding="utf-8"))
    samples = ann["samples"][: args.limit] if args.limit > 0 else ann["samples"]
    print(f"[Cache] Extracting vision + spectral features for {len(samples)} images...")

    global_feats, grid_feats, spectral_feats = [], [], []
    valid_samples = []

    for start in tqdm(range(0, len(samples), args.batch_size), desc="Vision+Spectral"):
        batch_meta = samples[start : start + args.batch_size]
        imgs = []
        keep = []
        for s in batch_meta:
            try:
                im = Image.open(s["image_path"]).convert("RGB")
                imgs.append(im)
                keep.append(s)
            except Exception:
                continue
        if not imgs:
            continue

        # Spectral descriptors (CPU numpy/pywt, super fast)
        for im in imgs:
            spectral_feats.append(extract_spectral_weave_features(im))

        # Vision backbone (MPS)
        inputs = processor(images=imgs, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(device)
        vis_out = model.vision_model(pixel_values=pixel_values)
        seq = vis_out.last_hidden_state.float()  # [B, N_patches, D]
        pooled = vis_out.pooler_output.float() if getattr(vis_out, "pooler_output", None) is not None else seq.mean(dim=1)
        pooled = torch.nn.functional.normalize(pooled, dim=-1)

        # Reshape spatial tokens [B, H, W, D] -> AdaptiveAvgPool2d(G, G) -> [B, G*G, D]
        B, N, D = seq.shape
        side = int(round(math.sqrt(N)))
        if side * side == N:
            grid = seq.transpose(1, 2).reshape(B, D, side, side)
        else:
            # Drop CLS token if present
            side = int(round(math.sqrt(N - 1)))
            grid = seq[:, 1:, :].transpose(1, 2).reshape(B, D, side, side)
        grid = torch.nn.functional.adaptive_avg_pool2d(grid, (args.grid_pool, args.grid_pool))
        grid = grid.flatten(2).transpose(1, 2)  # [B, G*G, D]

        global_feats.append(pooled.cpu().to(torch.float16))
        grid_feats.append(grid.cpu().to(torch.float16))
        valid_samples.extend(keep)

    global_tensor = torch.cat(global_feats, dim=0)
    grid_tensor = torch.cat(grid_feats, dim=0)
    spectral_tensor = torch.from_numpy(np.stack(spectral_feats, axis=0))
    # Standardize spectral features using train split only
    train_mask = np.array([s["split"] == "train" for s in valid_samples], dtype=bool)
    if train_mask.sum() > 1:
        sp_mean = spectral_tensor[train_mask].mean(dim=0, keepdim=True)
        sp_std = spectral_tensor[train_mask].std(dim=0, keepdim=True).clamp(min=1e-5)
    else:
        sp_mean = spectral_tensor.mean(dim=0, keepdim=True)
        sp_std = spectral_tensor.std(dim=0, keepdim=True).clamp(min=1e-5)
    spectral_norm = (spectral_tensor - sp_mean) / sp_std

    # 2. Encode all 342 ontology graph nodes (CN & EN) + 300*3 hard-negative mistranslations
    terms_list = json.loads(TERM_PATH.read_text(encoding="utf-8"))["terms"]
    graph = json.loads(GRAPH_PATH.read_text(encoding="utf-8"))
    nodes = graph["nodes"]
    id_to_term = {t["id"]: t for t in terms_list}

    print(f"[Cache] Encoding {len(nodes)} ontology nodes (CN & EN) and {len(terms_list)*3} AI mistranslation hard negatives...")
    node_cn_texts, node_en_texts = [], []
    for n in nodes:
        nid = n["id"]
        if nid in id_to_term:
            t = id_to_term[nid]
            node_cn_texts.append(f"南京云锦织物特征：{t['termCn']}。{t['shortDefinitionCn']}")
            node_en_texts.append(f"Chinese Nanjing Yunjin silk brocade attribute: {t['termEn']}. {t['definitionEn'][:140]}")
        else:
            node_cn_texts.append(f"南京云锦非遗类别：{n['nameCn']}")
            node_en_texts.append(f"Nanjing Yunjin intangible heritage category: {n['nameEn']}")

    node_cn_emb = encode_texts(model, processor, node_cn_texts, device)
    node_en_emb = encode_texts(model, processor, node_en_texts, device)

    # Encode hard negatives for every term in ontology order
    term_ids_ordered = [t["id"] for t in terms_list]
    hn_texts_flat = []
    hn_counts = []
    for t in terms_list:
        hns = t["hardNegativesEn"][:3]
        while len(hns) < 3:
            hns.append(hns[0])
        for h in hns:
            hn_texts_flat.append(f"Textile attribute: {h}")
        hn_counts.append(3)
    hn_emb_flat = encode_texts(model, processor, hn_texts_flat, device)
    hn_emb = hn_emb_flat.view(len(terms_list), 3, -1)  # [300, 3, D]

    # Build multi-label target matrix for active labels
    active_labels = ann["active_labels"]
    active_ids = [a["id"] for a in active_labels]
    active_idx_map = {tid: i for i, tid in enumerate(active_ids)}
    y_mat = torch.zeros((len(valid_samples), len(active_ids)), dtype=torch.float32)
    for row_i, s in enumerate(valid_samples):
        for tid in s["active_term_ids"]:
            if tid in active_idx_map:
                y_mat[row_i, active_idx_map[tid]] = 1.0

    # Map graph node indices
    node_id_to_idx = {n["id"]: i for i, n in enumerate(nodes)}
    parent_edges, cooccur_edges = [], []
    for e in graph["edges"]:
        u, v = node_id_to_idx[e["source"]], node_id_to_idx[e["target"]]
        if e["relation"] == "parent_of":
            parent_edges.append([u, v])
            parent_edges.append([v, u])  # bidirectional hierarchical message passing
        else:
            cooccur_edges.append([u, v])
            cooccur_edges.append([v, u])

    active_node_indices = [node_id_to_idx[tid] for tid in active_ids]
    active_term_indices = [term_ids_ordered.index(tid) for tid in active_ids]

    cache_obj = {
        "model_id": args.model_id,
        "embed_dim": int(global_tensor.shape[-1]),
        "samples": [
            {
                "sample_id": s["sample_id"],
                "split": s["split"],
                "source": s["source"],
                "title": s["title"],
                "active_term_ids": s["active_term_ids"],
                "all_term_ids": s["term_ids"],
            }
            for s in valid_samples
        ],
        "global_vis": global_tensor,         # [N, D] fp16
        "grid_vis": grid_tensor,             # [N, G*G, D] fp16
        "spectral_vis": spectral_norm.to(torch.float32),  # [N, 128]
        "labels": y_mat,                     # [N, C_active]
        "active_labels": active_labels,
        "active_node_indices": torch.tensor(active_node_indices, dtype=torch.long),
        "active_term_indices": torch.tensor(active_term_indices, dtype=torch.long),
        "node_ids": [n["id"] for n in nodes],
        "node_cn_emb": node_cn_emb.to(torch.float32),
        "node_en_emb": node_en_emb.to(torch.float32),
        "term_ids_ordered": term_ids_ordered,
        "term_hn_emb": hn_emb.to(torch.float32),  # [300, 3, D]
        "parent_edge_index": torch.tensor(parent_edges, dtype=torch.long).t().contiguous(),
        "cooccur_edge_index": torch.tensor(cooccur_edges, dtype=torch.long).t().contiguous(),
    }

    out_path = CACHE_DIR / "yunjin_bimm_siglip_cache.pt"
    torch.save(cache_obj, out_path)
    mb = out_path.stat().st_size / (1024 * 1024)
    print(f"\n[Cache] Done in {time.time()-t0:.1f}s -> {out_path} ({mb:.1f} MB)")
    print(f"  Images={len(valid_samples)}, ActiveLabels={len(active_ids)}, EmbedDim={cache_obj['embed_dim']}")


if __name__ == "__main__":
    main()
