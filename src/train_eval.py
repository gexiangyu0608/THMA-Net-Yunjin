#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Stage 2: Train & evaluate Residual THMA-Net + Baselines + Ablations on Apple Silicon MPS.

Evaluates:
  - Multi-label fine-grained recognition: Macro mAP ↑, Rare-Tail mAP ↑ (n <= 30), CF1 ↑, OF1 ↑
  - Cross-lingual evaluation: EN-mAP ↑, CN-mAP ↑
  - Leak-free Mistranslation Resistance:
      Unseen-MCR ↓ (evaluated STRICTLY on held-out hard negative slot #3 NEVER seen in training!)
      Unseen-Margin ↑ (mean sim(z_v, t_en^+) - sim(z_v, t_unseen_mis))
  - Efficiency: Trainable Params (M), Inference Latency (ms/img), Training Time (s)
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
from sklearn.metrics import average_precision_score, f1_score

from models import LinearProbeBaseline, THMANet, count_trainable_params

PROJECT_DIR = Path(__file__).resolve().parent.parent
CACHE_PATH = PROJECT_DIR / "data" / "cache" / "yunjin_bimm_siglip_cache.pt"
RESULTS_DIR = PROJECT_DIR / "results"


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)


def compute_multilabel_metrics(probs: np.ndarray, targets: np.ndarray, active_labels, threshold: float = 0.5):
    C = targets.shape[1]
    aps, rare_aps = [], []
    per_cat = {}
    for c in range(C):
        if targets[:, c].sum() > 0 and targets[:, c].sum() < len(targets):
            ap = average_precision_score(targets[:, c], probs[:, c])
            aps.append(ap)
            cat = active_labels[c]["category"]
            per_cat.setdefault(cat, []).append(ap)
            if active_labels[c]["count"] <= 30:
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


def compute_crosslingual_and_unseen_mcr(
    z_v: torch.Tensor,
    t_cn: torch.Tensor,
    t_en: torch.Tensor,
    hn_unseen: torch.Tensor,  # [C, D] strictly held-out slot #2 (never seen during training!)
    targets: torch.Tensor,
    active_labels,
):
    sim_en = z_v @ t_en.t()       # [N, C]
    sim_cn = z_v @ t_cn.t()       # [N, C]
    sim_unseen = z_v @ hn_unseen.t()  # [N, C]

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

    logits_bi = 16.0 * (gv @ F.normalize(0.5 * (t_cn + t_en), dim=-1).t()) - 1.5
    probs = torch.sigmoid(logits_bi).cpu().numpy()
    ml = compute_multilabel_metrics(probs, y.cpu().numpy(), cache["active_labels"])
    xl = compute_crosslingual_and_unseen_mcr(gv, t_cn, t_en, hn_unseen, y, cache["active_labels"])
    return {
        "name": "Zero-shot SigLIP-2",
        "trainable_params_M": 0.0,
        **ml,
        **xl,
        "train_sec": 0.0,
    }


def make_pos_weight(y_train: torch.Tensor, max_w: float = 5.0) -> torch.Tensor:
    pos = y_train.sum(dim=0).clamp(min=1.0)
    neg = (len(y_train) - pos).clamp(min=1.0)
    return torch.sqrt(neg / pos).clamp(min=1.0, max=max_w)


def train_linear_probe(cache, train_idx, val_idx, test_idx, device, epochs=60, batch_size=64, lr=3e-3, seed=42):
    set_seed(seed)
    t0 = time.time()
    D = cache["embed_dim"]
    C = cache["labels"].shape[1]
    model = LinearProbeBaseline(D, C).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    gv_tr = cache["global_vis"][train_idx].float().to(device)
    y_tr = cache["labels"][train_idx].float().to(device)
    pw = make_pos_weight(y_tr).to(device)
    gv_va = cache["global_vis"][val_idx].float().to(device)
    y_va = cache["labels"][val_idx].float().cpu().numpy()
    gv_te = cache["global_vis"][test_idx].float().to(device)
    y_te = cache["labels"][test_idx].float().cpu().numpy()

    best_map, best_state = -1.0, None
    N = len(train_idx)
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(N, device=device)
        for s in range(0, N, batch_size):
            idx = perm[s : s + batch_size]
            opt.zero_grad()
            model(gv_tr[idx], y_tr[idx], pos_weight=pw)["loss"].backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            p_va = torch.sigmoid(model(gv_va)["logits"]).cpu().numpy()
            val_map = compute_multilabel_metrics(p_va, y_va, cache["active_labels"])["mAP"]
            if val_map > best_map:
                best_map = val_map
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        p_te = torch.sigmoid(model(gv_te)["logits"]).cpu().numpy()
    ml = compute_multilabel_metrics(p_te, y_te, cache["active_labels"])
    return {
        "name": "Linear Probe (Vision-Only)",
        "trainable_params_M": round(count_trainable_params(model) / 1e6, 3),
        **ml,
        "EN_mAP": None, "CN_mAP": None,
        "Unseen_MCR_down": None, "Unseen_Margin_up": None,
        "train_sec": round(time.time() - t0, 2),
    }


def train_thma_variant(
    name: str,
    cache,
    train_idx,
    val_idx,
    test_idx,
    device,
    use_freq=True,
    use_hgat=True,
    use_cooccur=True,
    use_mhn=True,
    epochs=60,
    batch_size=64,
    lr=1.5e-3,
    seed=42,
):
    set_seed(seed)
    t0 = time.time()
    D = cache["embed_dim"]
    C = cache["labels"].shape[1]
    num_nodes = len(cache["node_ids"])
    model = THMANet(
        vis_dim=D,
        spec_dim=cache["spectral_vis"].shape[1],
        num_nodes=num_nodes,
        num_classes=C,
        bottleneck=96,
        num_heads=4,
        dropout=0.30,
        use_freq=use_freq,
        use_hgat=use_hgat,
        use_cooccur=use_cooccur,
        use_mhn=use_mhn,
    ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=3e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    gv_tr = cache["global_vis"][train_idx].float().to(device)
    gr_tr = cache["grid_vis"][train_idx].float().to(device)
    sp_tr = cache["spectral_vis"][train_idx].float().to(device)
    y_tr = cache["labels"][train_idx].float().to(device)
    pw = make_pos_weight(y_tr).to(device)

    gv_va = cache["global_vis"][val_idx].float().to(device)
    gr_va = cache["grid_vis"][val_idx].float().to(device)
    sp_va = cache["spectral_vis"][val_idx].float().to(device)
    y_va_np = cache["labels"][val_idx].float().cpu().numpy()

    gv_te = cache["global_vis"][test_idx].float().to(device)
    gr_te = cache["grid_vis"][test_idx].float().to(device)
    sp_te = cache["spectral_vis"][test_idx].float().to(device)
    y_te = cache["labels"][test_idx].float().to(device)

    node_cn = cache["node_cn_emb"].float().to(device)
    node_en = cache["node_en_emb"].float().to(device)
    term_hn = cache["term_hn_emb"].float().to(device)
    p_edges = cache["parent_edge_index"].to(device)
    c_edges = cache["cooccur_edge_index"].to(device)
    act_nodes = cache["active_node_indices"].to(device)
    act_terms = cache["active_term_indices"].to(device)

    best_score, best_state = -1e9, None
    N = len(train_idx)

    for _ in range(epochs):
        model.train()
        perm = torch.randperm(N, device=device)
        for s in range(0, N, batch_size):
            idx = perm[s : s + batch_size]
            opt.zero_grad()
            out = model(
                gv_tr[idx], gr_tr[idx], sp_tr[idx],
                node_cn, node_en, term_hn, p_edges, c_edges,
                act_nodes, act_terms, targets=y_tr[idx], pos_weight=pw,
            )
            out["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            va_out = model(gv_va, gr_va, sp_va, node_cn, node_en, term_hn, p_edges, c_edges, act_nodes, act_terms)
            p_va = torch.sigmoid(va_out["logits"]).cpu().numpy()
            val_map = compute_multilabel_metrics(p_va, y_va_np, cache["active_labels"])["mAP"]
            if val_map > best_score:
                best_score = val_map
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        t_inf0 = time.time()
        te_out = model(gv_te, gr_te, sp_te, node_cn, node_en, term_hn, p_edges, c_edges, act_nodes, act_terms)
        if device.type == "mps":
            torch.mps.synchronize()
        inf_ms = (time.time() - t_inf0) * 1000.0 / max(1, len(test_idx))

        p_te = torch.sigmoid(te_out["logits"]).cpu().numpy()
        ml = compute_multilabel_metrics(p_te, y_te.cpu().numpy(), cache["active_labels"])
        # Leak-free: evaluate Unseen-MCR on held-out slot #2 NEVER used during training!
        hn_unseen = model.encode_text_only(term_hn[act_terms, 2, :])
        xl = compute_crosslingual_and_unseen_mcr(
            te_out["z_v"], te_out["t_cn_act"], te_out["t_en_act"], hn_unseen, y_te, cache["active_labels"]
        )

    return {
        "name": name,
        "trainable_params_M": round(count_trainable_params(model) / 1e6, 3),
        **ml,
        **xl,
        "inf_ms_per_img": round(inf_ms, 3),
        "train_sec": round(time.time() - t0, 2),
    }


def plot_summary(results, out_path):
    names = [r["name"] for r in results]
    maps = [r["mAP"] for r in results]
    mcrs = [r["Unseen_MCR_down"] if r["Unseen_MCR_down"] is not None else np.nan for r in results]

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=200)
    y_pos = np.arange(len(names))

    colors = ["#8D99AE"] * (len(names) - 1) + ["#C05746"]
    axes[0].barh(y_pos, maps, color=colors, height=0.62)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(names, fontsize=9)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Multi-Label Macro mAP (%) ↑")
    axes[0].set_title("Fine-Grained Attribute Recognition (mAP ↑)")
    axes[0].set_xlim(0, max(maps) * 1.18)
    for i, v in enumerate(maps):
        axes[0].text(v + 0.8, i, f"{v:.1f}", va="center", fontsize=8.5)
    axes[0].spines[["top", "right"]].set_visible(False)

    valid_idx = [i for i, m in enumerate(mcrs) if not np.isnan(m)]
    v_names = [names[i] for i in valid_idx]
    v_mcrs = [mcrs[i] for i in valid_idx]
    v_colors = ["#8D99AE"] * (len(v_names) - 1) + ["#4A7C59"]
    vy = np.arange(len(v_names))
    axes[1].barh(vy, v_mcrs, color=v_colors, height=0.62)
    axes[1].set_yticks(vy)
    axes[1].set_yticklabels(v_names, fontsize=9)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Held-Out Unseen Mistranslation Confusion Rate (%) ↓")
    axes[1].set_title("Leak-Free Mistranslation Resistance (Unseen-MCR ↓)")
    axes[1].set_xlim(0, max(v_mcrs + [10.0]) * 1.2)
    for i, v in enumerate(v_mcrs):
        axes[1].text(v + 0.5, i, f"{v:.1f}%", va="center", fontsize=8.5)
    axes[1].spines[["top", "right"]].set_visible(False)

    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=str, default=str(CACHE_PATH))
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seeds", type=str, default="42,1024,2026", help="Comma-separated seeds for multi-run mean")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    cache = torch.load(args.cache, map_location="cpu", weights_only=False)
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    samples = cache["samples"]
    train_idx = [i for i, s in enumerate(samples) if s["split"] == "train"]
    val_idx = [i for i, s in enumerate(samples) if s["split"] == "val"]
    test_idx = [i for i, s in enumerate(samples) if s["split"] == "test"]
    print(f"[TrainEval] device={device} | train={len(train_idx)}, val={len(val_idx)}, test={len(test_idx)}, classes={cache['labels'].shape[1]}, seeds={seeds}")

    def avg_runs(run_list):
        base = dict(run_list[0])
        for k in ("mAP", "Rare_mAP", "CF1", "OF1", "EN_mAP", "CN_mAP", "Unseen_MCR_down", "Unseen_Margin_up", "train_sec"):
            vals = [r[k] for r in run_list if r.get(k) is not None]
            if vals:
                base[k] = round(float(np.mean(vals)), 4 if "Margin" in k else 2)
                if k == "mAP":
                    base["mAP_std"] = round(float(np.std(vals)), 2)
        return base

    results = []
    results.append(eval_zero_shot(cache, test_idx, device))

    lp_runs = [train_linear_probe(cache, train_idx, val_idx, test_idx, device, epochs=args.epochs, batch_size=args.batch_size, seed=sd) for sd in seeds]
    results.append(avg_runs(lp_runs))

    configs = [
        ("CoOp-Style Adapter (Base)", False, False, False, False),
        ("THMA w/o FS-DGA (No Freq)", False, True, True, True),
        ("THMA w/o TO-HGAT (No Graph)", True, False, False, True),
        ("THMA w/o Co-Occur Edges", True, True, False, True),
        ("THMA w/o MHN-Loss (No HardNeg)", True, True, True, False),
        ("THMA-Net (Full, Ours)", True, True, True, True),
    ]

    for cname, uf, uh, uc, um in configs:
        runs = [
            train_thma_variant(
                cname, cache, train_idx, val_idx, test_idx, device,
                use_freq=uf, use_hgat=uh, use_cooccur=uc, use_mhn=um,
                epochs=args.epochs, batch_size=args.batch_size, seed=sd,
            )
            for sd in seeds
        ]
        res = avg_runs(runs)
        results.append(res)
        print(
            f"  -> {cname:32s} | mAP={res['mAP']:5.2f}±{res.get('mAP_std',0):.2f} | "
            f"Rare={res['Rare_mAP']:5.2f} | CF1={res['CF1']:5.2f} | "
            f"EN_mAP={res['EN_mAP']:5.2f} | Unseen-MCR↓={res['Unseen_MCR_down']:5.2f}% | {res['train_sec']:.1f}s"
        )

    (RESULTS_DIR / "benchmark_summary.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    md_lines = [
        f"# THMA-Net Benchmark & Ablation Summary (Yunjin-BiMM, Mean over {len(seeds)} Seeds)",
        "",
        "| Model Variant | Params (M) | mAP (%) ↑ | Rare-mAP ↑ | CF1 (%) ↑ | OF1 (%) ↑ | EN mAP ↑ | CN mAP ↑ | Unseen-MCR (%) ↓ | Unseen Margin ↑ |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in results:
        fmt = lambda v: "—" if v is None else f"{v:.2f}"
        m_str = "—" if r["Unseen_Margin_up"] is None else f"{r['Unseen_Margin_up']:+.3f}"
        map_str = f"{r['mAP']:.2f}" + (f" ± {r['mAP_std']:.2f}" if "mAP_std" in r else "")
        md_lines.append(
            f"| {r['name']} | {r['trainable_params_M']:.2f} | {map_str} | {fmt(r['Rare_mAP'])} | {fmt(r['CF1'])} | "
            f"{fmt(r['OF1'])} | {fmt(r['EN_mAP'])} | {fmt(r['CN_mAP'])} | {fmt(r['Unseen_MCR_down'])} | {m_str} |"
        )
    (RESULTS_DIR / "benchmark_table.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    plot_summary(results, RESULTS_DIR / "mcr_and_map_chart.png")

    print("\n" + "\n".join(md_lines))
    print(f"\nSaved results & figure to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
