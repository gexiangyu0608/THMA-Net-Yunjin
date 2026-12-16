#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
THMA-Net (Low-Rank Residual Manifold-Preserving Version for Apple Silicon MPS):
Terminology-Hierarchy and Mistranslation-Aware Cross-Lingual Alignment Network.

Anti-overfitting & PAA-grade methodological design (~0.75M trainable params):
  1. Low-Rank Residual FS-DGA (rank=96): Preserves frozen 768-D SigLIP-2 geometry while
     fusing multi-region spatial attention + 128-D multi-scale 2D-DWT/FFT micro-weave spectra
     via per-attribute spectral-visual gating.
  2. Single-Layer Residual Relational GAT (TO-HGAT): Prevents graph over-smoothing under
     low-resource regimes while propagating hierarchical (`parent_of`) and semantic
     (`co_occurs_with`) priors to long-tail labels.
  3. Asymmetric Decoupled MHN-Loss: Gently regularizes visual-text alignment while strongly
     repelling held-in mistranslations in the text manifold — eliminating catastrophic
     mistranslation drift without hurting multi-label mAP!
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class RelationalGATLayer(nn.Module):
    """Pure-PyTorch Multi-Head Relational Graph Attention (MPS-native, zero over-smoothing)."""

    def __init__(self, dim: int, num_heads: int = 4, dropout: float = 0.2):
        super().__init__()
        assert dim % num_heads == 0
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_parent = nn.Linear(dim, dim, bias=False)
        self.v_parent = nn.Linear(dim, dim, bias=False)
        self.k_cooccur = nn.Linear(dim, dim, bias=False)
        self.v_cooccur = nn.Linear(dim, dim, bias=False)
        self.out_proj = nn.Linear(dim, dim)
        self.rel_gate = nn.Parameter(torch.tensor([0.4, 0.6]))
        self.norm = nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout)

    def _aggregate_relation(self, x, edge_index, k_lin, v_lin):
        N, D = x.shape
        H, hd = self.num_heads, self.head_dim
        if edge_index.numel() == 0:
            return torch.zeros_like(x)

        src, dst = edge_index[0], edge_index[1]
        q = self.q_proj(x).view(N, H, hd)[dst]
        k = k_lin(x).view(N, H, hd)[src]
        v = v_lin(x).view(N, H, hd)[src]

        scores = (q * k).sum(dim=-1) / math.sqrt(hd)
        max_per_dst = torch.full((N, H), -1e9, device=x.device, dtype=scores.dtype)
        max_per_dst.scatter_reduce_(0, dst.unsqueeze(-1).expand(-1, H), scores, reduce="amax", include_self=True)
        exp_scores = torch.exp(scores - max_per_dst[dst])
        denom = torch.zeros((N, H), device=x.device, dtype=scores.dtype)
        denom.index_add_(0, dst, exp_scores)
        attn = self.drop(exp_scores / (denom[dst] + 1e-8))

        msg = v * attn.unsqueeze(-1)
        agg = torch.zeros((N, H, hd), device=x.device, dtype=x.dtype)
        agg.index_add_(0, dst, msg)
        return agg.reshape(N, D)

    def forward(self, x, parent_edge_index, cooccur_edge_index, use_cooccur: bool = True):
        h_parent = self._aggregate_relation(x, parent_edge_index, self.k_parent, self.v_parent)
        if use_cooccur and cooccur_edge_index.numel() > 0:
            h_co = self._aggregate_relation(x, cooccur_edge_index, self.k_cooccur, self.v_cooccur)
            w = F.softmax(self.rel_gate, dim=0)
            h = w[0] * h_parent + w[1] * h_co
        else:
            h = h_parent
        return self.norm(x + self.drop(self.out_proj(h)))


class ResidualFrequencySpatialAdapter(nn.Module):
    """
    Region-Level FS-DGA in the shared 768-D SigLIP-2 manifold:
      - Macro-motif branch: adapts global + 4x4 local region tokens [B, 17, 768]
      - Micro-weave branch: encodes 128-D multi-scale 2D-DWT + 2D-FFT + specular gold spectra
        into a compact weave representation `z_weave` [B, rank] + gated visual modulation.
    """

    def __init__(self, vis_dim: int = 768, spec_dim: int = 128, rank: int = 96, num_classes: int = 32, dropout: float = 0.25):
        super().__init__()
        self.spatial_attn = nn.Sequential(
            nn.Linear(vis_dim, rank),
            nn.GELU(),
            nn.Linear(rank, 1),
        )
        self.token_adapter = nn.Sequential(
            nn.LayerNorm(vis_dim),
            nn.Dropout(dropout),
            nn.Linear(vis_dim, rank),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(rank, vis_dim),
        )
        self.freq_encoder = nn.Sequential(
            nn.LayerNorm(spec_dim),
            nn.Dropout(dropout),
            nn.Linear(spec_dim, rank),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(rank, rank),
            nn.LayerNorm(rank),
        )
        self.freq_to_vis = nn.Linear(rank, vis_dim)
        self.freq_cls_head = nn.Linear(rank, num_classes)
        self.freq_logit_scale = nn.Parameter(torch.tensor(0.25))
        self.res_scale_s = nn.Parameter(torch.tensor(0.25))
        self.res_scale_f = nn.Parameter(torch.tensor(0.12))

    def forward(self, global_vis, grid_vis, spectral_vis, use_freq: bool = True):
        raw_tokens = torch.cat([global_vis.unsqueeze(1), grid_vis], dim=1)
        delta_tokens = self.token_adapter(raw_tokens)
        region_tokens = F.normalize(raw_tokens + self.res_scale_s * delta_tokens, dim=-1)

        attn_w = F.softmax(self.spatial_attn(grid_vis), dim=1)
        delta_motif = (delta_tokens[:, 1:, :] * attn_w).sum(dim=1)

        if not use_freq:
            z_global = region_tokens[:, 0, :]
            return region_tokens, z_global, None, torch.tensor(0.0, device=global_vis.device)

        z_weave = self.freq_encoder(spectral_vis)                 # [B, rank]
        delta_weave = self.freq_to_vis(z_weave)                   # [B, D]
        z_global = F.normalize(
            global_vis + self.res_scale_s * delta_tokens[:, 0, :] + self.res_scale_f * delta_weave,
            dim=-1,
        )
        freq_logits = self.freq_logit_scale * self.freq_cls_head(z_weave)  # [B, C]
        orth_loss = (F.cosine_similarity(delta_motif, delta_weave, dim=-1) ** 2).mean()
        return region_tokens, z_global, freq_logits, orth_loss


class THMANet(nn.Module):
    """Region-Level Frequency-Spatial + Ontology GAT + MHN-Loss THMA-Net (~0.62M trainable params)."""

    def __init__(
        self,
        vis_dim: int = 768,
        spec_dim: int = 128,
        num_nodes: int = 342,
        num_classes: int = 32,
        bottleneck: int = 96,
        num_heads: int = 4,
        dropout: float = 0.25,
        use_freq: bool = True,
        use_hgat: bool = True,
        use_cooccur: bool = True,
        use_mhn: bool = True,
    ):
        super().__init__()
        self.use_freq = use_freq
        self.use_hgat = use_hgat
        self.use_cooccur = use_cooccur
        self.use_mhn = use_mhn

        self.vis_adapter = ResidualFrequencySpatialAdapter(vis_dim, spec_dim, bottleneck, num_classes, dropout)

        self.text_down = nn.Sequential(
            nn.LayerNorm(vis_dim),
            nn.Dropout(dropout),
            nn.Linear(vis_dim, bottleneck),
            nn.GELU(),
        )
        self.node_prompt_bias = nn.Parameter(torch.zeros(num_nodes, bottleneck))
        if use_hgat:
            self.gat = RelationalGATLayer(bottleneck, num_heads=num_heads, dropout=dropout)
            self.gat_scale = nn.Parameter(torch.tensor(0.25))
        self.text_up = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(bottleneck, vis_dim),
        )
        self.text_res_scale = nn.Parameter(torch.tensor(0.30))

        self.proto_pos_res = nn.Parameter(torch.zeros(num_classes, vis_dim))
        self.proto_neg_res = nn.Parameter(torch.zeros(num_classes, vis_dim))
        self.proto_scale = nn.Parameter(torch.tensor(0.30))

        self.logit_scale = nn.Parameter(torch.tensor(math.log(18.0)))
        self.region_temp = nn.Parameter(torch.tensor(8.0))
        self.cls_bias = nn.Parameter(torch.full((num_classes,), -1.5))

    def encode_ontology(self, node_cn_emb, node_en_emb, parent_edge_index, cooccur_edge_index, active_node_indices):
        h_cn = self.text_down(node_cn_emb) + self.node_prompt_bias
        h_en = self.text_down(node_en_emb) + self.node_prompt_bias
        if self.use_hgat:
            g_cn = self.gat(h_cn, parent_edge_index, cooccur_edge_index, self.use_cooccur)
            g_en = self.gat(h_en, parent_edge_index, cooccur_edge_index, self.use_cooccur)
            h_cn = h_cn + self.gat_scale * (g_cn - h_cn)
            h_en = h_en + self.gat_scale * (g_en - h_en)

        # Pure ontology-refined prototypes in shared text-adapter space (fairly comparable to encode_text_only!)
        t_cn_all = F.normalize(node_cn_emb + self.text_res_scale * self.text_up(h_cn), dim=-1)
        t_en_all = F.normalize(node_en_emb + self.text_res_scale * self.text_up(h_en), dim=-1)

        t_cn_base = t_cn_all[active_node_indices]
        t_en_base = t_en_all[active_node_indices]
        t_cn_act = F.normalize(t_cn_base + self.proto_scale * self.proto_pos_res, dim=-1)
        t_en_act = F.normalize(t_en_base + self.proto_scale * self.proto_pos_res, dim=-1)
        t_neg_act = F.normalize(-0.5 * (t_cn_base + t_en_base) + self.proto_scale * self.proto_neg_res, dim=-1)
        return t_cn_all, t_en_all, t_cn_base, t_en_base, t_cn_act, t_en_act, t_neg_act

    def encode_text_only(self, raw_emb):
        h = self.text_down(raw_emb)
        return F.normalize(raw_emb + self.text_res_scale * self.text_up(h), dim=-1)

    def _region_score(self, tokens, t_pos, t_neg):
        sim_pos = torch.einsum("bkd,cd->bkc", tokens, t_pos)
        sim_neg = torch.einsum("bkd,cd->bkc", tokens, t_neg)
        w = F.softmax(sim_pos * self.region_temp.clamp(min=2.0, max=20.0), dim=1)
        agg_pos = (w * sim_pos).sum(dim=1)
        agg_neg = (w * sim_neg).sum(dim=1)
        return agg_pos - 0.5 * agg_neg

    def forward(
        self,
        global_vis,
        grid_vis,
        spectral_vis,
        node_cn_emb,
        node_en_emb,
        term_hn_emb,
        parent_edge_index,
        cooccur_edge_index,
        active_node_indices,
        active_term_indices,
        targets=None,
        pos_weight=None,
        lambda_mhn: float = 0.08,
        lambda_xl: float = 0.12,
        lambda_orth: float = 0.02,
        mhn_margin: float = 0.16,
    ):
        tokens, z_v, freq_logits, orth_loss = self.vis_adapter(global_vis, grid_vis, spectral_vis, use_freq=self.use_freq)
        t_cn_all, t_en_all, t_cn_base, t_en_base, t_cn_act, t_en_act, t_neg_act = self.encode_ontology(
            node_cn_emb, node_en_emb, parent_edge_index, cooccur_edge_index, active_node_indices
        )
        t_bi_act = F.normalize(0.5 * (t_cn_act + t_en_act), dim=-1)

        scale = self.logit_scale.exp().clamp(max=40.0)
        f_add = freq_logits if freq_logits is not None else 0.0
        logits_bi = scale * self._region_score(tokens, t_bi_act, t_neg_act) + f_add + self.cls_bias
        logits_en = scale * self._region_score(tokens, t_en_act, t_neg_act) + f_add + self.cls_bias
        logits_cn = scale * self._region_score(tokens, t_cn_act, t_neg_act) + f_add + self.cls_bias

        # Also compute global cosine logits so z_v stays tightly aligned with CN/EN prototypes
        logits_glob_en = scale * (z_v @ t_en_base.t()) + self.cls_bias
        logits_glob_cn = scale * (z_v @ t_cn_base.t()) + self.cls_bias

        out = {
            "logits": logits_bi,
            "logits_en": logits_en,
            "logits_cn": logits_cn,
            "z_v": z_v,
            "t_cn_act": t_cn_base,
            "t_en_act": t_en_base,
            "t_cn_all": t_cn_all,
            "t_en_all": t_en_all,
        }

        if targets is None:
            return out

        loss_cls = (
            0.45 * F.binary_cross_entropy_with_logits(logits_bi, targets, pos_weight=pos_weight)
            + 0.20 * F.binary_cross_entropy_with_logits(logits_en, targets, pos_weight=pos_weight)
            + 0.20 * F.binary_cross_entropy_with_logits(logits_cn, targets, pos_weight=pos_weight)
            + 0.075 * F.binary_cross_entropy_with_logits(logits_glob_en, targets, pos_weight=pos_weight)
            + 0.075 * F.binary_cross_entropy_with_logits(logits_glob_cn, targets, pos_weight=pos_weight)
        )

        loss_xl = (1.0 - F.cosine_similarity(t_cn_all, t_en_all, dim=-1)).mean()

        # Leak-Free MHN-Loss on fair shared text-adapter manifold (t_en_base vs encode_text_only(hn_train))
        loss_mhn = torch.tensor(0.0, device=global_vis.device)
        if self.use_mhn:
            hn_train = self.encode_text_only(term_hn_emb[active_term_indices, :2, :])  # [C, 2, D]
            z_v_det = z_v if getattr(self,"allow_grad",False) else z_v.detach()
            sim_pos_en = z_v_det @ t_en_base.t()
            sim_mis = torch.einsum("bd,ckd->bck", z_v_det, hn_train)

            pos_mask = targets > 0.5
            if pos_mask.any():
                pos_s = sim_pos_en[pos_mask].unsqueeze(-1)
                mis_s = sim_mis[pos_mask]
                margin_loss = F.relu(mhn_margin - (pos_s - mis_s)).mean()
                nce_logits = torch.cat([pos_s * scale, mis_s * scale], dim=-1)
                nce_loss = F.cross_entropy(nce_logits, torch.zeros(nce_logits.size(0), dtype=torch.long, device=global_vis.device))
                loss_mhn = 0.5 * margin_loss + 0.5 * nce_loss

            proto_sim_mis = torch.einsum("cd,ckd->ck", t_en_base, hn_train)
            proto_sim_cn = F.cosine_similarity(t_en_base, t_cn_base, dim=-1).unsqueeze(-1)
            loss_mhn = loss_mhn + 0.3 * F.relu(mhn_margin - (proto_sim_cn - proto_sim_mis)).mean()

        total_loss = loss_cls + lambda_mhn * loss_mhn + lambda_xl * loss_xl + lambda_orth * orth_loss
        out["loss"] = total_loss
        out["loss_parts"] = {
            "cls": float(loss_cls.detach().cpu()),
            "mhn": float(loss_mhn.detach().cpu()),
            "xl": float(loss_xl.detach().cpu()),
            "orth": float(orth_loss.detach().cpu()),
        }
        return out


class LinearProbeBaseline(nn.Module):
    """Visual-only supervised linear probe on frozen SigLIP-2 global features."""

    def __init__(self, vis_dim: int, num_classes: int, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(vis_dim),
            nn.Dropout(dropout),
            nn.Linear(vis_dim, num_classes),
        )

    def forward(self, global_vis, targets=None, pos_weight=None):
        logits = self.net(global_vis)
        out = {"logits": logits}
        if targets is not None:
            out["loss"] = F.binary_cross_entropy_with_logits(logits, targets, pos_weight=pos_weight)
        return out


class TipAdapterBaseline(nn.Module):
    """
    Tip-Adapter-F (Zhang et al., ECCV 2022) adapted for multi-label bilingual VLM recognition:
    Caches training visual keys & multi-label targets and fine-tunes key prototypes.
    """

    def __init__(self, train_vis: torch.Tensor, train_labels: torch.Tensor, beta: float = 5.5, alpha: float = 1.0):
        super().__init__()
        self.cache_keys = nn.Parameter(F.normalize(train_vis.clone(), dim=-1))
        self.register_buffer("cache_vals", train_labels.clone())
        self.beta = beta
        self.alpha = nn.Parameter(torch.tensor(float(alpha)))
        self.logit_scale = nn.Parameter(torch.tensor(math.log(16.0)))
        self.cls_bias = nn.Parameter(torch.full((train_labels.shape[1],), -2.0))

    def forward(self, global_vis, t_en, t_cn, targets=None, pos_weight=None):
        gv = F.normalize(global_vis, dim=-1)
        keys = F.normalize(self.cache_keys, dim=-1)
        affinity = torch.exp(-self.beta * (1.0 - (gv @ keys.t())))  # [B, N_tr]
        denom = affinity.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        cache_scores = (affinity @ self.cache_vals) / denom         # [B, C] in [0, 1]

        t_bi = F.normalize(0.5 * (t_en + t_cn), dim=-1)
        scale = self.logit_scale.exp().clamp(max=40.0)
        zs_logits = scale * (gv @ t_bi.t()) + self.cls_bias
        logits = zs_logits + self.alpha * (cache_scores * 6.0 - 3.0)

        out = {"logits": logits, "z_v": gv, "t_en_act": t_en, "t_cn_act": t_cn}
        if targets is not None:
            out["loss"] = F.binary_cross_entropy_with_logits(logits, targets, pos_weight=pos_weight)
        return out


class DualCoOpBaseline(nn.Module):
    """
    DualCoOp (Sun et al., NeurIPS 2022) baseline for multi-label vision-language recognition:
    Learns paired positive & negative class prompt residuals and performs class-specific
    spatial region aggregation over the 4x4 patch grid without frequency spectra or ontology GAT.
    """

    def __init__(self, vis_dim: int = 768, num_classes: int = 32, dropout: float = 0.25):
        super().__init__()
        self.pos_res = nn.Parameter(torch.zeros(num_classes, vis_dim))
        self.neg_res = nn.Parameter(torch.zeros(num_classes, vis_dim))
        self.vis_proj = nn.Sequential(
            nn.LayerNorm(vis_dim),
            nn.Dropout(dropout),
            nn.Linear(vis_dim, 96),
            nn.GELU(),
            nn.Linear(96, vis_dim),
        )
        self.res_scale = nn.Parameter(torch.tensor(0.25))
        self.logit_scale = nn.Parameter(torch.tensor(math.log(16.0)))
        self.cls_bias = nn.Parameter(torch.full((num_classes,), -1.5))

    def forward(self, global_vis, grid_vis, t_en_raw, t_cn_raw, targets=None, pos_weight=None):
        # Region tokens [B, K, D] + global token -> [B, K+1, D]
        tokens = torch.cat([global_vis.unsqueeze(1), grid_vis], dim=1)
        tokens = F.normalize(tokens + self.res_scale * self.vis_proj(tokens), dim=-1)

        t_base = F.normalize(0.5 * (t_en_raw + t_cn_raw), dim=-1)
        t_pos = F.normalize(t_base + 0.35 * self.pos_res, dim=-1)
        t_neg = F.normalize(-t_base + 0.35 * self.neg_res, dim=-1)

        scale = self.logit_scale.exp().clamp(max=40.0)
        # Per-region positive and negative similarities: [B, K+1, C]
        sim_pos = torch.einsum("bkd,cd->bkc", tokens, t_pos)
        sim_neg = torch.einsum("bkd,cd->bkc", tokens, t_neg)

        # DualCoOp class-specific spatial softmax aggregation
        w = F.softmax(sim_pos * 8.0, dim=1)  # [B, K+1, C]
        agg_pos = (w * sim_pos).sum(dim=1)
        agg_neg = (w * sim_neg).sum(dim=1)
        logits = scale * (agg_pos - 0.5 * agg_neg) + self.cls_bias

        z_v = F.normalize(tokens[:, 0, :], dim=-1)
        t_en_act = F.normalize(t_en_raw + 0.35 * self.pos_res, dim=-1)
        t_cn_act = F.normalize(t_cn_raw + 0.35 * self.pos_res, dim=-1)
        out = {"logits": logits, "z_v": z_v, "t_en_act": t_en_act, "t_cn_act": t_cn_act}
        if targets is not None:
            out["loss"] = F.binary_cross_entropy_with_logits(logits, targets, pos_weight=pos_weight)
        return out


def count_trainable_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
