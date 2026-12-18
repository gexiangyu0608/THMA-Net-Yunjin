# Ontology-Coupled Multi-View Spectral Kernels with THMA-Net for Multi-Label Recognition of Chinese Textile Attributes

Official research release for **The Visual Computer (TVC)**.

## Overview
This repository provides the full reproducible codebase, 300-term Nanjing Yunjin bilingual ontology, grouped evaluation splits (379 title+medium object groups across 502 AIC & CMA photographs), lawful museum record ID manifest, raw CSV/JSON results, and publication figure scripts accompanying our manuscript.

> **Data Licensing Notice:** Raw museum photographs are **not** redistributed in this repository. All 502 museum record identifiers (Art Institute of Chicago CC0 and Cleveland Museum of Art CC0) are provided in `data/museum_record_ids.csv` alongside `scripts/fetch_museum_images.py` for lawful retrieval directly from institutional open-access APIs. The external material benchmark uses the public MIT Flickr Material Database (FMD).

## Repository Structure
- `src/` — Core model implementations (`THMANet`, `FS-DGA`, `TO-HGAT`, `MHN-Loss`, `DualCoOpBaseline`, `TipAdapterBaseline`, `LinearProbeBaseline`) and offline SigLIP-2 + spectral feature caching.
- `data/ontology/` — 300-term Nanjing Yunjin bilingual ontology and 342-node / 1,078-edge heterogeneous terminology graph.
- `data/splits/grouped_splits_502.json` — Exact 5-fold stratified grouped splits for Partition A (seed 42) and Partition B (seed 2026).
- `data/museum_record_ids.csv` — 502 cleaned AIC & CMA record identifiers, titles, mediums, and CC0 attributions.
- `scripts/` — Reproducible experiment and figure scripts:
  - `run_exp_cached.py` — 12-point fusion grid, validation-selected & adaptive fusion, long-tail stratification, and 385-record completion.
  - `run_exp5_bootstrap.py` — 10,000-replicate paired object-group bootstrap (379 groups) with Holm--Bonferroni correction.
  - `run_exp4_cross_museum.py` — Bidirectional cross-museum transfer (`AIC <-> CMA`), leakage audit, and unseen-label analysis.
  - `run_exp6_fmd.py` — MIT FMD 16-shot and 5-fold CV external benchmark.
  - `run_planA_fairness_baselines_eff.py` — Cross-branch fusion fairness (`Val-alpha*`), strong baselines (`kNN`, `RBF-SVM`, `RBF-KRR`, `MLP+ASL`, `Query2Label+ASL`), and latency/storage profiling.
  - `run_exp_kernel_extensibility.py` — Cross-kernel extensibility (`MV Ridge`, `MV RBF-KRR`, `MV RBF-SVM`) and `MLP+ASL` fusion control.
  - `run_planA_fewshot.py` — Grouped few-shot learning curves (10%--100%, 5 seeds) and zero-positive-in-train analysis.
  - `run_exp_sylvester_theory.py` — Ontology-coupled multi-view spectral kernel (OC-MVSK, Theorem 1 & Corollary 1), closed-form Macro-LOO view weighting (Theorem 2), Bayes log-odds calibration proof (Proposition 1), cross-museum unseen propagation, and 10,000-rep bootstrap.
  - `draw_sylvester_fig.py` — Generates publication-grade vector figure for LOO weights, unseen propagation, and ECE calibration.
  - `draw_new_figures.py` — Regenerates publication-grade Times New Roman PDF/SVG/PNG/TIFF figures.
- `results/` — All raw experimental outputs (CSV/JSON) matching every table and figure in the manuscript, including anonymized completed human audit records (`results/human_audit/`: 3 raters × 32 active terms, 2 raters × 100 stratified positive pairs) and aggregated inter-rater statistics (`results/exp_human_audit_summary.json`).
- `manual_audit_kit/` — Human audit templates and scoring scripts for the 32 active bilingual terms (`terms32_audit_blank.csv`, `score_32_terms_audit.py`), 100 stratified positive `(image, attribute)` pairs (`pospairs100_blank.csv`, `score_100_pospairs_audit.py`), and extended full-set audit templates.

## Quickstart
```bash
pip install -r requirements.txt
# 1. Fetch open-access AIC/CMA museum images directly from institutional APIs
python3 scripts/fetch_museum_images.py
# 2. Extract frozen SigLIP-2 Base + multi-scale DWT/FFT/HSV offline feature cache
python3 src/extract_cache.py
# 3. Reproduce main, fairness, baseline, few-shot, bootstrap, cross-museum, and FMD experiments
python3 scripts/run_exp_cached.py
python3 scripts/run_exp5_bootstrap.py
python3 scripts/run_planA_fairness_baselines_eff.py
python3 scripts/run_exp_kernel_extensibility.py
python3 scripts/run_planA_fewshot.py
python3 scripts/run_exp4_cross_museum.py
python3 scripts/run_exp6_fmd.py
# 4. Regenerate vector figures
python3 scripts/draw_new_figures.py
```

## Authors & Funding
Xiangyu Ge (co-first), Yu Zhang (co-first), Yang Zhang, Shanya Jin, and Yanmei Liu (corresponding author, `lymcx@126.com`), Nanjing University of Posts and Telecommunications. Supported by the National Language Commission of China (Grant No. `YB145-157`), the Nanjing University of Posts and Telecommunications 2025 Teaching Reform Project (Grant No. `JG00925JX13`), and the National Undergraduate Innovation and Entrepreneurship Training Program (Grant No. `202610293081Z`).
