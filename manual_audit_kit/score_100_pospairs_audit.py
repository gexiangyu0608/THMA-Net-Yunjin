#!/usr/bin/env python3
"""
Score 100 stratified positive (image, attribute) pair audit CSVs from 1 or >=2 independent
human raters: reports rule weak-label precision, direct visual observability, category
breakdown, and inter-annotator Cohen's kappa.

Usage:
  python3 score_100_pospairs_audit.py pospairs100_RaterA.csv [pospairs100_RaterB.csv]
"""
import csv, sys
from collections import Counter, defaultdict
from sklearn.metrics import cohen_kappa_score

def load_csv(path):
    with open(path, encoding="utf-8-sig") as f:
        return sorted(list(csv.DictReader(f)), key=lambda r: int(r["pair_id"]))

def main():
    if len(sys.argv) < 2:
        print("Usage: python3 score_100_pospairs_audit.py pospairs100_RaterA.csv [pospairs100_RaterB.csv]")
        sys.exit(1)
    raters = [load_csv(p) for p in sys.argv[1:]]
    n = len(raters[0])
    print(f"=== 100-Positive-Pair Weak-Label Audit (N={n}, Raters={len(raters)}, 32 classes covered) ===")
    for ri, rows in enumerate(raters, 1):
        ct = Counter(r["text_support"] for r in rows)
        cv = Counter(r["visual_support"] for r in rows)
        prec = 100.0 * ct["yes"] / n
        vis_direct = 100.0 * cv["visible"] / n
        vis_any = 100.0 * (cv["visible"] + cv["partial"]) / n
        print(f"  Rater {ri}: Text-supported Precision = {ct['yes']}/{n} ({prec:.1f}%), False positives = {ct['no']}/{n}")
        print(f"           Visual: directly visible = {cv['visible']}/{n} ({vis_direct:.1f}%), "
              f"scale-dependent = {cv['partial']}/{n} ({100*cv['partial']/n:.1f}%), "
              f"archive-only = {cv['archive_only']}/{n} ({100*cv['archive_only']/n:.1f}%) | total visual evidence = {vis_any:.1f}%")

    if len(raters) >= 2:
        r1, r2 = raters[0], raters[1]
        for field, lbl in [("text_support", "Catalogue text support"), ("visual_support", "Visual observability (3-way)")]:
            y1 = [r[field] for r in r1]
            y2 = [r[field] for r in r2]
            ag = 100.0 * sum(a == b for a, b in zip(y1, y2)) / n
            try:
                kap = f"{cohen_kappa_score(y1, y2):.4f}"
            except Exception:
                kap = "N/A"
            print(f"  Agreement [{lbl:28s}]: exact={ag:.1f}%, Cohen kappa={kap}")
        # Binary visual (visible/partial vs archive_only)
        bv1 = [int(r["visual_support"] in ("visible", "partial")) for r in r1]
        bv2 = [int(r["visual_support"] in ("visible", "partial")) for r in r2]
        print(f"  Agreement [Visual evidence (binary)    ]: exact={100*sum(a==b for a,b in zip(bv1,bv2))/n:.1f}%, "
              f"Cohen kappa={cohen_kappa_score(bv1, bv2):.4f}")
        # Consensus precision & visual breakdown
        cons_yes = sum(a["text_support"] == "yes" and b["text_support"] == "yes" for a, b in zip(r1, r2))
        cons_vis = sum(a["visual_support"] == "visible" and b["visual_support"] == "visible" for a, b in zip(r1, r2))
        print(f"  Strict consensus (both raters): Precision={cons_yes}/{n} ({100*cons_yes/n:.1f}%), Direct visible={cons_vis}/{n} ({100*cons_vis/n:.1f}%)")

    # Category breakdown (Rater 1)
    by_cat = defaultdict(list)
    for r in raters[0]:
        by_cat[r["category"]].append(r)
    print("\n  Category breakdown (Rater 1):")
    for cat, rs in sorted(by_cat.items()):
        py = 100.0 * sum(r["text_support"] == "yes" for r in rs) / len(rs)
        pv = 100.0 * sum(r["visual_support"] == "visible" for r in rs) / len(rs)
        pp = 100.0 * sum(r["visual_support"] == "partial" for r in rs) / len(rs)
        print(f"    {cat:10s} (n={len(rs):2d}): Precision={py:5.1f}%, DirectVis={pv:5.1f}%, ScaleDep={pp:5.1f}%")

if __name__ == "__main__":
    main()
