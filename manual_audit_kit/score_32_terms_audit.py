#!/usr/bin/env python3
"""
Compute verified human expert statistics and inter-annotator agreement (Cohen's kappa)
for the 32 core bilingual textile terms from 1 or >=2 independent rater CSV exports.

Usage:
  python3 score_32_terms_audit.py terms32_RaterA.csv [terms32_RaterB.csv]
"""
import csv, sys
from collections import Counter
from sklearn.metrics import cohen_kappa_score

def load_csv(path):
    with open(path, encoding="utf-8-sig") as f:
        return sorted(list(csv.DictReader(f)), key=lambda r: int(r["idx"]))

def main():
    if len(sys.argv) < 2:
        print("Usage: python3 score_32_terms_audit.py terms32_RaterA.csv [terms32_RaterB.csv]")
        sys.exit(1)
    raters = [load_csv(p) for p in sys.argv[1:]]
    n = len(raters[0])
    print(f"=== 32-Term Bilingual Expert Audit Summary (N={n}, Raters={len(raters)}) ===")
    for ri, rows in enumerate(raters, 1):
        c_tr = Counter(r["trans_rating"] for r in rows)
        c_di = Counter(r["distractor_valid"] for r in rows)
        c_vi = Counter(r["visual_scope"] for r in rows)
        acc = c_tr["accurate"] + c_tr["minor"]
        print(f"  Rater {ri}: Translation accurate={c_tr['accurate']}/{n}, minor={c_tr['minor']}/{n} "
              f"(acceptable={acc}/{n} = {100*acc/n:.1f}%), revise={c_tr['revise']}/{n}")
        print(f"           Distractors valid={c_di['valid']}/{n} ({100*c_di['valid']/n:.1f}%), ambiguous={c_di['ambiguous']}/{n}")
        print(f"           Visual scope: visible={c_vi['visible']}, scale_dep={c_vi['scale_dep']}, archive_only={c_vi['archive_only']}")

    if len(raters) >= 2:
        r1, r2 = raters[0], raters[1]
        for field, label in [("trans_rating", "Translation rating"), ("distractor_valid", "Distractor validity"), ("visual_scope", "Visual scope")]:
            y1 = [r[field] for r in r1]
            y2 = [r[field] for r in r2]
            agree = sum(a == b for a, b in zip(y1, y2)) / n * 100.0
            try:
                kap = cohen_kappa_score(y1, y2)
                kap_s = f"{kap:.4f}"
            except Exception:
                kap_s = "N/A (constant)"
            print(f"  Agreement [{label:20s}]: exact={agree:.1f}%, Cohen kappa={kap_s}")
        # Binary acceptable (accurate or minor vs revise)
        b1 = [int(r["trans_rating"] in ("accurate", "minor")) for r in r1]
        b2 = [int(r["trans_rating"] in ("accurate", "minor")) for r in r2]
        both_ok = sum(a == 1 and b == 1 for a, b in zip(b1, b2))
        print(f"  Consensus acceptable translations (both raters): {both_ok}/{n} ({100*both_ok/n:.1f}%)")

if __name__ == "__main__":
    main()
