#!/usr/bin/env python3
"""
Score completed human audit CSVs (1 or >=2 independent raters) and re-evaluate
all trained models on the human-verified 100-image subset.

Usage:
  python3 score_manual_audit.py audit_100_RaterA.csv [audit_100_RaterB.csv]
"""
import csv, sys
from pathlib import Path
import numpy as np
from sklearn.metrics import average_precision_score, cohen_kappa_score, f1_score

ROOT = Path(__file__).resolve().parents[3]
SUPP = ROOT / "supplement"


def parse_ids(s):
    return {int(x) for x in s.split(";") if x.strip().isdigit()}


def load_rater(path):
    rows = {}
    with open(path, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            rows[int(r["corpus_idx_502"])] = r
    return rows


def main():
    if len(sys.argv) < 2:
        print("Usage: python3 score_manual_audit.py audit_100_RaterA.csv [audit_100_RaterB.csv]")
        sys.exit(1)
    raters = [load_rater(p) for p in sys.argv[1:]]
    idxs = sorted(raters[0].keys())

    # 1. Summarize Rater 1 (and consensus if >=2 raters)
    tot_assigned = tot_vis = tot_arc = tot_err = tot_omit = 0
    for idx in idxs:
        r = raters[0][idx]
        tot_assigned += len(parse_ids(r["assigned_label_ids"]))
        tot_vis += len(parse_ids(r["visually_confirmed_ids"]))
        tot_arc += len(parse_ids(r["archive_only_ids"]))
        tot_err += len(parse_ids(r["incorrect_label_ids"]))
        tot_omit += len(parse_ids(r["omitted_visible_ids"]))

    print(f"=== Manual Audit Summary (N={len(idxs)} stratified images) ===")
    print(f"  Total catalogue-assigned labels : {tot_assigned}")
    print(f"  Visually confirmed              : {tot_vis} ({100*tot_vis/max(tot_assigned,1):.2f}%)")
    print(f"  Archive-only (valid, non-visual): {tot_arc} ({100*tot_arc/max(tot_assigned,1):.2f}%)")
    print(f"  Label error rate                : {tot_err} ({100*tot_err/max(tot_assigned,1):.2f}%)")
    print(f"  Omitted visible attributes      : {tot_omit} (omission rate vs verified visible: {100*tot_omit/max(tot_vis+tot_omit,1):.2f}%)")

    # 2. Inter-annotator agreement if >=2 raters provided
    if len(raters) >= 2:
        y1_bin, y2_bin = [], []
        s1_cat, s2_cat = [], []
        for idx in idxs:
            r1, r2 = raters[0][idx], raters[1][idx]
            for c in range(32):
                p1 = (c in parse_ids(r1["visually_confirmed_ids"]) | parse_ids(r1["archive_only_ids"]) | parse_ids(r1["omitted_visible_ids"]))
                p2 = (c in parse_ids(r2["visually_confirmed_ids"]) | parse_ids(r2["archive_only_ids"]) | parse_ids(r2["omitted_visible_ids"]))
                y1_bin.append(int(p1)); y2_bin.append(int(p2))
            for c in parse_ids(r1["assigned_label_ids"]):
                cat1 = 1 if c in parse_ids(r1["visually_confirmed_ids"]) else (2 if c in parse_ids(r1["archive_only_ids"]) else 3)
                cat2 = 1 if c in parse_ids(r2["visually_confirmed_ids"]) else (2 if c in parse_ids(r2["archive_only_ids"]) else 3)
                s1_cat.append(cat1); s2_cat.append(cat2)
        print(f"  Inter-annotator Cohen kappa (32-attr presence): {cohen_kappa_score(y1_bin, y2_bin):.4f}")
        print(f"  Inter-annotator Cohen kappa (3-way status)    : {cohen_kappa_score(s1_cat, s2_cat):.4f}")

    # 3. Build human-verified ground truth (consensus if 2 raters, else Rater 1) & re-evaluate Partition A OOF predictions
    Y_clean = np.zeros((len(idxs), 32), dtype=int)
    Y_vis_only = np.zeros((len(idxs), 32), dtype=int)
    for row_i, idx in enumerate(idxs):
        for c in range(32):
            votes_clean = sum(int(c in (parse_ids(r[idx]["visually_confirmed_ids"]) | parse_ids(r[idx]["archive_only_ids"]) | parse_ids(r[idx]["omitted_visible_ids"]))) for r in raters)
            votes_vis = sum(int(c in (parse_ids(r[idx]["visually_confirmed_ids"]) | parse_ids(r[idx]["omitted_visible_ids"]))) for r in raters)
            Y_clean[row_i, c] = int(votes_clean >= (len(raters) + 1) // 2)
            Y_vis_only[row_i, c] = int(votes_vis >= (len(raters) + 1) // 2)

    # Gather Partition A OOF scores
    oof = {m: np.zeros((502, 32)) for m in ("global_ridge", "multiview", "full", "mix_full")}
    for f in range(5):
        ker = np.load(SUPP / "recognition" / f"kernel_G{f}.npz")
        al = np.load(SUPP / "recognition" / f"all_G{f}.npz")
        v = len(ker["va"])
        te = ker["te"]
        for m in oof:
            oof[m][te] = al[m][v:]

    print("\n=== Re-Evaluation on Human-Verified 100-Image Subset (Partition A OOF) ===")
    for tag, Y_eval in [("Clean Full GT (Visible + Archive)", Y_clean), ("Visually-Visible GT Only", Y_vis_only)]:
        mask = (Y_eval.sum(0) > 0) & (Y_eval.sum(0) < len(Y_eval))
        print(f"  [{tag}, {mask.sum()} eligible labels]")
        for m in ("global_ridge", "multiview", "full", "mix_full"):
            sc = oof[m][idxs]
            ap = average_precision_score(Y_eval[:, mask], sc[:, mask], average=None).mean() * 100.0
            print(f"    {m:16s}: mAP = {ap:.2f}%")


if __name__ == "__main__":
    main()
