#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Plan A Item 4 Deliverable: 100-Image + 300-Term Double-Blind Manual Audit Package Builder.

Creates a self-contained offline audit toolkit in `paper/revised/manual_audit_kit/` for
human domain experts (Foreign Languages School & Textile Heritage reviewers) to audit:
  1. 100 stratified randomly sampled museum photographs (preserving AIC/CMA ratio and
     Head/Medium/Tail attribute coverage, zero duplicate title+medium groups).
  2. All 300 core Nanjing Yunjin bilingual glossary terms (highlighting the 32 active labels).
  3. An offline interactive HTML workbench (`audit_workbench.html`) where Rater A and Rater B
     can view each photograph side-by-side with its catalogue title/medium/assigned labels,
     mark each label as (Visually Confirmed / Archive-Only / Incorrect), add omitted visible
     attributes, flag near-duplicates, and export `rater_A.csv` / `rater_B.csv`.
  4. An automated post-audit analysis script (`score_manual_audit.py`) that computes:
     - Label error rate, omission rate, and visually-visible vs archive-only breakdown;
     - Inter-annotator agreement (Cohen's kappa & percentage agreement) for >=2 raters;
     - Re-evaluation of all trained models (Global Ridge, Multi-view Ridge, THMA-Net,
       Fused Val-alpha*) strictly on the human-verified ground-truth subset.

NOTE: This script NEVER generates AI-simulated annotations. All judgment columns are left
blank for authentic human expert completion.
"""

import base64
import csv
import io
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
SUPP = ROOT / "supplement"
KIT_DIR = ROOT / "paper" / "revised" / "manual_audit_kit"
KIT_DIR.mkdir(parents=True, exist_ok=True)


def build_kit(n_sample=100, seed=2026):
    keep = json.load(open(SUPP / "keep.json"))
    ann = json.load(open(ROOT / "data/yunjin_bimm/annotations.json"))["samples"]
    ont_path = ROOT / "data/terminology/yunjin_ml_ontology_300.json"
    ont_raw = json.load(open(ont_path)) if ont_path.exists() else None
    import torch
    base = torch.load(ROOT / "data/cache/yunjin_bimm_siglip_cache.pt", map_location="cpu", weights_only=False)
    active_labels = base["active_labels"]
    Y = base["labels"][keep].numpy().astype(int)
    items = [ann[i] for i in keep]

    # Compute label rarity so stratified sampling covers rare tail attributes as well as AIC/CMA ratio
    counts = Y.sum(0)
    tail_cols = [c for c in range(32) if counts[c] <= 12]

    rng = np.random.default_rng(seed)
    aic_idx = [i for i, x in enumerate(items) if x["source"] == "AIC"]
    cma_idx = [i for i, x in enumerate(items) if x["source"] == "CMA"]
    # Target proportional museum split: ~63 AIC + ~37 CMA = 100
    n_aic = int(round(n_sample * len(aic_idx) / len(items)))
    n_cma = n_sample - n_aic

    def pick_stratified(pool, target_n):
        # Prioritize unique title+medium groups and include tail-attribute specimens proportionally
        seen_g = set()
        tail_pool, other_pool = [], []
        for idx in pool:
            g = re.sub(r"\W+", " ", (items[idx]["title"] + " " + items[idx]["medium"]).casefold()).strip()
            if g in seen_g:
                continue
            seen_g.add(g)
            if Y[idx, tail_cols].sum() > 0:
                tail_pool.append(idx)
            else:
                other_pool.append(idx)
        rng.shuffle(tail_pool)
        rng.shuffle(other_pool)
        n_tail = min(len(tail_pool), max(1, int(round(target_n * 0.35))))
        chosen = tail_pool[:n_tail] + other_pool[: target_n - n_tail]
        return sorted(chosen)

    sampled = sorted(pick_stratified(aic_idx, n_aic) + pick_stratified(cma_idx, n_cma))
    assert len(sampled) == n_sample

    # Save audit manifest CSV (blank human columns)
    manifest_rows = []
    html_records = []
    for audit_id, loc_idx in enumerate(sampled, 1):
        it = items[loc_idx]
        sid = it["sample_id"]
        pos_cols = [c for c in range(32) if Y[loc_idx, c] == 1]
        pos_names = [active_labels[c]["termEn"] for c in pos_cols]
        pos_cn = [active_labels[c].get("termCn", "") for c in pos_cols]

        img_path = ROOT / "data/yunjin_bimm/images" / f"{sid}.jpg"
        with Image.open(img_path) as im:
            im = im.convert("RGB")
            im.thumbnail((420, 420))
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=82)
            b64 = base64.b64encode(buf.getvalue()).decode("ascii")

        row = dict(
            audit_id=audit_id,
            corpus_idx_502=loc_idx,
            sample_id=sid,
            museum=it["source"],
            title=it["title"],
            medium=it["medium"],
            assigned_label_ids=";".join(str(c) for c in pos_cols),
            assigned_labels_en=" | ".join(pos_names),
            assigned_labels_cn=" | ".join(pos_cn),
            visually_confirmed_ids="",
            archive_only_ids="",
            incorrect_label_ids="",
            omitted_visible_ids="",
            mapping_error_flag="",
            near_duplicate_of="",
            notes="",
        )
        manifest_rows.append(row)
        html_records.append(dict(
            audit_id=audit_id, corpus_idx=loc_idx, sample_id=sid, museum=it["source"],
            title=it["title"], medium=it["medium"],
            assigned=[dict(id=c, en=active_labels[c]["termEn"], cn=active_labels[c].get("termCn", "")) for c in pos_cols],
            img_b64=b64,
        ))

    with open(KIT_DIR / "image_audit_100_blank.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(manifest_rows[0].keys()))
        w.writeheader()
        w.writerows(manifest_rows)

    # Save 300-term glossary audit sheet (blank expert review columns)
    active_en_set = {a["termEn"] for a in active_labels}
    term_rows = []
    if ont_raw is not None:
        terms = ont_raw.get("terms", ont_raw if isinstance(ont_raw, list) else [])
        for idx, t in enumerate(terms, 1):
            en = t.get("termEn", t.get("en", ""))
            cn = t.get("termCn", t.get("cn", ""))
            cat = t.get("category", "")
            hns = t.get("hardNegatives", t.get("mistranslations", []))
            term_rows.append(dict(
                term_id=idx,
                is_active_32="Yes" if en in active_en_set else "No",
                category=cat,
                term_cn=cn,
                pinyin=t.get("pinyin", ""),
                canonical_en=en,
                distractors=" | ".join(hns) if isinstance(hns, list) else str(hns),
                expert_translation_accurate="",
                expert_suggested_en="",
                expert_distractor_plausible="",
                expert_notes="",
            ))
    if term_rows:
        with open(KIT_DIR / "terminology_audit_300_blank.csv", "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(term_rows[0].keys()))
            w.writeheader()
            w.writerows(term_rows)

    # Generate self-contained offline HTML workbench (zero internet required; works in any browser)
    all_labels_json = json.dumps([dict(id=c, en=active_labels[c]["termEn"], cn=active_labels[c].get("termCn", "")) for c in range(32)], ensure_ascii=False)
    recs_json = json.dumps(html_records, ensure_ascii=False)

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>Yunjin-BiMM 100-Image Manual Audit Workbench (Double-Blind)</title>
<style>
  body {{ font-family: -apple-system, "PingFang SC", "Helvetica Neue", Arial, sans-serif; margin: 0; background: #f5f7f9; color: #1c242b; }}
  header {{ background: #264863; color: #fff; padding: 14px 24px; display: flex; justify-content: space-between; align-items: center; position: sticky; top: 0; z-index: 10; }}
  .btn {{ background: #2e8285; color: #fff; border: none; padding: 8px 14px; border-radius: 6px; cursor: pointer; font-weight: 600; margin-left: 8px; }}
  .btn.sec {{ background: #4a6275; }}
  .wrap {{ max-width: 1180px; margin: 18px auto; padding: 0 18px; display: grid; grid-template-columns: 440px 1fr; gap: 20px; }}
  .card {{ background: #fff; border-radius: 10px; box-shadow: 0 1px 4px rgba(0,0,0,.08); padding: 18px; }}
  img {{ width: 100%; max-height: 440px; object-fit: contain; border-radius: 6px; background: #edf1f4; }}
  .meta {{ font-size: 13px; color: #4a5560; margin-top: 10px; line-height: 1.5; }}
  .lbl-row {{ display: flex; justify-content: space-between; align-items: center; padding: 8px 10px; border-bottom: 1px solid #eceff2; }}
  .lbl-row label {{ margin-left: 10px; font-size: 13px; cursor: pointer; }}
  .omit-grid {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 5px; max-height: 220px; overflow-y: auto; border: 1px solid #e1e6ea; padding: 8px; border-radius: 6px; font-size: 12px; }}
  .nav {{ display: flex; justify-content: space-between; align-items: center; margin-top: 14px; }}
  input[type=text] {{ width: 100%; padding: 6px 8px; border: 1px solid #cfd8e0; border-radius: 5px; box-sizing: border-box; }}
</style>
</head>
<body>
<header>
  <div><strong>Yunjin-BiMM 人工质检工作台（100张分层抽样）</strong> <span id="prog" style="margin-left:14px;font-size:13px;opacity:.9"></span></div>
  <div>
    审核人代号：<input id="rater" value="RaterA" style="width:90px;padding:4px 6px;border-radius:4px;border:none;">
    <button class="btn" onclick="exportCSV()">导出审核结果 CSV</button>
  </div>
</header>
<div class="wrap">
  <div class="card">
    <img id="photo" src="" alt="specimen">
    <div class="meta" id="meta"></div>
    <div class="nav">
      <button class="btn sec" onclick="go(-1)">← 上一张</button>
      <span id="idxLabel"></span>
      <button class="btn" onclick="go(1)">下一张 →</button>
    </div>
  </div>
  <div class="card">
    <h3 style="margin-top:0">1. 目录已分配标签核查（逐项单选）</h3>
    <div id="assignedBox"></div>
    <h3 style="margin-top:16px">2. 图像明显可见但目录遗漏的属性（可多选）</h3>
    <div class="omit-grid" id="omitBox"></div>
    <h3 style="margin-top:16px">3. 映射异常 / 疑似重复 / 备注</h3>
    <div style="display:flex;gap:12px;margin-bottom:8px;font-size:13px;">
      <label><input type="checkbox" id="mapErr" onchange="saveCurrent()"> 存在规则映射错误</label>
      <label>疑似重复编号：<input type="text" id="dupOf" style="width:140px" onchange="saveCurrent()" placeholder="如 aic_12345"></label>
    </div>
    <input type="text" id="notes" onchange="saveCurrent()" placeholder="可选备注（如近景/全身拍摄导致微观组织不可见）">
  </div>
</div>
<script>
const ALL_LABELS = {all_labels_json};
const RECORDS = {recs_json};
let cur = 0;
let state = JSON.parse(localStorage.getItem("yunjin_audit_v1") || "{{}}");

function getRecState(aid) {{
  if (!state[aid]) state[aid] = {{ status: {{}}, omitted: [], mapErr: false, dupOf: "", notes: "" }};
  return state[aid];
}}
function saveStore() {{ localStorage.setItem("yunjin_audit_v1", JSON.stringify(state)); updateProg(); }}
function updateProg() {{
  let done = 0;
  for (const r of RECORDS) {{
    const st = state[r.audit_id];
    if (st && r.assigned.every(a => st.status[a.id])) done++;
  }}
  document.getElementById("prog").textContent = `已完成: ${{done}} / ${{RECORDS.length}}`;
}}
function render() {{
  const r = RECORDS[cur];
  const st = getRecState(r.audit_id);
  document.getElementById("photo").src = "data:image/jpeg;base64," + r.img_b64;
  document.getElementById("meta").innerHTML =
    `<b>#${{r.audit_id}}</b> | <code>${{r.sample_id}}</code> (${{r.museum}})<br><b>Title:</b> ${{r.title}}<br><b>Medium:</b> ${{r.medium}}`;
  document.getElementById("idxLabel").textContent = `${{cur + 1}} / ${{RECORDS.length}}`;

  const ab = document.getElementById("assignedBox");
  ab.innerHTML = "";
  for (const a of r.assigned) {{
    const val = st.status[a.id] || "";
    const row = document.createElement("div");
    row.className = "lbl-row";
    row.innerHTML = `<span><b>${{a.en}}</b> <small style="color:#666">${{a.cn}}</small></span>
      <span>
        <label><input type="radio" name="l_${{a.id}}" value="visible" ${{val==="visible"?"checked":""}}> 视觉可见</label>
        <label><input type="radio" name="l_${{a.id}}" value="archive" ${{val==="archive"?"checked":""}}> 仅文献可知</label>
        <label><input type="radio" name="l_${{a.id}}" value="error" ${{val==="error"?"checked":""}}> 标注错误</label>
      </span>`;
    row.querySelectorAll("input").forEach(inp => inp.onchange = () => {{ st.status[a.id] = inp.value; saveStore(); }});
    ab.appendChild(row);
  }}

  const assignedSet = new Set(r.assigned.map(a => a.id));
  const ob = document.getElementById("omitBox");
  ob.innerHTML = "";
  for (const l of ALL_LABELS) {{
    if (assignedSet.has(l.id)) continue;
    const chk = st.omitted.includes(l.id);
    const lab = document.createElement("label");
    lab.innerHTML = `<input type="checkbox" ${{chk?"checked":""}}> ${{l.en}} (${{l.cn}})`;
    lab.querySelector("input").onchange = (e) => {{
      if (e.target.checked) {{ if (!st.omitted.includes(l.id)) st.omitted.push(l.id); }}
      else {{ st.omitted = st.omitted.filter(x => x !== l.id); }}
      saveStore();
    }};
    ob.appendChild(lab);
  }}
  document.getElementById("mapErr").checked = !!st.mapErr;
  document.getElementById("dupOf").value = st.dupOf || "";
  document.getElementById("notes").value = st.notes || "";
  updateProg();
}}
function saveCurrent() {{
  const st = getRecState(RECORDS[cur].audit_id);
  st.mapErr = document.getElementById("mapErr").checked;
  st.dupOf = document.getElementById("dupOf").value.trim();
  st.notes = document.getElementById("notes").value.trim();
  saveStore();
}}
function go(delta) {{ cur = Math.max(0, Math.min(RECORDS.length - 1, cur + delta)); render(); }}
function exportCSV() {{
  const rater = (document.getElementById("rater").value || "Rater").replace(/\\W+/g, "");
  const cols = ["audit_id","corpus_idx_502","sample_id","museum","assigned_label_ids","visually_confirmed_ids","archive_only_ids","incorrect_label_ids","omitted_visible_ids","mapping_error_flag","near_duplicate_of","notes"];
  const lines = [cols.join(",")];
  for (const r of RECORDS) {{
    const st = getRecState(r.audit_id);
    const vis = [], arc = [], err = [];
    for (const a of r.assigned) {{
      if (st.status[a.id] === "visible") vis.push(a.id);
      else if (st.status[a.id] === "archive") arc.push(a.id);
      else if (st.status[a.id] === "error") err.push(a.id);
    }}
    const vals = [
      r.audit_id, r.corpus_idx, r.sample_id, r.museum,
      r.assigned.map(a=>a.id).join(";"),
      vis.join(";"), arc.join(";"), err.join(";"), st.omitted.join(";"),
      st.mapErr ? "1" : "0", st.dupOf, st.notes
    ].map(v => `"${{String(v).replace(/"/g, '""')}}"`);
    lines.push(vals.join(","));
  }}
  const blob = new Blob(["\\ufeff" + lines.join("\\n")], {{type: "text/csv;charset=utf-8;"}});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `audit_100_${{rater}}.csv`;
  a.click();
}}
render();
</script>
</body>
</html>"""
    (KIT_DIR / "audit_workbench.html").write_text(html, encoding="utf-8")

    # Write automated post-audit scoring & re-evaluation script
    scorer = '''#!/usr/bin/env python3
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

    print("\\n=== Re-Evaluation on Human-Verified 100-Image Subset (Partition A OOF) ===")
    for tag, Y_eval in [("Clean Full GT (Visible + Archive)", Y_clean), ("Visually-Visible GT Only", Y_vis_only)]:
        mask = (Y_eval.sum(0) > 0) & (Y_eval.sum(0) < len(Y_eval))
        print(f"  [{tag}, {mask.sum()} eligible labels]")
        for m in ("global_ridge", "multiview", "full", "mix_full"):
            sc = oof[m][idxs]
            ap = average_precision_score(Y_eval[:, mask], sc[:, mask], average=None).mean() * 100.0
            print(f"    {m:16s}: mAP = {ap:.2f}%")


if __name__ == "__main__":
    main()
'''
    (KIT_DIR / "score_manual_audit.py").write_text(scorer, encoding="utf-8")

    readme = """# Yunjin-BiMM 人工质量审核包使用说明（100 张分层抽样图 + 300 核心术语）

本目录为**纯离线、双盲人工审核工具包**，供外语学院双语专业人员及纺织文化遗产指导教师独立审核，绝不使用大模型代替专家评定。

## 审核流程（3 步完成，单人预计 1–1.5 小时）

1. **打开图文审核工作台**：
   - 双击打开 `audit_workbench.html`（支持 Chrome/Safari/Edge，无需联网，进度自动保存在本地浏览器）。
   - 在右上角输入审核人代号（例如 `RaterA`、`RaterB`）。
   - 对 100 张分层抽样藏品图（按 AIC 63 张 / CMA 37 张比例抽样，且覆盖长尾罕见属性、零重复藏品组）：
     - **已分配标签**：逐项选择「视觉可见」「仅文献可知」「标注错误」；
     - **遗漏属性**：勾选图像中明显可见但目录未提及的属性；
     - **异常标记**：若发现规则误映射或疑似重复图片，勾选并填写备注。
   - 全部完成后点击右上角 **「导出审核结果 CSV」**（得到 `audit_100_RaterA.csv` 和 `audit_100_RaterB.csv`）。
2. **核心双语术语表审核**：
   - 用 Excel 打开 `terminology_audit_300_blank.csv`（已标出 32 个分类激活属性 `is_active_32=Yes`），填写后 4 列专家审核意见。
3. **一键统计一致性与模型重评**：
   - 把导出的两份 CSV 放回本目录，在终端运行：
     ```bash
     python3 score_manual_audit.py audit_100_RaterA.csv audit_100_RaterB.csv
     ```
   - 脚本将自动输出：标签错误率、遗漏率、视觉可见 vs. 文献属性占比、双人标注一致性（Cohen's kappa），以及各模型在人工审核干净子集上的重评 mAP。
"""
    (KIT_DIR / "README_AUDIT_CN.md").write_text(readme, encoding="utf-8")
    print(f"Built manual audit kit in {KIT_DIR}:")
    print(f"  - audit_workbench.html ({len(sampled)} embedded images: {n_aic} AIC + {n_cma} CMA)")
    print(f"  - image_audit_100_blank.csv ({len(manifest_rows)} rows)")
    print(f"  - terminology_audit_300_blank.csv ({len(term_rows)} rows)")
    print(f"  - score_manual_audit.py + README_AUDIT_CN.md")


if __name__ == "__main__":
    build_kit()
