#!/usr/bin/env python3
"""
Lawful open-access fetcher for the 502 AIC & CMA CC0 museum photographs listed in
`data/museum_record_ids.csv`. Raw images are fetched directly from museum open-access
endpoints rather than redistributed in this repository.
"""
import csv, pathlib, time, urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "images"
OUT.mkdir(parents=True, exist_ok=True)

def main():
    with open(ROOT / "data" / "museum_record_ids.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    ok = skip = fail = 0
    for r in rows:
        dst = OUT / f"{r['sample_id']}.jpg"
        if dst.exists():
            skip += 1
            continue
        url = r.get("image_url", "").strip()
        if not url:
            if r["museum"] == "AIC":
                url = f"https://api.artic.edu/api/v1/artworks/{r['accession_or_id']}"
            else:
                url = f"https://openaccess-api.clevelandart.org/api/artworks/{r['accession_or_id']}"
            print(f"[info] Query museum API for {r['sample_id']}: {url}")
            continue
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Yunjin-BiMM-Academic-Research/1.0"})
            with urllib.request.urlopen(req, timeout=20) as resp:
                dst.write_bytes(resp.read())
            ok += 1
            time.sleep(0.15)
        except Exception as e:
            print(f"[warn] Failed {r['sample_id']}: {e}")
            fail += 1
    print(f"Done. downloaded={ok}, skipped={skip}, failed={fail}")

if __name__ == "__main__":
    main()
