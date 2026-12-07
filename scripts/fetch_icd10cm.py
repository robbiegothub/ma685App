"""Download the public CMS ICD-10-CM code descriptions (tabular order) into data/vocab/external/ (gitignored).

    python scripts/fetch_icd10cm.py                 # default: FY2026 April-1 release
    python scripts/fetch_icd10cm.py --url <zip url> # another release from the CMS page

Source page: https://www.cms.gov/medicare/coding-billing/icd-10-codes
Default file (FY2026, valid Apr 1 - Sep 30, 2026):
    https://www.cms.gov/files/zip/april-1-2026-code-descriptions-tabular-order.zip
Earlier FY2026 release (Oct 1, 2025 - Mar 31, 2026):
    https://www.cms.gov/files/zip/2026-code-descriptions-tabular-order.zip

The zip contains icd10cm_codes_<year>.txt (code, spaces, description; billable codes only). This script
extracts that file and also writes data/vocab/external/icd10cm_codes.tsv (code<TAB>description), which
ma685.normalize.vocab loads when present: it widens ICD code validation, code lookup and fuzzy search.
Curated concepts in data/vocab/diagnoses.csv always take precedence. Without the file the normalizer works
with the curated vocabulary only.

ICD-10-CM is published by CMS/CDC (NCHS) and is in the public domain. Nothing here contains patient data.
"""
from __future__ import annotations

import argparse
import io
import re
import sys
import urllib.request
import zipfile
from pathlib import Path

DEFAULT_URL = "https://www.cms.gov/files/zip/april-1-2026-code-descriptions-tabular-order.zip"
REPO = Path(__file__).resolve().parents[1]
OUT_DIR = REPO / "data" / "vocab" / "external"


def fetch(url: str = DEFAULT_URL, out_dir: Path = OUT_DIR, timeout: int = 120) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "ma685-vocab-fetch/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:   # noqa: S310 (fixed https URL)
        data = r.read()
    zf = zipfile.ZipFile(io.BytesIO(data))
    names = [n for n in zf.namelist() if re.search(r"icd10cm[_-]codes[_-]\d{4}\.txt$", n, re.I)]
    if not names:
        raise SystemExit(f"no icd10cm_codes_<year>.txt in {url}; files: {zf.namelist()[:20]}")
    name = sorted(names)[-1]
    raw_path = out_dir / Path(name).name
    raw_path.write_bytes(zf.read(name))
    n = 0
    tsv = out_dir / "icd10cm_codes.tsv"
    with open(raw_path, encoding="utf-8", errors="replace") as f, open(tsv, "w", encoding="utf-8") as g:
        for line in f:
            parts = line.rstrip("\n").split(None, 1)
            if len(parts) == 2 and re.fullmatch(r"[A-Z][0-9][0-9A-Z]{1,5}", parts[0]):
                g.write(f"{parts[0]}\t{parts[1].strip()}\n")
                n += 1
    (out_dir / "SOURCE.txt").write_text(f"{url}\n{name}\n{n} codes\n", encoding="utf-8")
    print(f"wrote {tsv} ({n} codes) from {url}")
    return tsv


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--url", default=DEFAULT_URL)
    ap.add_argument("--out", default=str(OUT_DIR))
    a = ap.parse_args(argv)
    fetch(a.url, Path(a.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
