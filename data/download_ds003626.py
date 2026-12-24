"""Download selected files of OpenNeuro dataset ds003626 (Inner Speech). No account needed.

Install once:   pip install boto3
Run:            python download_ds003626.py
Step 1: run as it is (LIST_ONLY = True) to see how big each folder is.
Step 2: set LIST_ONLY = False and run again to download. Re-running skips finished files.
"""
import os
import boto3
from botocore import UNSIGNED
from botocore.config import Config

BUCKET, PREFIX = "openneuro.org", "ds003626/"
OUT_DIR = "ds003626"

# ---------- settings you can change ----------
LIST_ONLY = False                 # True = only show sizes, False = download
SUBJECTS = ["sub-01"]            # for example ["sub-01", "sub-02"]; use [] for all subjects
SKIP_EXTENSIONS = (".bdf",)      # raw recordings are the biggest files; use () to keep them
# ---------------------------------------------

s3 = boto3.client("s3", config=Config(signature_version=UNSIGNED))


def list_files():
    files = []
    pages = s3.get_paginator("list_objects_v2").paginate(Bucket=BUCKET, Prefix=PREFIX)
    for page in pages:
        files += [(o["Key"], o["Size"]) for o in page.get("Contents", [])]
    return files


def wanted(key):
    rel = key[len(PREFIX):]
    if rel.lower().endswith(SKIP_EXTENSIONS):
        return False
    if not SUBJECTS:
        return True
    parts = rel.split("/")
    # keep top-level files (README, json, tsv) and any path containing a chosen subject
    return len(parts) == 1 or any(p in SUBJECTS for p in parts)


files = list_files()
print(f"Whole dataset: {len(files)} files, {sum(s for _, s in files) / 1e9:.1f} GB")

sizes = {}
for key, size in files:
    top = key[len(PREFIX):].split("/")[0]
    sizes[top] = sizes.get(top, 0) + size
for top, size in sorted(sizes.items(), key=lambda x: -x[1])[:15]:
    print(f"  {top:<25}{size / 1e9:8.2f} GB")

chosen = [(k, s) for k, s in files if wanted(k)]
print(f"Selected: {len(chosen)} files, {sum(s for _, s in chosen) / 1e9:.2f} GB")

if LIST_ONLY:
    print("Set LIST_ONLY = False and run again to download.")
    raise SystemExit

for i, (key, size) in enumerate(chosen, 1):
    dest = os.path.join(OUT_DIR, key[len(PREFIX):])
    if os.path.exists(dest) and os.path.getsize(dest) == size:
        continue
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    s3.download_file(BUCKET, key, dest)
    print(f"[{i}/{len(chosen)}] {key[len(PREFIX):]}")
print("Done. Files are in the folder:", OUT_DIR)
