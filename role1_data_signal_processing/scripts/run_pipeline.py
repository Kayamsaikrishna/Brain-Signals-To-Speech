"""Run the whole Role 1 pipeline without notebooks and write the hand-off package.
Usage:  python scripts/run_pipeline.py            (all subjects found)
        python scripts/run_pipeline.py --subjects 1 2 3"""
import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config, data_loader as dl, pipeline, splits, export

ap = argparse.ArgumentParser()
ap.add_argument("--subjects", type=int, nargs="+")
a = ap.parse_args()
subjects = a.subjects or dl.discover_subjects()
print("Data folder:", config.DATA_ROOT, "| subjects:", subjects)
data, reports = pipeline.prepare_all(subjects)
sp = splits.build_all_splits(data)
for line in splits.check_splits(data, sp):
    print("  OK", line)
files = export.export_handoff(data, sp, reports=reports)
print("Hand-off written to", config.HANDOFF_DIR)
print("\n".join("  " + f for f in files))
