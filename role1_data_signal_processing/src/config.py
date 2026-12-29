"""All settings for Role 1 live here. Edit this file, then re-run the notebooks."""
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# ---- WHERE THE DATA IS (change if your folder moves) ----------------------------------
# Can also be set with the environment variable DS003626_ROOT.
DATA_ROOT = Path(os.environ.get(
    "DS003626_ROOT", r"D:\MTECH SRMR\Brain Signals to Speech\data\ds003626"))
DERIVATIVES = DATA_ROOT / "derivatives"

# ---- WHERE RESULTS ARE SAVED -----------------------------------------------------------
OUTPUT_DIR = Path(os.environ.get("ROLE1_OUTPUT", PROJECT_ROOT / "outputs"))
FIG_DIR = OUTPUT_DIR / "figures"
HANDOFF_DIR = OUTPUT_DIR / "handoff"

# ---- DATASET FACTS ---------------------------------------------------------------------
CLASS_NAMES = ["Up", "Down", "Right", "Left"]          # labels 0, 1, 2, 3
CONDITION_NAMES = {0: "pronounced", 1: "inner speech", 2: "visualized"}
CONDITION = 1                                           # 1 = inner speech (our task)
CHANCE = 1 / len(CLASS_NAMES)                           # 25%

# ---- CLEANING CHOICES (decide in notebook 03, agree with the team, then fix here) --------
CROP = None             # (tmin, tmax) in seconds, e.g. (0.5, 3.5); None = keep the whole epoch
EXTRA_BANDPASS = None   # (low_hz, high_hz), e.g. (1, 40); None = keep the authors' filtering
MAX_ABS_UV = None       # drop trials whose peak exceeds this many microvolts; None = keep all

# ---- SPLITS AND NOISE (agree these with Roles 2 and 4, then freeze) ----------------------
SEED = 42
TEST_FRACTION = 0.4                     # fixed test trials per class inside each person
PRACTICE_SIZES = [2, 5, 10, 15, 20, 25]  # practice trials PER CLASS (sizes that do not fit are skipped)
NOISE_SNR_DB = [20, 10, 5, 0]           # lower = noisier
