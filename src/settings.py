"""Shared settings for the HPR project (activity recognition on the HARTH data).

Every other script imports this file, so all the "knobs" live in one place.
Set the environment variable HPR_QUICK=1 to run a tiny smoke-test version.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data_raw" / "harth"

QUICK = os.environ.get("HPR_QUICK") == "1"
WORK_DIR = ROOT / ("work_quick" if QUICK else "work")      # intermediate arrays
OUT_DIR = ROOT / ("results_quick" if QUICK else "results")  # tables and figures

# ---- the sensor columns in every HARTH csv ---------------------------------
SENSOR_COLS = ["back_x", "back_y", "back_z", "thigh_x", "thigh_y", "thigh_z"]

# ---- windowing -------------------------------------------------------------
TARGET_HZ = 50        # every subject is brought to this rate
WINDOW_LEN = 100      # 100 samples at 50 Hz = 2 seconds
HOP = 50              # slide by 1 second
MIN_PURITY = 0.8      # a window is kept only if >=80% of it is one activity

# ---- activity codes in the files -> contiguous class ids -------------------
# 1 walk, 2 run, 3 shuffle, 4/5 stairs up/down, 6 stand, 7 sit, 8 lie.
# Cycling codes (13, 14, 130, 140) are deliberately absent, so they get dropped.
CODE_TO_CLASS = {1: 0, 2: 1, 3: 2, 4: 3, 5: 3, 6: 4, 7: 5, 8: 6}
CLASS_NAMES = ["walking", "running", "shuffling", "stairs",
               "standing", "sitting", "lying"]

# ---- evaluation plan -------------------------------------------------------
SEED = 2026
N_TEST = 2 if QUICK else 4            # people kept aside, touched once at the end
N_OUTER = 3 if QUICK else 5           # grouped cross-validation folds
N_SEARCH = 2 if QUICK else 8          # random-search tries per classic model
TUNE_THIN = 6 if QUICK else 3         # tune on every Nth window (speed)

# ---- deep model ------------------------------------------------------------
N_CNN_TRIALS = 2 if QUICK else 5      # settings tried (first one is the default)
CNN_TUNE_EPOCHS = 2 if QUICK else 8
CNN_EPOCHS = 2 if QUICK else 14
CNN_PATIENCE = 3

# ---- smoke-test limits -----------------------------------------------------
QUICK_SUBJECTS = 8
QUICK_ROWS = 200_000
