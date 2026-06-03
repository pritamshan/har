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
