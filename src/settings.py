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
