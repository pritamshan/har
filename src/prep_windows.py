"""Step 1 - turn the raw HARTH csv files into fixed-length windows.

What happens, per person:
  1. read the csv and measure that person's real sampling rate;
  2. average neighbouring rows down to 50 Hz when the file is 100 Hz;
  3. convert activity codes to class ids (cycling/unknown become -1);
  4. cut 2-second windows that slide by 1 second;
  5. keep a window only if one activity fills at least 80% of it.
"""
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

import settings as cfg

N_CLASSES = len(cfg.CLASS_NAMES)


def measure_native_hz(table):
    """Estimate the recording rate from the gaps between the first timestamps."""
    stamps = pd.to_datetime(table["timestamp"].iloc[:20000])
    gap_ms = stamps.diff().dt.total_seconds().median() * 1000.0
    return 1000.0 / gap_ms
