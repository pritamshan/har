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


def average_down(values, codes, factor):
    """Block-average `factor` neighbouring rows; keep the first row's code."""
    if factor == 1:
        return values, codes
    usable = (len(values) // factor) * factor
    blocks = values[:usable].reshape(-1, factor, values.shape[1])
    return blocks.mean(axis=1).astype(np.float32), codes[:usable].reshape(-1, factor)[:, 0]


def codes_to_classes(codes):
    """Map raw activity codes to class ids; anything not in the plan -> -1."""
    lookup = np.full(256, -1, dtype=np.int64)
    for code, cls in cfg.CODE_TO_CLASS.items():
        lookup[code] = cls
    safe = np.clip(codes, 0, 255)
    return np.where(codes == safe, lookup[safe], -1)


def cut_windows(values, classes):
    """Return (windows, class_of_each_window) for one person's recording."""
    starts = np.arange(0, len(values) - cfg.WINDOW_LEN + 1, cfg.HOP)
    if len(starts) == 0:
        return np.empty((0, cfg.WINDOW_LEN, 6), np.float32), np.empty(0, np.int64)
    ends = starts + cfg.WINDOW_LEN

    # how many rows of each class sit inside each window (running totals trick)
    tally = np.zeros((len(starts), N_CLASSES), dtype=np.int64)
    for k in range(N_CLASSES):
        running = np.concatenate([[0], np.cumsum(classes == k)])
        tally[:, k] = running[ends] - running[starts]

    winner = tally.argmax(axis=1)
    purity = tally.max(axis=1) / cfg.WINDOW_LEN
    keep = purity >= cfg.MIN_PURITY

    view = sliding_window_view(values, cfg.WINDOW_LEN, axis=0)  # (rows, 6, len)
    chosen = view[starts[keep]].transpose(0, 2, 1)               # (n, len, 6)
    return np.ascontiguousarray(chosen, dtype=np.float32), winner[keep]
