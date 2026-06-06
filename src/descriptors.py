"""Step 2 - summarise every window into a row of hand-made numbers.

Three kinds of numbers are produced (36 columns in total):
  * per axis (6 axes): mean, spread, min, max      -> tells posture/orientation
  * per sensor (2):    movement size and rhythm     -> tells how vigorous/regular
  * across sensors:    how the two sensors relate   -> tells sitting from standing

Column names start with "back_", "thigh_" or "both_" so that later we can
select the columns of one sensor only (used by the sensor-ablation study).
"""
import numpy as np

import settings as cfg

AXIS_NAMES = cfg.SENSOR_COLS
SENSORS = {"back": slice(0, 3), "thigh": slice(3, 6)}
CHUNK = 8000  # windows processed at a time, to keep memory small


def describe_chunk(W):
    """W has shape (n, window_len, 6). Returns an (n, 36) float array."""
    W = W.astype(np.float64)
    n, length, _ = W.shape
    pieces = []

    # --- per-axis statistics (stat-major order, matches `column_names`) -----
    for stat in (W.mean(axis=1), W.std(axis=1), W.min(axis=1), W.max(axis=1)):
        pieces.append(stat)
