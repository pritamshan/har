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


def main():
    files = sorted(cfg.RAW_DIR.glob("S*.csv"))
    if not files:
        raise SystemExit(f"No csv files found in {cfg.RAW_DIR}")
    if cfg.QUICK:
        files = files[:cfg.QUICK_SUBJECTS]

    all_windows, all_classes, all_people, report = [], [], [], []
    dtypes = {c: np.float32 for c in cfg.SENSOR_COLS}

    for path in files:
        person = int(path.stem[1:])
        table = pd.read_csv(path, dtype=dtypes)
        if cfg.QUICK:
            table = table.iloc[:cfg.QUICK_ROWS]

        native_hz = measure_native_hz(table)
        factor = max(1, int(round(native_hz / cfg.TARGET_HZ)))

        values = table[cfg.SENSOR_COLS].to_numpy(np.float32)
        codes = table["label"].fillna(-1).to_numpy().astype(np.int64)
        values, codes = average_down(values, codes, factor)
        classes = codes_to_classes(codes)

        # rows with missing sensor values would poison the statistics: blank them
        bad_rows = ~np.isfinite(values).all(axis=1)
        classes[bad_rows] = -1
        values = np.nan_to_num(values)

        windows, win_classes = cut_windows(values, classes)
        all_windows.append(windows)
        all_classes.append(win_classes)
        all_people.append(np.full(len(win_classes), person, dtype=np.int64))
        report.append({"person": person, "native_hz": round(native_hz, 1),
                       "averaged_by": factor, "rows_read": len(table),
                       "windows_kept": len(win_classes)})
        print(f"S{person:03d}: {native_hz:6.1f} Hz  x{factor}  "
              f"{len(win_classes):6d} windows", flush=True)

    X = np.concatenate(all_windows)
    y = np.concatenate(all_classes)
    who = np.concatenate(all_people)

    cfg.WORK_DIR.mkdir(parents=True, exist_ok=True)
    cfg.OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(cfg.WORK_DIR / "windows.npz", X=X, y=y, person=who)
    pd.DataFrame(report).to_csv(cfg.OUT_DIR / "sampling_rates.csv", index=False)

    print("\nTotal windows:", X.shape, "| people:", len(np.unique(who)))
    counts = np.bincount(y, minlength=N_CLASSES)
    for name, n in zip(cfg.CLASS_NAMES, counts):
        print(f"  {name:10s} {n:7d}")


if __name__ == "__main__":
    main()
