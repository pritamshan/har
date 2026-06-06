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

    # --- per-sensor movement size + rhythm ----------------------------------
    freqs = np.fft.rfftfreq(length, d=1.0 / cfg.TARGET_HZ)
    low_band = (freqs >= 0.3) & (freqs < 3.0)
    high_band = (freqs >= 3.0) & (freqs <= 15.0)
    magnitudes = {}
    for sensor, cols in SENSORS.items():
        mag = np.linalg.norm(W[:, :, cols], axis=2)           # (n, length)
        magnitudes[sensor] = mag
        enmo = np.clip(mag - 1.0, 0.0, None)                  # movement above 1 g
        power = np.abs(np.fft.rfft(mag - mag.mean(axis=1, keepdims=True), axis=1)) ** 2
        dominant = freqs[1 + power[:, 1:].argmax(axis=1)]     # skip the 0 Hz bin
        pieces.append(np.column_stack([
            enmo.mean(axis=1),
            enmo.std(axis=1),
            dominant,
            power[:, low_band].sum(axis=1) / length,
            power[:, high_band].sum(axis=1) / length,
        ]))

    # --- relation between the two sensors ----------------------------------
    a = magnitudes["back"] - magnitudes["back"].mean(axis=1, keepdims=True)
    b = magnitudes["thigh"] - magnitudes["thigh"].mean(axis=1, keepdims=True)
    corr = (a * b).sum(axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-9)

    gravity_back = W[:, :, 0:3].mean(axis=1)
    gravity_thigh = W[:, :, 3:6].mean(axis=1)
    tilt_cos = (gravity_back * gravity_thigh).sum(axis=1) / (
        np.linalg.norm(gravity_back, axis=1) * np.linalg.norm(gravity_thigh, axis=1) + 1e-9)
    pieces.append(np.column_stack([corr, tilt_cos]))

    return np.concatenate(pieces, axis=1)


def column_names():
    names = []
    for stat in ("mean", "std", "min", "max"):
        names += [f"{axis}_{stat}" for axis in AXIS_NAMES]
    for sensor in SENSORS:
        names += [f"{sensor}_{tag}" for tag in
                  ("enmo_mean", "enmo_std", "dom_freq", "band_low", "band_high")]
    names += ["both_mag_corr", "both_tilt_cos"]
    return names


def main():
    pack = np.load(cfg.WORK_DIR / "windows.npz")
    X, y, person = pack["X"], pack["y"], pack["person"]

    rows = [describe_chunk(X[i:i + CHUNK]) for i in range(0, len(X), CHUNK)]
    table = np.concatenate(rows).astype(np.float32)
    names = column_names()
    assert table.shape[1] == len(names), (table.shape, len(names))

    np.savez(cfg.WORK_DIR / "features.npz", F=table, y=y, person=person,
             names=np.array(names))
    print("Feature table:", table.shape)


if __name__ == "__main__":
    main()
