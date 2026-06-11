# HPR — Human activity recognition (HAR) on HARTH

2 accelerometers (lower back + thigh) → what's the person doing? (walking,
running, shuffling, stairs, standing, sitting, lying)

The real Q: does it work on **someone the model has never seen**?

## Why

A good score is easy to get if the test is soft. People move differently, so a
model that has already seen your data gets a head start (not a fair test).
Aim = recognise daily activities + test it strictly.

## Data

HARTH (*Human Activity Recognition Trondheim*), UCI ML Repository:
<https://archive.ics.uci.edu/dataset/779/harth> (DOI 10.24432/C5NC90)

- 22 subjects, 6,461,328 rows
- 2× 3-axis Axivity AX3 accelerometers (lower back + right thigh)
- Not stored in this repo. Download:
  `https://archive.ics.uci.edu/static/public/779/harth.zip` → unpack into
  `data_raw/harth/`
- Licence: see the UCI page before reuse

Please cite the dataset authors:
A. Logacjov, K. Bach, A. Kongsvold, H. B. Bårdstu, P. J. Mork,
"HARTH: A Human Activity Recognition Dataset for Machine Learning",
*Sensors* 21(23), 2021, doi:10.3390/s21237853.

## How we built it

1. **Sampling rate:** files mix 100 Hz + 50 Hz → measure per person, bring all
   to 50 Hz.
2. **Windows:** 2 s long, 1 s step. Kept only if ≥ 80% is one activity (no
   guessing on half-sit, half-stand). Cycling dropped.
3. **Features:** 36 per window (posture, movement size, rhythm, back vs thigh).
4. **Models:**
   - RF (Random Forest)
   - HGB (gradient "booster", `HistGradientBoostingClassifier`)
   - 1D CNN (PyTorch), straight from raw windows (no hand-made features)
5. **Testing:** 4 people locked away from the start (final exam). Other 18 →
   tuning + cross-validation (CV), split by person.
6. **Side Q:** need both sensors? → back only vs thigh only vs both.

## Results

- **Weighted F1:** dominated by big classes (sitting ≈ half the windows)
- **Macro F1:** all activities count equally (harder + more honest)

### Person-wise cross-validation (18 development people, 5 folds, mean ± std)

| Model | Weighted F1 | Macro F1 | Accuracy |
|---|---|---|---|
| Forest, untuned | 0.960 | 0.862 ± 0.029 | 0.960 |
| Forest, tuned | 0.958 | 0.863 ± 0.034 | 0.956 |
| Booster, untuned | 0.956 | 0.847 ± 0.032 | 0.956 |
| Booster, tuned | 0.958 | 0.865 ± 0.029 | 0.957 |
| 1D CNN | 0.945 | 0.827 ± 0.053 | 0.945 |

### Final exam on 4 locked-away people (S006, S010, S022, S024)

| Model | Weighted F1 | Macro F1 | Accuracy |
|---|---|---|---|
| Forest, untuned | 0.945 | 0.864 | 0.942 |
| Forest, tuned | 0.930 | 0.841 | 0.921 |
| Booster, untuned | 0.940 | 0.852 | 0.938 |
| Booster, tuned | 0.936 | 0.854 | 0.929 |
| 1D CNN (tuned) | 0.940 | 0.858 | 0.939 |

### Sensor ablation (tuned booster, cross-validation, macro F1)

| Sensors | Macro F1 |
|---|---|
| Back only | 0.732 ± 0.050 |
| Thigh only | 0.784 ± 0.055 |
| Both | 0.871 ± 0.028 |

### Takeaways

- **Tuning:** no reliable gain. CV diff is within fold noise; on the final exam
  tuned RF did a bit *worse* than untuned.
- **CNN vs trees:** no clear winner (≈ level on final exam, slightly behind in
  CV, but folds vary a lot).
- **Sensors:** thigh > back, both > either (so keep both).
- **Hard ones:** shuffling (F1 ≈ 0.48–0.59 across tuned RF, tuned HGB + CNN)
  and stairs (tuned RF precision only 0.34 vs CNN 0.81). Shuffling, honestly,
  is a pain.

### Caveats

- Only 4 people in the final exam → noisy.
- Mixed windows (< 80% one activity) dropped → scores probably a bit higher,
  not directly comparable w/ projects that keep them.
- CNN settings picked on one split of dev people → its CV is slightly
  optimistic (final exam = clean number).
- 1 random seed per model, no repeats.

Full tables, per-activity scores + confusion matrices: `results/`.

## Run it

Python 3.12 recommended (PyTorch, no TensorFlow).

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install --only-binary=:all: numpy pandas scikit-learn matplotlib torch

# HARTH csv files go in data_raw/harth/ (see "Data")
.venv/bin/python src/prep_windows.py     # windows
.venv/bin/python src/descriptors.py      # 36 features per window
.venv/bin/python src/classic_runs.py     # RF + HGB + ablation
.venv/bin/python src/cnn_runs.py         # 1D CNN
```

- Quick smoke test: set `HPR_QUICK=1` before each command (uses `work_quick/` +
  `results_quick/`).
- Time (Apple-silicon CPU): ≈ 25 min classic + 30–40 min CNN. Keep the machine
  awake.
