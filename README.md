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
