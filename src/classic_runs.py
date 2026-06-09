"""Step 3 - forest and gradient-booster, with tuning, grouped evaluation,
a locked-away final exam, and the back/thigh sensor-ablation study.

Honesty rule used here: the hyper-parameter search only ever sees the
*training* people of the current fold, so the held-out people never
influence the chosen settings.
"""
import json
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import GroupKFold, RandomizedSearchCV
import matplotlib.pyplot as plt

import scoring
import settings as cfg
from subject_plan import development_folds, split_people

# ---- the two model families: (builder, untuned settings, search space) -----
FOREST_SPACE = {
    "n_estimators": [150, 300],
    "max_depth": [10, 20, None],
    "min_samples_leaf": [1, 3, 8],
    "max_features": ["sqrt", 0.5],
    "class_weight": [None, "balanced_subsample"],
}
BOOSTER_SPACE = {
    "learning_rate": [0.03, 0.06, 0.1, 0.2],
    "max_iter": [150, 300],
    "max_depth": [None, 4, 8],
    "max_leaf_nodes": [15, 31, 63],
    "min_samples_leaf": [20, 50, 100],
    "l2_regularization": [0.0, 0.1, 1.0],
    "class_weight": [None, "balanced"],
}


def new_forest(**settings):
    return RandomForestClassifier(n_jobs=-1, random_state=cfg.SEED, **settings)


def new_booster(**settings):
    return HistGradientBoostingClassifier(early_stopping=False,
                                          random_state=cfg.SEED, **settings)


FAMILIES = {
    "forest": (new_forest, {"n_estimators": 200}, FOREST_SPACE),
    "booster": (new_booster, {}, BOOSTER_SPACE),
}


def search_settings(family, F, y, people):
    """Random search on a thinned copy of the training people only."""
    builder, _, space = FAMILIES[family]
    keep = np.arange(0, len(y), cfg.TUNE_THIN)
    search = RandomizedSearchCV(
        builder(), space, n_iter=cfg.N_SEARCH, scoring="f1_macro",
        cv=GroupKFold(n_splits=3), refit=False, random_state=cfg.SEED,
        error_score="raise")
    search.fit(F[keep], y[keep], groups=people[keep])
    return search.best_params_


def fit_predict(family, settings, F_train, y_train, F_test):
    builder = FAMILIES[family][0]
    model = builder(**settings)
    model.fit(F_train, y_train)
    return model.predict(F_test)


def main():
    cfg.OUT_DIR.mkdir(parents=True, exist_ok=True)
    pack = np.load(cfg.WORK_DIR / "features.npz")
    F, y, person, names = pack["F"], pack["y"], pack["person"], list(pack["names"])

    dev_people, test_people = split_people(person)
    print("Development people:", dev_people.tolist())
    print("Locked-away test people:", test_people.tolist(), flush=True)
    is_test = np.isin(person, test_people)
    F_dev, y_dev, p_dev = F[~is_test], y[~is_test], person[~is_test]
    F_test, y_test = F[is_test], y[is_test]

    # ---- A. grouped cross-validation, untuned vs tuned ---------------------
    fold_rows = []
    for fold_no, (train_pos, test_pos) in enumerate(development_folds(p_dev), 1):
        for family in FAMILIES:
            started = time.time()
            base = FAMILIES[family][1]
            guess = fit_predict(family, base, F_dev[train_pos], y_dev[train_pos], F_dev[test_pos])
            fold_rows.append({"fold": fold_no, "model": family, "version": "untuned",
                              **scoring.three_scores(y_dev[test_pos], guess)})

            best = search_settings(family, F_dev[train_pos], y_dev[train_pos], p_dev[train_pos])
            guess = fit_predict(family, best, F_dev[train_pos], y_dev[train_pos], F_dev[test_pos])
            fold_rows.append({"fold": fold_no, "model": family, "version": "tuned",
                              **scoring.three_scores(y_dev[test_pos], guess)})
            print(f"fold {fold_no} {family:8s} done in {time.time() - started:5.0f}s", flush=True)

    folds = pd.DataFrame(fold_rows)
    folds.to_csv(cfg.OUT_DIR / "classic_cv_folds.csv", index=False)
    summary = scoring.mean_and_spread(folds, ["model", "version"])
    summary.to_csv(cfg.OUT_DIR / "classic_cv_summary.csv")
    print("\nGrouped cross-validation (development people only):\n", summary, flush=True)

    # ---- B. final exam on the locked-away people ---------------------------
    final_rows, chosen = [], {}
    for family in FAMILIES:
        base = FAMILIES[family][1]
        best = search_settings(family, F_dev, y_dev, p_dev)
        chosen[family] = {k: (None if v is None else v) for k, v in best.items()}
        for version, settings in (("untuned", base), ("tuned", best)):
            guess = fit_predict(family, settings, F_dev, y_dev, F_test)
            final_rows.append({"model": family, "version": version,
                               **scoring.three_scores(y_test, guess)})
            if version == "tuned":
                scoring.per_class_table(y_test, guess).round(4).to_csv(
                    cfg.OUT_DIR / f"classic_test_perclass_{family}.csv", index=False)
                scoring.save_confusion(y_test, guess, f"{family} (tuned) - test people",
                                       cfg.OUT_DIR / f"confusion_{family}.png")
    final = pd.DataFrame(final_rows).round(4)
    final.to_csv(cfg.OUT_DIR / "classic_test_scores.csv", index=False)
    (cfg.OUT_DIR / "classic_chosen_settings.json").write_text(json.dumps(chosen, indent=2))
    print("\nFinal exam (locked-away people):\n", final, flush=True)

    # ---- C. sensor ablation with the tuned booster --------------------------
    subsets = {
        "back only": [i for i, n in enumerate(names) if n.startswith("back_")],
        "thigh only": [i for i, n in enumerate(names) if n.startswith("thigh_")],
        "both sensors": list(range(len(names))),
    }
    ablation_rows = []
    for label, cols in subsets.items():
        for fold_no, (train_pos, test_pos) in enumerate(development_folds(p_dev), 1):
            guess = fit_predict("booster", chosen["booster"],
                                F_dev[train_pos][:, cols], y_dev[train_pos],
                                F_dev[test_pos][:, cols])
            ablation_rows.append({"sensors": label, "fold": fold_no,
                                  **scoring.three_scores(y_dev[test_pos], guess)})
        print(f"ablation: {label} done", flush=True)
    ablation = pd.DataFrame(ablation_rows)
    ablation_summary = scoring.mean_and_spread(ablation, ["sensors"])
    ablation_summary.to_csv(cfg.OUT_DIR / "ablation_summary.csv")
    print("\nSensor ablation:\n", ablation_summary, flush=True)

    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    order = ["back only", "thigh only", "both sensors"]
    ax.bar(order, [ablation_summary.loc[o, "macro_f1_mean"] for o in order],
           yerr=[ablation_summary.loc[o, "macro_f1_std"] for o in order],
           color=["#8fb8de", "#9ccc9c", "#444444"], capsize=4)
    ax.set_ylabel("macro F1 (mean over folds)")
    ax.set_title("Which sensor matters?")
    fig.tight_layout()
    fig.savefig(cfg.OUT_DIR / "ablation.png", dpi=130)


if __name__ == "__main__":
    main()
