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
