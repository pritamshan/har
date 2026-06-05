"""Who is used for what.

* a few people are locked away as the final exam (never used for tuning);
* the remaining "development" people are split into folds, always keeping
  all windows of one person together so no one appears on both sides.
"""
import numpy as np
from sklearn.model_selection import GroupKFold

import settings as cfg


def split_people(person_ids):
    """Return (development_people, final_test_people) as sorted arrays."""
    everyone = np.unique(person_ids)
    rng = np.random.default_rng(cfg.SEED)
    test_people = np.sort(rng.choice(everyone, size=cfg.N_TEST, replace=False))
    return np.setdiff1d(everyone, test_people), test_people


def development_folds(person_of_each_window):
    """List of (train_positions, test_positions) with whole people per side."""
    splitter = GroupKFold(n_splits=cfg.N_OUTER)
    dummy = np.zeros(len(person_of_each_window))
    return list(splitter.split(dummy, groups=person_of_each_window))
