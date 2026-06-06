"""Small helpers shared by the classic and deep experiments."""
import matplotlib
matplotlib.use("Agg")  # draw to files only, never open a window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)

import settings as cfg

ALL_CLASSES = list(range(len(cfg.CLASS_NAMES)))


def three_scores(y_true, y_pred):
    """Weighted F1, macro F1 (every class counts equally) and accuracy."""
    present = np.unique(y_true)
    return {
        "weighted_f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "macro_f1": f1_score(y_true, y_pred, labels=present, average="macro", zero_division=0),
        "accuracy": accuracy_score(y_true, y_pred),
    }


def per_class_table(y_true, y_pred):
    """Precision / recall / F1 for each activity."""
    p, r, f, s = precision_recall_fscore_support(
        y_true, y_pred, labels=ALL_CLASSES, zero_division=0)
    return pd.DataFrame({"activity": cfg.CLASS_NAMES, "precision": p,
                         "recall": r, "f1": f, "windows": s})
