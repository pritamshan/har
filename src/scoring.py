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


def save_confusion(y_true, y_pred, title, path):
    """Row-normalised confusion matrix: each row shows where an activity went."""
    grid = confusion_matrix(y_true, y_pred, labels=ALL_CLASSES, normalize="true")
    grid = np.nan_to_num(grid)
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    shown = ax.imshow(grid, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(ALL_CLASSES, cfg.CLASS_NAMES, rotation=45, ha="right")
    ax.set_yticks(ALL_CLASSES, cfg.CLASS_NAMES)
    ax.set_xlabel("predicted")
    ax.set_ylabel("actual")
    ax.set_title(title)
    for i in ALL_CLASSES:
        for j in ALL_CLASSES:
            ax.text(j, i, f"{grid[i, j]:.2f}", ha="center", va="center",
                    color="white" if grid[i, j] > 0.5 else "black", fontsize=8)
    fig.colorbar(shown, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def mean_and_spread(rows, by):
    """Average the fold scores and show how much they vary between folds."""
    metrics = ["weighted_f1", "macro_f1", "accuracy"]
    grouped = rows.groupby(by)[metrics]
    out = grouped.mean().add_suffix("_mean").join(grouped.std().add_suffix("_std"))
    return out.round(4)
