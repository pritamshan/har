"""Step 4 - a small 1D convolutional network on the raw windows (PyTorch).

Differences from a plain "conv -> average pool" net: the head sees BOTH the
average and the maximum of every learned feature over time.

Early stopping always uses *held-out training people*, never the people
the model is being scored on.
"""
import copy
import itertools
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from torch import nn

import scoring
import settings as cfg
from subject_plan import development_folds, split_people

N_CLASSES = len(cfg.CLASS_NAMES)
BATCH = 256

DEFAULT_SETTING = {"width": 32, "kernel": 5, "dropout": 0.5, "lr": 1e-3, "balanced": False}
SETTING_GRID = {"width": [16, 32], "kernel": [3, 5, 7], "dropout": [0.3, 0.5],
                "lr": [1e-3, 3e-3], "balanced": [False, True]}


class ActivityNet(nn.Module):
    """Three conv blocks, then [mean ; max] over time, dropout, linear."""

    def __init__(self, width, kernel, dropout):
        super().__init__()

        def block(c_in, c_out):
            return nn.Sequential(
                nn.Conv1d(c_in, c_out, kernel, padding=kernel // 2),
                nn.BatchNorm1d(c_out), nn.ReLU(), nn.MaxPool1d(2))

        self.body = nn.Sequential(block(6, width), block(width, 2 * width),
                                  block(2 * width, 4 * width))
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(8 * width, N_CLASSES)

    def forward(self, x):                      # x: (batch, time, 6)
        z = self.body(x.transpose(1, 2))       # -> (batch, 4*width, time/8)
        pooled = torch.cat([z.mean(dim=2), z.amax(dim=2)], dim=1)
        return self.head(self.drop(pooled))


def standardise(A, centre, scale):
    return torch.from_numpy(((A - centre) / scale).astype(np.float32))


def guess_classes(net, tensor):
    net.eval()
    out = []
    with torch.no_grad():
        for s in range(0, len(tensor), 1024):
            out.append(net(tensor[s:s + 1024]).argmax(dim=1))
    return torch.cat(out).numpy()


def train_net(X_tr, y_tr, X_va, y_va, setting, max_epochs, seed):
    """Train with early stopping on (X_va, y_va). Returns net, centre, scale, best score."""
    torch.manual_seed(seed)
    centre = X_tr.reshape(-1, 6).mean(axis=0)
    scale = X_tr.reshape(-1, 6).std(axis=0) + 1e-6
    xt, xv = standardise(X_tr, centre, scale), standardise(X_va, centre, scale)
    yt = torch.from_numpy(y_tr).long()

    weights = None
    if setting["balanced"]:   # rarer activities count a bit more
        counts = np.maximum(np.bincount(y_tr, minlength=N_CLASSES), 1).astype(float)
        w = 1.0 / np.sqrt(counts)
        weights = torch.tensor(w / w.mean(), dtype=torch.float32)

    net = ActivityNet(setting["width"], setting["kernel"], setting["dropout"])
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    opt = torch.optim.AdamW(net.parameters(), lr=setting["lr"], weight_decay=1e-4)

    best_score, best_state, waited = -1.0, None, 0
    for _ in range(max_epochs):
        net.train()
        order = torch.randperm(len(yt))
        for s in range(0, len(order), BATCH):
            pick = order[s:s + BATCH]
            if len(pick) < 2:        # batch-norm needs at least two samples
                continue
            opt.zero_grad()
            loss_fn(net(xt[pick]), yt[pick]).backward()
            opt.step()
        score = f1_score(y_va, guess_classes(net, xv), average="macro", zero_division=0)
        if score > best_score:
            best_score, best_state, waited = score, copy.deepcopy(net.state_dict()), 0
        else:
            waited += 1
            if waited >= cfg.CNN_PATIENCE:
                break
    net.load_state_dict(best_state)
    return net, centre, scale, best_score


def predict_with(net, centre, scale, X):
    return guess_classes(net, standardise(X, centre, scale))


def fit_with_inner_check(X, y, people, setting, max_epochs, seed):
    """Hold out 3 of the training people for early stopping, then train."""
    rng = np.random.default_rng(seed)
    chosen = rng.choice(np.unique(people), size=min(3, len(np.unique(people)) - 1),
                        replace=False)
    inner = np.isin(people, chosen)
    return train_net(X[~inner], y[~inner], X[inner], y[inner], setting, max_epochs, seed)


def main():
    cfg.OUT_DIR.mkdir(parents=True, exist_ok=True)
    pack = np.load(cfg.WORK_DIR / "windows.npz")
    X, y, person = pack["X"], pack["y"], pack["person"]

    dev_people, test_people = split_people(person)
    is_test = np.isin(person, test_people)
    X_dev, y_dev, p_dev = X[~is_test], y[~is_test], person[~is_test]
    X_test, y_test = X[is_test], y[is_test]
    print("Locked-away test people:", test_people.tolist(), flush=True)

    # ---- A. small tuning round on one fixed people-split -------------------
    rng = np.random.default_rng(cfg.SEED)
    tune_val_people = rng.choice(dev_people, size=min(4, len(dev_people) - 1), replace=False)
    in_val = np.isin(p_dev, tune_val_people)
    combos = [dict(zip(SETTING_GRID, vals))
              for vals in itertools.product(*SETTING_GRID.values())]
    combos = [c for c in combos if c != DEFAULT_SETTING]
    picks = rng.choice(len(combos), size=cfg.N_CNN_TRIALS - 1, replace=False)
    trials = [DEFAULT_SETTING] + [combos[i] for i in picks]

    tuning_rows = []
    for number, setting in enumerate(trials):
        started = time.time()
        _, _, _, score = train_net(X_dev[~in_val], y_dev[~in_val], X_dev[in_val], y_dev[in_val],
                                   setting, cfg.CNN_TUNE_EPOCHS, cfg.SEED)
        tuning_rows.append({"trial": number, "is_default": number == 0,
                            **setting, "val_macro_f1": round(score, 4)})
        print(f"tuning trial {number}: macro F1 {score:.3f} "
              f"({time.time() - started:.0f}s)  {setting}", flush=True)
    tuning = pd.DataFrame(tuning_rows)
    tuning.to_csv(cfg.OUT_DIR / "cnn_tuning_trials.csv", index=False)
    best_row = tuning.loc[tuning.val_macro_f1.idxmax()]
    best = {k: (best_row[k].item() if hasattr(best_row[k], "item") else best_row[k])
            for k in DEFAULT_SETTING}
    print("Chosen setting:", best, flush=True)

    # ---- B. grouped cross-validation with the chosen setting ---------------
    fold_rows = []
    for fold_no, (train_pos, test_pos) in enumerate(development_folds(p_dev), 1):
        started = time.time()
        net, centre, scale, _ = fit_with_inner_check(
            X_dev[train_pos], y_dev[train_pos], p_dev[train_pos],
            best, cfg.CNN_EPOCHS, cfg.SEED + fold_no)
        guess = predict_with(net, centre, scale, X_dev[test_pos])
        fold_rows.append({"fold": fold_no, **scoring.three_scores(y_dev[test_pos], guess)})
        print(f"cnn fold {fold_no} done in {time.time() - started:.0f}s", flush=True)
    folds = pd.DataFrame(fold_rows)
    folds.to_csv(cfg.OUT_DIR / "cnn_cv_folds.csv", index=False)
    print("\nCNN grouped cross-validation:\n",
          folds[["weighted_f1", "macro_f1", "accuracy"]].agg(["mean", "std"]).round(4),
          flush=True)

    # ---- C. final exam on the locked-away people ---------------------------
    net, centre, scale, _ = fit_with_inner_check(X_dev, y_dev, p_dev, best,
                                                 cfg.CNN_EPOCHS, cfg.SEED)
    guess = predict_with(net, centre, scale, X_test)
    final = pd.DataFrame([{"model": "cnn", "version": "tuned",
                           **scoring.three_scores(y_test, guess)}]).round(4)
    final.to_csv(cfg.OUT_DIR / "cnn_test_scores.csv", index=False)
    scoring.per_class_table(y_test, guess).round(4).to_csv(
        cfg.OUT_DIR / "cnn_test_perclass.csv", index=False)
    scoring.save_confusion(y_test, guess, "1D CNN - test people",
                           cfg.OUT_DIR / "confusion_cnn.png")
    print("\nFinal exam (locked-away people):\n", final, flush=True)


if __name__ == "__main__":
    main()
