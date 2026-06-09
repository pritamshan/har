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
