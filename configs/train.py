# -*- coding: utf-8 -*-
"""
Created on Tue Dec 15 18:11:02 2026

@author: Marcel
"""

# %% Imports

# From standard modules
from dataclasses import dataclass

# %%

@dataclass(frozen=True)
class TrainConfig:
    seed: int = 42
    batch_size: int = 16
    lr: float = 1e-4
    epochs: int = 40
    workers: int = 4
    source_min_pos_frac: float | None = 0.02   # applied to the source TRAIN set (and maybe source VALID set also)
    monitor_metric: str = "F1-Score"