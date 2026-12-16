# -*- coding: utf-8 -*-
"""
Created on Tue Dec 15 18:09:42 2026

@author: Marcel
"""

# %% Imports

# From standard modules
from dataclasses import dataclass

# %%

@dataclass(frozen=True)
class ModelConfig:
    name: str = "resunet"
    features: tuple[int, ...] = (64, 128, 256, 512)
    num_classes: int = 2