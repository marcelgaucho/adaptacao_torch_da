# -*- coding: utf-8 -*-
"""
Created on Thu Dec  3 21:04:37 2026

@author: Marcel
"""

# %% Imports





# %%

# ---- Experiment config ----
# Train config
SEED = 42
WORKERS = 4
BATCH_SIZE = 8
LR = 1e-4
EPOCHS = 40

# Data config
NUM_CLASSES = 2
IGNORE_INDEX = 255
OUTPUT_DIR = "outputs/ropama_da__source_only__ro2pa"
ROOT = "data/deforest_patches"
SOURCE = "RO"
TARGET = "PA"




