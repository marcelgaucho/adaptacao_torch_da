# -*- coding: utf-8 -*-
"""
Created on Fri Dec  4 15:59:05 2026

@author: Marcel
"""

# %% Imports

# From standard libraries
import random

# From other libraries
import numpy as np
import torch

# %%

def seed_train(seed):
    # For Python and NumPy
    random.seed(seed)
    np.random.seed(seed)

    # For PyTorch
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)