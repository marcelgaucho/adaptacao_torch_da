# %% Imports 

# From standard libraries
import csv
from pathlib import Path

# From other libraries
import numpy as np
import torch
from torch.utils.data import Dataset
import pandas as pd

# From our libraries
from data.patches.deforestation import MinMaxStats

# %%

class PatchDataset(Dataset):
    """Dataset that reads extracted patches from .npy files via memory-mapping,
    using precomputed statistics for normalization and a stored index for filtering."""

    def __init__(self, root, domain, split, transform, stats: MinMaxStats | None = None,
                 min_pos_frac=None):
        # Domain/split info
        self.dir = Path(root) / domain / split
        self.domain, self.split = domain, split
        
        self.transform = transform # for data augmentation
        self.stats = stats # Loaded statistics
        self.min_pos_frac = min_pos_frac # for filtering by positives
        
        self.index = pd.read_csv(self.dir / "index.csv") # read csv index
        if min_pos_frac is not None: # filter index by positive fraction
            self.index = self.index[self.index.pos_frac >= min_pos_frac]
        
        # Lazy loading of images and labels (each worker opens its instance)
        self._images = None  
        self._labels = None
        
        