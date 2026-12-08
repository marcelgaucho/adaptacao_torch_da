# %% Imports 

# From standard libraries
import csv
from pathlib import Path

# From other libraries
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import tv_tensors
import pandas as pd

# From our libraries
from data.patches.deforestation import MinMaxStats

# %%

class PatchDataset(Dataset):
    """Dataset that reads extracted patches from .npy files via memory-mapping,
    using precomputed statistics for normalization and a stored index for filtering."""

    def __init__(self, root, domain, split, transform=None, stats: MinMaxStats | None = None,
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
        self.index = self.index.reset_index(drop=True) # [optional] normally we reset the dataframe index
        self._rows = self.index["idx"].to_numpy() # patch indexes after filtering
                
        # Lazy loading of images and labels (each worker opens its instance)
        self._images = None  
        self._labels = None
        
    def __len__(self):
        return len(self._rows)
    
    def _open(self):
        if self._images is None:
            self._images = np.load(self.dir / "images.npy", mmap_mode="r")
            self._labels = np.load(self.dir / "labels.npy", mmap_mode="r")
            if self.stats is not None and self._images.shape[1] != len(self.stats.min):
                raise ValueError(
                    f"{self.domain}/{self.split}: images have {self._images.shape[1]} "
                    f"channels, stats have {len(self.stats.min)}."
                )
    
    def __getitem__(self, i):
        self._open()
        
        p = self._rows[i]
        x = torch.from_numpy(np.array(self._images[p], dtype=np.float32)) # (C, S, S)
        y = torch.from_numpy(np.array(self._labels[p])).long() # (S, S)

        if self.transform is not None:
            x, y = self.transform(tv_tensors.Image(x), tv_tensors.Mask(y))
            x, y = x.as_subclass(torch.Tensor), y.as_subclass(torch.Tensor)

        if self.stats is not None:
            x = self.stats.normalize(x, clip=False)  # x is already a tensor
            
        return {"image": x, "mask": y}
