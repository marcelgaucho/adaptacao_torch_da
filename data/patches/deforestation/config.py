# -*- coding: utf-8 -*-
"""
Created on Fri Dec 11 15:50:39 2026

@author: Marcel
"""

# %% Imports

# From standard modules
from dataclasses import dataclass, field
from typing import Any

# From other modules
import numpy as np

# From our modules
from . import PatchExtractor, ChangeLabelBuilder

# %%

@dataclass(frozen=True)
class ExtractionConfig:
    # Extraction parameters
    patch_size: int = 128
    overlap_by_split: dict[str, float] = field(default_factory=lambda: {
        "train": 0.9,
        "valid": 0.9,
        "test": 0.9
    })
    padding: bool = True
    patches_root: str = 'data/deforest_patches'
    
    # Dataset parameters
    dataset_root: str = r'../deforestation_dataset/'
    target_class: int = 1
    domains: list[str] = field(default_factory=lambda: ["MA", "PA", "RO"])
    image_dtype: type[np.integer[Any]] = np.uint16
    
    # Label parameters
    ignore_class: int = 255
    dilation_px: int = 2 
    erosion_px: int = 0
    
    def make_extractor(self, split):
        return PatchExtractor(
            patch_size=self.patch_size,
            overlap_percent=self.overlap_by_split[split],
            padding=self.padding
        )
    
    def make_label_builder(self):
        return ChangeLabelBuilder(
            target_class=self.target_class,
            ignore_index=self.ignore_class,
            dil_px=self.dilation_px,
            ero_px=self.erosion_px
        )