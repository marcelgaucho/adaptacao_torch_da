# -*- coding: utf-8 -*-
"""
Created on Fri Dec 11 15:50:39 2026

@author: Marcel
"""

# %% Imports

# From standard modules
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any
import json

# From other modules
import numpy as np

# From our modules
from data.patches.deforestation import PatchExtractor, ChangeLabelBuilder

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
    patches_root: str = "data/deforest_patches"
    
    # Dataset parameters
    dataset_root: str = "../deforestation_dataset/"
    target_class: int = 1
    domains: list[str] = field(default_factory=lambda: ["MA", "PA", "RO"])
    image_dtype: str = "uint16" # str, so it serializes to JSON
    
    # Label parameters
    ignore_index: int = 255
    dilation_px: int = 2 
    erosion_px: int = 0
    
    @property
    def np_dtype(self):
        return np.dtype(self.image_dtype)   
    
    def make_extractor(self, split, overlap=None):
        return PatchExtractor(self.patch_size,
                              self.overlap_by_split[split] if overlap is None else overlap,
                              padding=self.padding)
    
    def make_label_builder(self):
        return ChangeLabelBuilder(self.target_class, self.ignore_class,
                                  self.dilation_px, self.erosion_px)
    
    # --- persistence: lives next to the patches it describes ---
    @staticmethod
    def path_for(patches_root):
        return Path(patches_root) / "extraction_config.json"
    
    def save(self):
        p = self.path_for(self.patches_root)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(asdict(self), indent=4))
        
    @classmethod
    def load(cls, patches_root):
        return cls(**json.loads(cls.path_for(patches_root).read_text()))