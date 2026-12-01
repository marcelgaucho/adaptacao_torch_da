#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Nov 27 18:27:59 2026

@author: rotunno
"""

# %% Import libraries

# From standard libraries
from dataclasses import dataclass
from pathlib import Path
import json

# From other libraries
import numpy as np

# From our libraries
from .raster import RasterReader

# %% Class to store Min-Max statistics 

@dataclass(frozen=True)
class MinMaxStats:
    """Minimum and maximum per channel (order: T1 bands, followed by T2 bands)."""
    min: tuple[float, ...]
    max: tuple[float, ...]

    @staticmethod
    def path_for(data_dir, domain, split="train") -> Path:
        """Return the stats filepath for the data extraction dir and the domain."""
        return Path(data_dir) / domain / split / "stats.json"

    def save(self, path):
        """Save the stats as a JSON file at the given path."""
        Path(path).write_text(json.dumps({"min": self.min, "max": self.max}, indent=4))

    @classmethod
    def load(cls, path):
        """Load a MinMaxStats instance from a JSON file."""
        d = json.loads(Path(path).read_text())
        return cls(tuple(d["min"]), tuple(d["max"]))
    
# %% Class for min-max calculation from the tiles

class StatsCalculator:
    """Min/max per channel for the original tiles.

    Args:
        reader: Reader used to load fused tile images.
        nodata: value ignored during min/max calculation (optional).
    """

    def __init__(self, reader, nodata=None):
        self.reader = reader
        self.nodata = nodata
    def from_samples(self, samples) -> MinMaxStats:
        """Compute per-channel min and max across all tile samples."""
        lo = hi = None # Variables begin as None
        for sample in samples: # loop through tile samples
            img = RasterReader.read_fused_image(self.reader, sample).astype(np.float32) # Convert to float32 to enable using NaN
            if self.nodata is not None: # Replace Nodata with NaN 
                img = np.where(img == self.nodata, np.nan, img)
            
            # Calculate min/max per channel, reducing spatial dimensions (H, W) to shape (C,)
            tile_lo, tile_hi = np.nanmin(img, axis=(0, 1)), np.nanmax(img, axis=(0, 1)) # minimum and maximum along the channels
            
            # Update min/max over all tiles, prioritizing non-NaN values
            lo = tile_lo if lo is None else np.fmin(lo, tile_lo) 
            hi = tile_hi if hi is None else np.fmax(hi, tile_hi) 
            
        if lo is None: # no tiles encountered
            raise ValueError("no tile for statistics calculation")
        return MinMaxStats(tuple(lo.tolist()), tuple(hi.tolist()))