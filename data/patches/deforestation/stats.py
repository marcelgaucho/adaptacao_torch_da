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
from functools import cached_property

# From other libraries
import numpy as np
import torch

# From our libraries
from .raster import RasterReader

# %% Class to store Min-Max statistics 

@dataclass(frozen=True)
class MinMaxStats:
    """Minimum and maximum per channel (order: T1 bands, followed by T2 bands)."""
    min: tuple[float, ...]
    max: tuple[float, ...]

    def __post_init__(self):
        """Validate min/max: lengths, NaN/inf values, and constant or inverted channels."""
        lo = np.asarray(self.min, dtype=np.float32)
        hi = np.asarray(self.max, dtype=np.float32)
    
        if lo.shape != hi.shape:
            raise ValueError(f"min and max lengths differ: {lo.size} vs {hi.size}.")
        if np.isnan(lo).any() or np.isnan(hi).any():
            raise ValueError("min and max must not contain NaN.")
        if np.isinf(lo).any() or np.isinf(hi).any():
            raise ValueError("min and max must not contain inf.")
    
        bad = np.flatnonzero(hi <= lo)
        if bad.size:
            raise ValueError(f"Channels with max <= min (constant or inverted): {bad.tolist()}.")

    @staticmethod
    def path_for(data_dir, domain, split="train") -> Path:
        """Return the stats filepath for the data extraction dir and the domain."""
        return Path(data_dir) / domain / split / "stats.json"
    
    @classmethod
    def load(cls, path):
        """Load a MinMaxStats instance from a JSON file."""
        d = json.loads(Path(path).read_text())
        return cls(tuple(d["min"]), tuple(d["max"]))

    def save(self, path):
        """Save the stats as a JSON file at the given path."""
        Path(path).write_text(json.dumps({"min": self.min, "max": self.max}, indent=4))

    def normalize(
        self, x: np.ndarray | torch.Tensor, clip: bool = False
    ) -> np.ndarray | torch.Tensor:
        """Min-max normalize (C, H, W) or (B, C, H, W) input; `clip=True` forces [0, 1]."""
        shape = self._shape_for(x.ndim)
        min_ = self._min_vec.reshape(shape)
        rng = self._range_vec.reshape(shape)
        
        if isinstance(x, torch.Tensor):
            x = x.to(torch.float32) # use float32
            min_ = torch.from_numpy(min_).to(device=x.device)
            rng = torch.from_numpy(rng).to(device=x.device)
            out = (x - min_) / rng
            return out.clamp_(0.0, 1.0) if clip else out
         
        out = (x.astype(np.float32, copy=False) - min_) / rng
        return np.clip(out, 0.0, 1.0, out=out) if clip else out
    
    @cached_property
    def _min_vec(self) -> np.ndarray:
        """Return min as a numpy array."""
        return np.asarray(self.min, dtype=np.float32)
    
    @cached_property
    def _range_vec(self) -> np.ndarray:
        """Return range as a numpy array."""
        return np.asarray(self.max, dtype=np.float32) - self._min_vec

    def _shape_for(self, ndim: int) -> tuple[int, ...]:
        """Return shape for broadcast depending on the number of dimensions of the input."""
        c = len(self.min)
        if ndim == 3:
            return (c, 1, 1)
        if ndim == 4:
            return (1, c, 1, 1)
        raise ValueError(f"Expected 3D (C, H, W) or 4D (B, C, H, W), got {ndim}D.")
            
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