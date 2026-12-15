# -*- coding: utf-8 -*-
"""
Created on Mon Dec 14 18:42:01 2026

@author: Marcel
"""

# %% Imports


# From our modules
from data.patches.deforestation import MidpointPatchMerger

# From other modules
import numpy as np
import torch

# %%

class TileInference:
    """Predicts a whole tile patch by patch, merging on the fly. Nothing is written to disk."""
    
    def __init__(self, model, extractor, stats, device, batch_size=32, img_dtype=np.uint16):
        self.model, self.extractor, self.stats = model, extractor, stats        
        self.device, self.batch_size, self.img_dtype = device, batch_size, img_dtype # img_dtype must match train patches dtype
        
    @torch.no_grad()
    def predict(self, fused: np.ndarray) -> np.ndarray:
        """(H, W, C) fused tile -> (H, W, 1) uint8 class map."""
        self.model.eval()
        h, w, _ = fused.shape
        merger = MidpointPatchMerger((h, w, 1), self.extractor.patch_size,
                                     self.extractor.overlap_percent)
        fused = fused.astype(self.img_dtype)  # replicate the cast applied in PatchStore
        
        for patches, coords, bounds in self.extractor.iter_batches(fused, self.batch_size):
            x = torch.from_numpy(patches.transpose(0, 3, 1, 2).astype(np.float32)).to(self.device) # -> (B, C, H, W) 
            x = self.stats.normalize(x, clip=False) # normalize using [train] stats
            pred = self.model(x).argmax(dim=1).to(torch.uint8).cpu().numpy()[..., None] # (B, S, S, 1)
            merger.add(pred, coords, bounds) # add predictions to merger
            
        return merger.result() # (H, W, 1) uint8
