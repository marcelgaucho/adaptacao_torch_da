# -*- coding: utf-8 -*-
"""
Created on Mon Dec 14 20:03:38 2026

@author: Marcel
"""

# %% Imports

# From standard libraries
from pathlib import Path

# From our modules
from data.patches.deforestation import RasterReader

# From other modules
import torch

# %%

class MosaicEvaluator:
    """Evaluates a model on full reconstructed tiles, with metrics accumulated across all tiles."""
    
    def __init__(self, inference, reader, label_builder, evaluator):
        """Store objects for mosaic evaluation; label_builder must match training setup."""
        self.inference, self.reader = inference, reader # TileInference, RasterReader
        self.label_builder, self.evaluator = label_builder, evaluator # LabelBuilder, SegmentationEvaluator
        
    def evaluate(self, samples, save_dir=None, verbose=True) -> dict:
        """
        samples:  list[TileSample] (e.g. DatasetLayout.samples(domain, "test"))
        save_dir: if given, saves each predicted mosaic as a georeferenced GeoTIFF
        """
        self.evaluator.reset()
        dev = self.evaluator.device
        
        if save_dir is not None:
            save_dir = Path(save_dir)
            save_dir.mkdir(parents=True, exist_ok=True)
            
        for i, s in enumerate(samples, 1):
            fused = self.reader.read_fused_image(s)  # (H, W, C_t1 + C_t2)
            target = self.label_builder(self.reader.read(s.lbl_t1),
                                        self.reader.read(s.lbl_t2)) # (H, W, 1)
            pred = self.inference.predict(fused) # (H, W, 1)
            
            if pred.shape != target.shape: # shape mismatch between prediction and ground truth
                raise ValueError(f"{s.name}: prediction {pred.shape} vs target {target.shape}")
            
            self.evaluator.update(
                torch.from_numpy(pred[..., 0]).long()[None].to(dev),     # (1, H, W)
                torch.from_numpy(target[..., 0]).long()[None].to(dev),   # (1, H, W)
            )
            
            if save_dir is not None: # optional: georeferenced prediction
                RasterReader.export_to_geotiff(pred, str(s.img_t1), str(save_dir / f"{s.name}.tif"))
                
            if verbose:
                print(f"[{s.domain}/{s.split}] {i}/{len(samples)} {s.name}")
                
        return self.evaluator.compute()
    