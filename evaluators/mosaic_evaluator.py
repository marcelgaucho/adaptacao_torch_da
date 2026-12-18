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
    """
    Evaluates a model on full tiles. Returns mosaic metrics and, if a patch_evaluator is
    given, patch-level metrics computed in the same pass (no second inference).
    """
    
    def __init__(self, inference, reader, label_builder, evaluator, patch_evaluator=None):
        """Store objects for mosaic evaluation; label_builder must match training setup."""
        self.inference, self.reader = inference, reader # TileInference, RasterReader
        self.label_builder, self.evaluator = label_builder, evaluator # LabelBuilder, mosaic-level SegmentationEvaluator
        self.patch_evaluator = patch_evaluator  # patch-level SegmentationEvaluator (optional)
        
    def _patch_callback(self, target):
        """Builds on_batch for one tile: crops target patches with the same grid as the predictions."""
        extractor = self.inference.extractor
        
        # Label padding uses ignore_index so padded areas never count
        t_pad, _, origin = extractor.plan(target, pad_value=self.label_builder.ignore_index)
        
        dev = self.patch_evaluator.device
        
        def on_batch(pred, coords):
            y = extractor.crop(t_pad, coords, origin)[..., 0]  # (B, S, S)
            self.patch_evaluator.update(pred.long(), torch.from_numpy(y).long().to(dev))
            
        return on_batch
        
    def evaluate(self, samples, save_dir=None, verbose=True) -> dict:
        """
        samples:  list[TileSample] (e.g. DatasetLayout.samples(domain, "test"))
        save_dir: if given, saves each predicted mosaic as a georeferenced GeoTIFF
        verbose:  if True, prints progress per tile
        
        Returns {"mosaic": {...}, "patch": {...}} ("patch" only if a patch_evaluator was given).
        """
        self.evaluator.reset()
        if self.patch_evaluator is not None:
            self.patch_evaluator.reset()
        dev = self.evaluator.device
        
        if save_dir is not None:
            save_dir = Path(save_dir)
            save_dir.mkdir(parents=True, exist_ok=True)
            
        for i, s in enumerate(samples, 1):
            fused = self.reader.read_fused_image(s)  # (H, W, C_t1 + C_t2)
            target = self.label_builder(self.reader.read(s.lbl_t1),
                                        self.reader.read(s.lbl_t2)) # (H, W, 1)
            on_batch = self._patch_callback(target) if self.patch_evaluator is not None else None            
            pred = self.inference.predict(fused, on_batch=on_batch) # (H, W, 1)
            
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
        
        out = {"mosaic": self.evaluator.compute()}
        if self.patch_evaluator is not None:
            out["patch"] = self.patch_evaluator.compute()
                
        return out
    