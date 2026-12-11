#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Nov 25 16:49:53 2026

@author: rotunno
"""

# %% Imports

# From our modules
from data.patches.deforestation import (DatasetLayout, RasterReader, ChangeLabelBuilder, PatchExtractor,
                                        FusedPatchPipeline, PatchStore, MinMaxStats, StatsCalculator,
                                        ExtractionConfig)

# From other modules
import numpy as np

# %%

def main():
    # Build configuration as default
    cfg = ExtractionConfig()
    
    layout = DatasetLayout(cfg.dataset_root) # dataset structure
    store = PatchStore(cfg.patches_root, img_dtype=cfg.image_dtype) # manage patch and metadata saving
    reader = RasterReader() # manage reading a raster
    label_builder = cfg.make_label_builder() # manage building a deforestation label with an ignore class
    
    for domain in cfg.domains: # loop though domains in dataset
        for split in ["train", "valid", "test"]: # loop through the data splits
            if split not in cfg.overlap_by_split: # overlap must be defined for split
                raise ValueError(f"Overlap not defined for split '{split}'")
                
            extractor = PatchExtractor(
                cfg.patch_size, cfg.overlap_by_split[split], padding=cfg.padding
            ) # patch extractor
            pipeline = FusedPatchPipeline(reader, label_builder, extractor) # patch extraction pipeline
            n = store.write(pipeline, layout.samples(domain, split), domain, split) # store the patches
            print(f"{domain}/{split} (overlap={cfg.overlap_by_split[split]}): {n} patches")
            
        # domain min/max, calculated over the original training tiles
        stats = StatsCalculator(RasterReader()).from_samples(layout.samples(domain, "train"))
        stats.save(MinMaxStats.path_for(cfg.patches_root, domain, split="train"))
        
# %%

if __name__ == "__main__":
    main()