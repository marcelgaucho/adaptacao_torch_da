#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Nov 25 16:49:53 2026

@author: rotunno
"""

# %% Imports

# From our modules
from data.patches.deforestation import (DatasetLayout, RasterReader, ChangeLabelBuilder, PatchExtractor,
                                        FusedPatchPipeline, PatchStore, MinMaxStats, StatsCalculator)

# From other modules
import numpy as np

# %%

def main():
    # Extraction parameters
    patch_size = 128
    overlap_by_split = {
        "train": 0.9,
        "valid": 0.9,
        "test": 0.9,
    }
    padding = True
    out_dir = 'data/deforest_patches'
    
    # Dataset parameters
    root = r'../deforestation_dataset/'
    target_class = 1
    domains = ["MA", "PA", "RO"]
    image_dtype = np.uint16
        
    # Label parameters
    ignore_class = 255
    dilation_px = 2 
    erosion_px = 0
    
    layout = DatasetLayout(root) # dataset structure
    store = PatchStore(out_dir, img_dtype=image_dtype) # manage patch and metadata saving
    reader = RasterReader() # manage reading a raster
    label_builder = ChangeLabelBuilder(
        target_class=target_class,
        ignore_index=ignore_class,
        dil_px=dilation_px,
        ero_px=erosion_px,
    ) # manage building a deforestation label with an ignore class
    

    for domain in domains: # loop though domains in dataset
        for split in ["train", "valid", "test"]: # loop through the data splits
            if split not in overlap_by_split: # overlap must be defined for split
                raise ValueError(f"Overlap not defined for split '{split}'")
                
            extractor = PatchExtractor(
                patch_size, overlap_by_split[split], padding=padding
            ) # patch extractor
            pipeline = FusedPatchPipeline(reader, label_builder, extractor) # patch extraction pipeline
            n = store.write(pipeline, layout.samples(domain, split), domain, split) # store the patches
            print(f"{domain}/{split} (overlap={overlap_by_split[split]}): {n} patches")
            
        # domain min/max, calculated over the original training tiles
        stats = StatsCalculator(RasterReader()).from_samples(layout.samples(domain, "train"))
        stats.save(MinMaxStats.path_for(out_dir, domain, split="train"))
        
# %%

if __name__ == "__main__":
    main()