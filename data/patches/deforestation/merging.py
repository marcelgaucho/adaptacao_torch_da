# -*- coding: utf-8 -*-
"""
Created on Sun Apr 19 15:15:30 2026

@author: Marcel
"""

# %% Import Libraries

import numpy as np
import warnings

# %%

class MidpointPatchMerger:
    def __init__(self, target_shape, patch_size, overlap_percent):
        self.h, self.w, self.c = target_shape
        self.patch_size = patch_size
        self.overlap_px = int(patch_size * overlap_percent)
        
        # Overlap split: where neighbours exist, each patch drops `half_ov` px on its
        # top/left side and `rem_ov` px on its bottom/right side, keeping the
        # inner/remaining region.
        self.half_ov = self.overlap_px // 2
        self.rem_ov = self.overlap_px - self.half_ov
        
        # Accumulators
        self.img_acc = np.zeros(target_shape, dtype=np.float32)
        self.weight_acc = np.zeros(target_shape, dtype=np.float32)
        
        # Base mask, copied for each patch
        self._base_mask = np.ones((patch_size, patch_size, 1), dtype=np.float32)
        
    @staticmethod
    def bounds_of(coords):
        """Global bounds (min_y, min_x, max_y, max_x) of a set of patch coords."""
        coords = np.asarray(coords)
        return (coords[:, 0].min(), coords[:, 1].min(),
                coords[:, 2].max(), coords[:, 3].max())
        
    def reset(self):
        """Reset image and weight accumulators."""
        self.img_acc.fill(0)
        self.weight_acc.fill(0)
        
    def add(self, patches, coords, bounds):
        """Accumulates a group of patches clipped to the target image bounds.

        patches: (N, S, S, C)
        coords:  (N, 4) = [ymin, xmin, ymax, xmax], relative to the original tile
                 (may be negative/exceed the tile when padding was used)
        bounds:  (min_y, min_x, max_y, max_x) over ALL patches of the tile, not only
                 this group. Used to know which patches lie on the outer edges of the
                 grid (those keep their outer side, since there is no neighbour there).
        """
        min_y, min_x, max_y, max_x = bounds # Global coordinate bounds
        
        for patch, (ymin, xmin, ymax, xmax) in zip(patches, coords):
            # 1. Build mask, dropping overlap with neighbours
            mask = self._base_mask.copy()
            if self.overlap_px > 0:
                if ymin > min_y: mask[:self.half_ov, :] = 0   # Top overlap
                if xmin > min_x: mask[:, :self.half_ov] = 0   # Left overlap
                if ymax < max_y: mask[-self.rem_ov:, :] = 0   # Bottom overlap
                if xmax < max_x: mask[:, -self.rem_ov:] = 0   # Right overlap
                
            # 2. Map coordinates to target image bounds (clip image padding)
            img_ymin, img_xmin = max(0, ymin), max(0, xmin) # Image starts in (0, 0)
            img_ymax, img_xmax = min(self.h, ymax), min(self.w, xmax) # Image ends in (h, w)
            
            # 3. Slice the patch/mask to the valid image region (clipped region)
            p_ymin, p_xmin = img_ymin - ymin, img_xmin - xmin
            p_ymax = p_ymin + (img_ymax - img_ymin)
            p_xmax = p_xmin + (img_xmax - img_xmin)
            
            target_mask = mask[p_ymin:p_ymax, p_xmin:p_xmax]
            
            # 4. Accumulate
            self.img_acc[img_ymin:img_ymax, img_xmin:img_xmax] += (
                patch[p_ymin:p_ymax, p_xmin:p_xmax] * target_mask
            )
            self.weight_acc[img_ymin:img_ymax, img_xmin:img_xmax] += target_mask
            
    def result(self, dtype=np.uint8):
        """Validates coverage and returns the merged image (H, W, C)."""
        if np.any(self.weight_acc == 0):
            raise ValueError("Reconstruction failed: Gap detected in patch coverage.")
            
        if np.any(self.weight_acc > 1):
            warnings.warn("Overlap detected: some pixels merged from multiple patches.",
                          UserWarning)  # half split logic is failing
            
        merged = np.divide(self.img_acc, self.weight_acc,
                           out=np.zeros_like(self.img_acc),
                           where=self.weight_acc != 0) # Average and cast (for safety)
        return merged.astype(dtype)
    
    def __call__(self, patches, coords, dtype=np.uint8):
        """One-shot merge of all patches of a tile."""
        self.reset()
        self.add(patches, coords, self.bounds_of(coords))
        return self.result(dtype)
   
# %%

class MidpointPatchMerger:
    """Merges overlapping patches by keeping, for each patch, only the region up to
    the midpoint of its overlaps with neighbours. Each pixel then comes from exactly
    one patch (except when the overlap split is broken, which triggers a warning).
 
    By default the output has the same dtype as the input patches.
 
    Two ways to use it:
        merger(patches, coords)                    # all patches at once
        merger.reset(); merger.add(...) x N        # incremental, batch by batch
        merger.result()
    """
 
    def __init__(self, target_shape, patch_size, overlap_percent):
        self.h, self.w, self.c = target_shape
        self.patch_size = patch_size
        self.overlap_px = int(patch_size * overlap_percent)
 
        # Overlap split: each patch drops `half_ov` px on its top/left side and
        # `rem_ov` px on its bottom/right side, so neighbours are complementary.
        self.half_ov = self.overlap_px // 2
        self.rem_ov = self.overlap_px - self.half_ov
 
        # Accumulators
        self.img_acc = np.zeros(target_shape, dtype=np.float32)
        self.weight_acc = np.zeros(target_shape, dtype=np.float32)
 
        # Dtype of the patches added since the last reset
        self._dtype = None
 
        # Base mask, copied for each patch
        self._base_mask = np.ones((patch_size, patch_size, 1), dtype=np.float32)
 
    @staticmethod
    def bounds_of(coords):
        """Global bounds (min_y, min_x, max_y, max_x) of a set of patch coords."""
        coords = np.asarray(coords)
        return (coords[:, 0].min(), coords[:, 1].min(),
                coords[:, 2].max(), coords[:, 3].max())
 
    def reset(self):
        self.img_acc.fill(0)
        self.weight_acc.fill(0)
        self._dtype = None
 
    def add(self, patches, coords, bounds):
        """Accumulates a group of patches.
 
        patches: (N, S, S, C)
        coords:  (N, 4) = [ymin, xmin, ymax, xmax], relative to the original tile
                 (may be negative/exceed the tile when padding was used)
        bounds:  (min_y, min_x, max_y, max_x) over ALL patches of the tile, not only
                 this group. Used to know which patches touch the tile border
                 (those keep their outer side, since there is no neighbour there).
        """
        min_y, min_x, max_y, max_x = bounds
 
        patches = np.asarray(patches)
        self._dtype = (patches.dtype if self._dtype is None
                       else np.result_type(self._dtype, patches.dtype))
 
        for patch, (ymin, xmin, ymax, xmax) in zip(patches, coords):
            # 1. Build mask, dropping overlap with neighbours
            mask = self._base_mask.copy()
            if self.overlap_px > 0:
                if ymin > min_y: mask[:self.half_ov, :] = 0   # Top overlap
                if xmin > min_x: mask[:, :self.half_ov] = 0   # Left overlap
                if ymax < max_y: mask[-self.rem_ov:, :] = 0   # Bottom overlap
                if xmax < max_x: mask[:, -self.rem_ov:] = 0   # Right overlap
 
            # 2. Map coordinates to target image bounds (clip padding)
            img_ymin, img_xmin = max(0, ymin), max(0, xmin)
            img_ymax, img_xmax = min(self.h, ymax), min(self.w, xmax)
 
            # 3. Slice the patch/mask to the clipped region
            p_ymin, p_xmin = img_ymin - ymin, img_xmin - xmin
            p_ymax = p_ymin + (img_ymax - img_ymin)
            p_xmax = p_xmin + (img_xmax - img_xmin)
 
            target_mask = mask[p_ymin:p_ymax, p_xmin:p_xmax]
 
            # 4. Accumulate
            self.img_acc[img_ymin:img_ymax, img_xmin:img_xmax] += (
                patch[p_ymin:p_ymax, p_xmin:p_xmax] * target_mask
            )
            self.weight_acc[img_ymin:img_ymax, img_xmin:img_xmax] += target_mask
 
    def result(self, dtype=None):
        """Validates coverage and returns the merged image (H, W, C).
 
        dtype: output dtype. If None, uses the dtype of the added patches.
        """
        if np.any(self.weight_acc == 0):
            raise ValueError("Reconstruction failed: Gap detected in patch coverage.")
 
        if np.any(self.weight_acc > 1):
            warnings.warn("Overlap detected: some pixels merged from multiple patches.",
                          UserWarning)  # half split logic is failing
 
        # `dtype or self._dtype` would be wrong: np.dtype('uint8') is falsy
        dtype = np.dtype(self._dtype if dtype is None else dtype)
 
        merged = np.divide(self.img_acc, self.weight_acc,
                           out=np.zeros_like(self.img_acc),
                           where=self.weight_acc != 0)
 
        # Round before casting to integers, so averaged pixels are not truncated
        if np.issubdtype(dtype, np.integer):
            np.rint(merged, out=merged)
 
        return merged.astype(dtype)
 
    def __call__(self, patches, coords, dtype=None):
        """One-shot merge of all patches of a tile."""
        self.reset()
        self.add(patches, coords, self.bounds_of(coords))
        return self.result(dtype)