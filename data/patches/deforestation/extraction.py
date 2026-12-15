# -*- coding: utf-8 -*-
"""
Created on Tue Nov 24 18:32:11 2026

@author: Marcel
"""

# %% Imports

from pathlib import Path
from osgeo import gdal, ogr, osr
import numpy as np
import math
from numpy.lib.stride_tricks import sliding_window_view

# %%

class PatchExtractor:
    """Splits an (H, W, C) array into square patches on a regular, row-major grid.

    The stride is patch_size - int(patch_size * overlap_percent).

    With padding=True, uses the fewest patches that cover the whole array,
    padding it as evenly as possible on both sides (the extra pixel goes to the
    bottom/right). Padding is symmetric, or constant if pad_value is given.
    With padding=False, only patches fully inside the array are extracted, so
    the bottom/right borders may be left uncovered.

    Coordinates are [ymin, xmin, ymax, xmax] relative to the original array, and
    can therefore be negative or exceed its size when padding is used.

    Two ways to use it:
        patches, coords = extractor(array)                  # all patches at once
        for patches, coords, bounds in extractor.iter_batches(array, batch_size):
            ...                                             # batch by batch
    """
    
    def __init__(self, patch_size=256, overlap_percent=0.25, padding=False):
        if not (0 <= overlap_percent < 1.0): 
            raise ValueError("overlap_percent must be >= 0 and < 1.")
            
        self.patch_size = patch_size
        self.overlap_percent = overlap_percent
        self.overlap_px = int(patch_size * overlap_percent)
        
        self.stride = self.patch_size - self.overlap_px
        
        # We always move forward
        if self.stride < 1:
            raise ValueError('Stride must be greater than or equal to 1. Check overlap_percent value.')
        
        self.padding = padding
        
    def plan(self, array, pad_value=None):
        """
        Pads the array (if self.padding) and computes the patch grid, without extracting patches.

        array: 3D array [H, W, C]
        Returns:
            array:  the (possibly padded) array that patches are cropped from
            coords: (N, 4) = [ymin, xmin, ymax, xmax], relative to the ORIGINAL array
                    (can be negative or exceed the tile when padding is used)
            origin: (start_y, start_x) coordinate of the padded array's top-left pixel,
                    in original-array coordinates ((0, 0) without padding)            
        """
        if array.ndim != 3:
            raise ValueError("Image must be in shape (Height, Width, Channels)")  # Image shape restriction
            
        h, w, _ = array.shape  # tile dimensions
        S, stride = self.patch_size, self.stride  # patch size and stride for extraction
        
        if self.padding:
            # 1. Minimum number of patches, at this stride, needed to cover the image
            out_h = max(1, math.ceil((h - S) / stride) + 1)
            out_w = max(1, math.ceil((w - S) / stride) + 1)
            
            # How much the last patch overflows the border
            pad_h_total = max(0, (out_h - 1) * stride + S - h)
            pad_w_total = max(0, (out_w - 1) * stride + S - w)
            
            # If odd, bottom and right get 1 more pixel
            top, left = pad_h_total // 2, pad_w_total // 2
            bottom, right = pad_h_total - top, pad_w_total - left
            pad_width = ((top, bottom), (left, right), (0, 0))
            
            # 2. Apply padding: symmetric by default, constant if a value is passed
            if pad_value is None:
                array = np.pad(array, pad_width, mode="symmetric")
            else:
                array = np.pad(array, pad_width, mode="constant", constant_values=pad_value)
                
            # The patch grid starts "outside" the original image
            start_y, start_x = -top, -left
        else:
            if h < S or w < S:
                raise ValueError(f"Tile ({h}x{w}) is smaller than patch size ({S}); use padding=True")

            # VALID: no padding, count how many full patches fit
            out_h = (h - S) // stride + 1
            out_w = (w - S) // stride + 1
            start_y, start_x = 0, 0
            
        # 3. Patch coordinates (bounding boxes in pixels) [ymin, xmin, ymax, xmax], row-major order
        ys = start_y + stride * np.arange(out_h)
        xs = start_x + stride * np.arange(out_w)
        yy, xx = np.meshgrid(ys, xs, indexing="ij")
        ymin, xmin = yy.ravel(), xx.ravel()
        coords = np.stack([ymin, xmin, ymin + S, xmin + S], axis=1)
        
        return array, coords, (start_y, start_x)
    
    def crop(self, array, coords, origin):
        """
        Crops patches from the array returned by `plan`.

        coords: (N, 4) subset (or all) of the coords returned by `plan`
        origin: (start_y, start_x) returned by `plan`
        Returns patches (N, S, S, C).
        """
        oy, ox = origin
        S = self.patch_size
        return np.stack([array[y - oy:y - oy + S, x - ox:x - ox + S] for y, x, *_ in coords])
    
    def iter_batches(self, array, batch_size, pad_value=None):
        """
        Lazily yields (patches, coords, bounds) in batches, so the patches of a large
        tile never exist in memory all at once.

        patches: (B, S, S, C)
        coords:  (B, 4) = [ymin, xmin, ymax, xmax], relative to the original array
        bounds:  (min_y, min_x, max_y, max_x) over ALL patches of the tile (same for every
                 batch), as expected by MidpointPatchMerger.add
        """
        array, coords, origin = self.plan(array, pad_value)
        bounds = (coords[:, 0].min(), coords[:, 1].min(),
                  coords[:, 2].max(), coords[:, 3].max())
        
        for i in range(0, len(coords), batch_size):
            batch_coords = coords[i:i + batch_size]
            yield self.crop(array, batch_coords, origin), batch_coords, bounds
            
    def __call__(self, array, get_coords=True, pad_value=None):
        """
        array: 3D array [H, W, C]
        Returns patches (N, S, S, C) and, with get_coords==True, coords (N, 4) =
        [ymin, xmin, ymax, xmax], relative to the original array (can be negative with padding).
        """
        array, coords, origin = self.plan(array, pad_value)
        patches = self.crop(array, coords, origin)

        return (patches, coords) if get_coords else patches
    
# %%

if __name__ == "__main__":
    # Small 8x8 image with 1 channel
    img = np.arange(8 * 8 * 1).reshape(8, 8, 1)

    # Extract 4x4 patches with 50% overlap (stride = 2) and symmetric padding
    extractor = PatchExtractor(patch_size=4, overlap_percent=0.25, padding=True)
    patches, coords = extractor(img, get_coords=True)

    print("Patches shape:", patches.shape)  # (16, 4, 4, 1)
    print("Coords shape:", coords.shape)    # (16, 4)
    print("First patch:\n", patches[0, :, :, 0])
    print("First coord:", coords[0])      # [-1 -1  3  3]
    print("Last coord:", coords[-1])        # [ 5  5  9  9]

    # Visualize the padded 10x10 grid (top/bottom/left/right padded by pad_px px)
    pad_px = 1
    padded_view = np.pad(img[:, :, 0], ((pad_px, pad_px), (pad_px, pad_px)),
                         mode="symmetric")
    print(f"\nPadded 10x10 grid ({pad_px}px border around original 8x8):\n", padded_view)
    