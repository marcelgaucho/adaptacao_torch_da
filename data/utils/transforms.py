# -*- coding: utf-8 -*-
"""
Created on Mon Dec  7 19:14:16 2026

@author: Marcel
"""

# %% Imports

# From Pytorch
import torch
from torchvision import tv_tensors
from torchvision.transforms import v2

# %% The transformation class

class RandomD8(v2.Transform):
    """Uniformly applies (1/8 probability each) one of the 8 transformations of the dihedral group D8.

    Elements of D8 (symmetries of a square dihedron):
    0: identity
    1: 90-degree counterclockwise rotation
    2: 180-degree rotation
    3: 270-degree counterclockwise rotation
    4: horizontal flip
    5: vertical flip
    6: horizontal flip + 90-degree rotation (reflection across the main diagonal)
    7: vertical flip + 90-degree rotation (reflection across the secondary diagonal)
    """
    
    # When __init__ is omitted, it uses its parent's __init__ 

    def _apply_d8(self, tensor: torch.Tensor, k: int) -> torch.Tensor:
        # tensor has shape (..., H, W)
        if k == 0:
            return tensor
        if k == 1:
            return torch.rot90(tensor, k=1, dims=(-2, -1))
        if k == 2:
            return torch.rot90(tensor, k=2, dims=(-2, -1))
        if k == 3:
            return torch.rot90(tensor, k=3, dims=(-2, -1))
        if k == 4:
            return torch.flip(tensor, dims=(-1,))
        if k == 5:
            return torch.flip(tensor, dims=(-2,))
        if k == 6:
            return torch.rot90(torch.flip(tensor, dims=(-1,)), k=1, dims=(-2, -1))
        if k == 7:
            return torch.rot90(torch.flip(tensor, dims=(-2,)), k=1, dims=(-2, -1))
        raise ValueError(f"D8 Element invalid: {k}")

    def transform(self, inpt, params):
        k = params["k"]
        if isinstance(inpt, (tv_tensors.Image, tv_tensors.Mask)):
            out = self._apply_d8(inpt.as_subclass(torch.Tensor), k)
            return tv_tensors.wrap(out, like=inpt)
        if isinstance(inpt, torch.Tensor):
            return self._apply_d8(inpt, k)
        return inpt

    def make_params(self, sample):
        return {"k": torch.randint(0, 8, ()).item()}