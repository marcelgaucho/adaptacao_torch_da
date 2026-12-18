# -*- coding: utf-8 -*-
"""
Created on Fri Dec 18 16:53:44 2026

@author: Marcel
"""

# %% Imports

# From standard libraries
import itertools
import math
import time

# From Pytorch
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.autograd import Function
from torch.optim.lr_scheduler import ConstantLR

# %% Gradient Reversal Function

class _GradientReversal(Function):
    """Identity in the forward pass; multiplies the gradient by -lambda in the backward pass."""
    
    @staticmethod
    def forward(ctx, x, lambd):
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.lambd * grad_output, None
    
# %% Gradient Reversal Layer

class GradientReversalLayer(nn.Module):
    """Layer wrapper around `_GradientReversal` that stores and updates the `lambd` factor."""

    def __init__(self):
        super().__init__()
        self.lambd = 1.0
        
    def set_lambda(self, lambd: float):
        self.lambd = lambd
        
    def forward(self, x):
        return _GradientReversal.apply(x, self.lambd)
        
# %% Domain Discriminator net

class DomainDiscriminator(nn.Module):
    """
    Fully convolutional domain classifier. Takes a feature map (B, C, H, W) and returns
    domain logits (B, 1, H, W): one prediction (source=0, target=1) per spatial location.
    """
    
    def __init__(self, in_channels: int, hidden: int = 256):
        super().__init__()
        self.grl = GradientReversalLayer()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, hidden, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(hidden, hidden // 2, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(hidden // 2, 1, kernel_size=1),
        )
    
    def forward(self, features):
        return self.net(self.grl(features))
    
# %% Feature Hook for building Feature Extractor and Label Predictor

class FeatureHook:
    """Captures the output of a given module during the forward pass (no model changes needed)."""
    
    def __init__(self, module: nn.Module):
        self.features = None
        self._handle = module.register_forward_hook(self._hook)
        
    def _hook(self, module, inputs, output):
        """`module`, `inputs` and `output` are required by the `register_forward_hook` signature."""
        self.features = output
        
    def remove(self):
        self._handle.remove()
